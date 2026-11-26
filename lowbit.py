"""Simulated (fake) quantization at arbitrary bit widths, for PTQ and QAT.

PyTorch only ships fast CPU kernels for INT8, so 2-6 bit models are *simulated*:
values are rounded to the integer grid and rescaled back to float. Accuracy is
exact for the chosen grid; speed is not (see `model_cost` for size and BOPs).

Building blocks
  Quantizer   uniform quantizer, signed/unsigned, per-tensor/per-channel,
              fixed scale (PTQ, STE-QAT) or learnable scale (LSQ)
  QConv2d / QLinear   layer that quantizes its input activation and its weight
  make_qmodel   SmallCNN -> BN-folded model with quantized layers
  calibrate     set scales from data (min-max or MSE-optimal clipping)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- STE helpers
def round_ste(x):
    """Round in forward, identity gradient in backward (straight-through estimator)."""
    return (x.round() - x).detach() + x


def grad_scale(x, g):
    """Value of x in forward, gradient multiplied by g in backward (LSQ)."""
    return (x - x * g).detach() + x * g


# ----------------------------------------------------------------------------- quantizer
class Quantizer(nn.Module):
    """Uniform symmetric (signed) or zero-based (unsigned) quantizer.

    signed:   integers in [-2^(b-1), 2^(b-1)-1]   (weights, normalized image)
    unsigned: integers in [0, 2^b - 1]            (activations after ReLU)
    """

    def __init__(self, bits, signed, per_channel=False, learnable=False):
        super().__init__()
        self.bits, self.signed, self.per_channel, self.learnable = bits, signed, per_channel, learnable
        if signed:
            self.qmin, self.qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        else:
            self.qmin, self.qmax = 0, 2 ** bits - 1
        self.scale = nn.Parameter(torch.ones(1), requires_grad=learnable)
        self.dynamic = False   # True: recompute per-channel max scale every forward (STE-QAT weights)
        self.enabled = True

    def _view(self, s, x):
        if s.numel() == 1:
            return s
        return s.view(-1, *([1] * (x.dim() - 1)))   # channel axis 0

    def _max_scale(self, x):
        dims = tuple(range(1, x.dim())) if self.per_channel else tuple(range(x.dim()))
        m = x.abs().amax(dim=dims) if self.signed else x.clamp_min(0).amax(dim=dims)
        return (m / max(self.qmax, 1)).clamp_min(1e-8).reshape(-1)

    def fake_quant(self, x, s):
        s = self._view(s, x)
        return round_ste(torch.clamp(x / s, self.qmin, self.qmax)) * s

    @torch.no_grad()
    def init_scale(self, x, method="minmax", n_grid=50):
        """minmax: scale from the largest value. mse: search the clipping ratio that
        minimizes ||x - Q(x)||^2 (per channel for weights)."""
        s_max = self._max_scale(x)
        if method == "mse":
            best_err = torch.full_like(s_max, float("inf"))
            best = s_max.clone()
            for r in torch.linspace(0.05, 1.0, n_grid):
                s = s_max * r
                err = (x - self.fake_quant(x, s)) ** 2
                err = err.flatten(1).sum(1) if (self.per_channel and s.numel() > 1) else err.sum().reshape(1)
                better = err < best_err
                best = torch.where(better, s, best)
                best_err = torch.where(better, err, best_err)
            s_max = best
        self.scale.data = s_max.to(self.scale.device)

    def forward(self, x):
        if not self.enabled:
            return x
        if self.dynamic:
            s = self._max_scale(x.detach())
        else:
            s = self.scale
            if self.learnable:   # LSQ gradient scaling: g = 1 / sqrt(N * Qp)
                n = x.numel() / s.numel() if self.per_channel else x[0].numel()
                s = grad_scale(s, 1.0 / math.sqrt(n * max(self.qmax, 1)))
            s = s.abs().clamp_min(1e-8)
        return self.fake_quant(x, s)


# ----------------------------------------------------------------------------- layers
class QConv2d(nn.Module):
    def __init__(self, conv, w_bits, a_bits, a_signed, per_channel, learnable):
        super().__init__()
        self.conv = conv
        self.wq = Quantizer(w_bits, True, per_channel, learnable)
        self.aq = Quantizer(a_bits, a_signed, False, learnable)

    def forward(self, x):
        c = self.conv
        return F.conv2d(self.aq(x), self.wq(c.weight), c.bias, c.stride, c.padding, c.dilation, c.groups)


class QLinear(nn.Module):
    def __init__(self, fc, w_bits, a_bits, per_channel, learnable):
        super().__init__()
        self.fc = fc
        self.wq = Quantizer(w_bits, True, per_channel, learnable)
        self.aq = Quantizer(a_bits, False, False, learnable)

    def forward(self, x):
        return F.linear(self.aq(x), self.wq(self.fc.weight), self.fc.bias)


def fold_bn(conv, bn):
    """Conv(no bias) + BN  ->  Conv(with bias), exact in eval mode."""
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                      conv.stride, conv.padding, conv.dilation, conv.groups, bias=True)
    std = torch.sqrt(bn.running_var + bn.eps)
    fused.weight.data = conv.weight.data * (bn.weight.data / std).view(-1, 1, 1, 1)
    fused.bias.data = bn.bias.data - bn.running_mean.data * bn.weight.data / std
    return fused


class QCNN(nn.Module):
    """BN-folded SmallCNN with quantized conv / linear layers."""

    def __init__(self, layers, fc, dropout):
        super().__init__()
        self.layers, self.pool, self.dropout, self.fc = layers, nn.AdaptiveAvgPool2d(1), dropout, fc

    def forward(self, x):
        x = self.pool(self.layers(x))
        return self.fc(self.dropout(torch.flatten(x, 1)))

    def qlayers(self):
        return [m for m in self.modules() if isinstance(m, (QConv2d, QLinear))]

    def quantizers(self):
        return [q for m in self.qlayers() for q in (m.wq, m.aq)]


def make_qmodel(fp32_model, w_bits, a_bits, per_channel=True, learnable=False, keep_first_last_8bit=True):
    """Fold BN and wrap every conv / linear. First conv and the classifier stay at 8 bit
    by default (common practice in low-bit papers: they are small but sensitive)."""
    fp32_model = fp32_model.cpu().eval()
    blocks = [m for m in fp32_model.features]
    convs = [b for b in blocks if isinstance(b, nn.Sequential)]
    layers, conv_idx = [], 0
    for b in blocks:
        if isinstance(b, nn.Sequential):
            fused = fold_bn(b[0], b[1])
            first = conv_idx == 0
            wb, ab = (8, 8) if (first and keep_first_last_8bit) else (w_bits, a_bits)
            layers += [QConv2d(fused, wb, ab, a_signed=first, per_channel=per_channel, learnable=learnable),
                       nn.ReLU()]
            conv_idx += 1
        else:
            layers.append(b)
    assert conv_idx == len(convs)
    fc = nn.Linear(fp32_model.fc.in_features, fp32_model.fc.out_features)
    fc.load_state_dict(fp32_model.fc.state_dict())
    wb, ab = (8, 8) if keep_first_last_8bit else (w_bits, a_bits)
    qfc = QLinear(fc, wb, ab, per_channel, learnable)
    return QCNN(nn.Sequential(*layers), qfc, nn.Dropout(fp32_model.dropout.p))


@torch.no_grad()
def calibrate(qmodel, loader, method="minmax", n_batches=8, device="cpu", max_samples=2_000_000):
    """Weights: scale from the weight tensor. Activations: collect the float inputs of each
    quantized layer on `n_batches` training batches, then set the scale."""
    qmodel.to(device).eval()
    for m in qmodel.qlayers():
        w = m.conv.weight if isinstance(m, QConv2d) else m.fc.weight
        m.wq.init_scale(w, method)
    for q in qmodel.quantizers():
        q.enabled = False
    store = {m: [] for m in qmodel.qlayers()}
    hooks = [m.register_forward_pre_hook(lambda mod, inp: store[mod].append(inp[0].detach().flatten().cpu()))
             for m in qmodel.qlayers()]
    for i, (x, _) in enumerate(loader):
        if i >= n_batches:
            break
        qmodel(x.to(device))
    for h in hooks:
        h.remove()
    g = torch.Generator().manual_seed(0)
    for m, chunks in store.items():
        a = torch.cat(chunks)
        if a.numel() > max_samples:
            a = a[torch.randint(0, a.numel(), (max_samples,), generator=g)]
        m.aq.init_scale(a.to(device), method)
    for q in qmodel.quantizers():
        q.enabled = True
    return qmodel


# ----------------------------------------------------------------------------- cost model
@torch.no_grad()
def model_cost(qmodel, img_size=32):
    """Theoretical packed weight size (MB) and BOPs (MACs x weight bits x activation bits).

    Weights are counted at their quantized bit width; biases and scales as 32-bit."""
    macs = {}

    def hook(mod, inp, out):
        if isinstance(mod, QConv2d):
            c = mod.conv
            k = c.kernel_size[0] * c.kernel_size[1] * c.in_channels // c.groups
            macs[mod] = out.numel() // out.shape[0] * k
        else:
            macs[mod] = mod.fc.in_features * mod.fc.out_features

    hs = [m.register_forward_hook(hook) for m in qmodel.qlayers()]
    dev = next(qmodel.parameters()).device
    was_training = qmodel.training
    qmodel.eval()(torch.zeros(1, 3, img_size, img_size, device=dev))
    qmodel.train(was_training)
    for h in hs:
        h.remove()
    bits = bops = total_macs = 0
    for m in qmodel.qlayers():
        lin = m.conv if isinstance(m, QConv2d) else m.fc
        bits += lin.weight.numel() * m.wq.bits + lin.bias.numel() * 32 + m.wq.scale.numel() * 32 + 32
        bops += macs[m] * m.wq.bits * m.aq.bits
        total_macs += macs[m]
    return {"size_mb": bits / 8 / 1e6, "bops_g": bops / 1e9, "macs_m": total_macs / 1e6}
