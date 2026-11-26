"""Low-bit sweep: PTQ vs QAT from 8 down to 2 bits (simulated quantization).

Methods (weights per-channel unless noted; activations per-tensor, unsigned after ReLU)
  ptq_tensor   PTQ, min-max scales, per-tensor weights          (closest to PyTorch INT8 PTQ)
  ptq_channel  PTQ, min-max scales, per-channel weights
  ptq_mse      PTQ, MSE-optimal clipping for weights and activations
  qat_ste      QAT, straight-through estimator; weight scale = per-channel max (recomputed
               every step), activation scales fixed from MSE calibration
  qat_lsq      QAT, LSQ (Esser et al., 2020): weight and activation scales are learned,
               initialized from MSE calibration

The first conv and the classifier stay at 8 bit (common practice); use --all-layers to
quantize them too. Bits are W=A unless --a-bits is given (e.g. --a-bits 8 for weight-only).

Outputs (in --out): bits_sweep.json / .md / .csv, qat/*.pt
Figures (in --fig):  bits_vs_accuracy.png, bits_vs_cost.png

  python bitsweep.py                               # full sweep, bits 8 6 4 3 2
  python bitsweep.py --methods qat_lsq --bits 2 --qat-epochs 20
  python bitsweep.py --fake --bits 8 2 --qat-epochs 1   # smoke test
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn

from common import SmallCNN, evaluate, get_datasets, make_loader, train_device
from lowbit import calibrate, make_qmodel, model_cost

METHODS = ["ptq_tensor", "ptq_channel", "ptq_mse", "qat_ste", "qat_lsq"]
LABELS = {"ptq_tensor": "PTQ min-max, per-tensor", "ptq_channel": "PTQ min-max, per-channel",
          "ptq_mse": "PTQ MSE clipping, per-channel", "qat_ste": "QAT STE", "qat_lsq": "QAT LSQ"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bits", type=int, nargs="+", default=[8, 6, 4, 3, 2])
    p.add_argument("--a-bits", type=int, default=None, help="fix activation bits (default: same as weights)")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--qat-epochs", type=int, default=10)
    p.add_argument("--qat-lr", type=float, default=0.005)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--calib-batches", type=int, default=8, help="x 128 training images")
    p.add_argument("--all-layers", action="store_true", help="also quantize first conv and classifier")
    p.add_argument("--out", default="results")
    p.add_argument("--fig", default="figures")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="skip runs already in bits_sweep.json")
    p.add_argument("--fake", action="store_true", help="smoke test on random data")
    return p.parse_args()


# ----------------------------------------------------------------------------- QAT
def qat(qmodel, train_ld, val_ld, epochs, lr, device):
    """Fine-tune the quantized model from the FP32 weights. Scales get no weight decay."""
    scale_params = [q.scale for q in qmodel.quantizers() if q.scale.requires_grad]
    scale_ids = {id(p) for p in scale_params}
    weights = [p for p in qmodel.parameters() if p.requires_grad and id(p) not in scale_ids]
    groups = [{"params": weights, "weight_decay": 5e-4}]
    if scale_params:
        groups.append({"params": scale_params, "weight_decay": 0.0})
    opt = torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)
    steps = epochs * len(train_ld)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    crit = nn.CrossEntropyLoss()
    hist, best, best_state = [], -1.0, None
    for ep in range(1, epochs + 1):
        qmodel.train()
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(qmodel(x), y)
            loss.backward()
            opt.step()
            sched.step()
        val_acc, val_loss, _ = evaluate(qmodel, val_ld, device)
        hist.append({"epoch": ep, "val_acc": val_acc, "val_loss": val_loss})
        print(f"    epoch {ep:2d}  val {val_acc:.2f}%")
        if val_acc > best:   # model selection on validation, never on test
            best = val_acc
            best_state = {k: v.detach().clone() for k, v in qmodel.state_dict().items()}
    qmodel.load_state_dict(best_state)
    return hist


def build(method, fp32, w_bits, a_bits, args, calib_ld, device):
    per_channel = method != "ptq_tensor"
    learnable = method == "qat_lsq"
    qm = make_qmodel(fp32, w_bits, a_bits, per_channel=per_channel, learnable=learnable,
                     keep_first_last_8bit=not args.all_layers)
    calib = "minmax" if method in ("ptq_tensor", "ptq_channel") else "mse"
    calibrate(qm, calib_ld, calib, n_batches=args.calib_batches, device=device)
    if method == "qat_ste":
        for m in qm.qlayers():
            m.wq.dynamic = True
    return qm.to(device)


# ----------------------------------------------------------------------------- outputs
def write_tables(runs, fp32_acc, out):
    with open(os.path.join(out, "bits_sweep.json"), "w") as f:
        json.dump({"fp32_test_acc": fp32_acc, "runs": runs}, f, indent=1)
    cols = ["method", "w_bits", "a_bits", "test_acc", "val_acc", "agree_with_fp32", "size_mb", "bops_g", "minutes"]
    with open(os.path.join(out, "bits_sweep.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in runs:
            f.write(",".join(str(round(r[c], 4)) if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    lines = [f"FP32 test accuracy: {fp32_acc:.2f}%\n",
             "| Method | W/A bits | Test acc (%) | Δ vs FP32 (pp) | Agree w/ FP32 (%) | Size (MB) | GBOPs | Time (min) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(runs, key=lambda r: (METHODS.index(r["method"]), -r["w_bits"])):
        lines.append(f"| {LABELS[r['method']]} | W{r['w_bits']}A{r['a_bits']} | {r['test_acc']:.2f} | "
                     f"{r['test_acc'] - fp32_acc:+.2f} | {r['agree_with_fp32']:.2f} | {r['size_mb']:.3f} | "
                     f"{r['bops_g']:.3f} | {r['minutes']:.1f} |")
    with open(os.path.join(out, "bits_sweep.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


def plot(runs, fp32_acc, fp32_cost, out, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    styles = {"ptq_tensor": ("#9aa5b1", "o", "--"), "ptq_channel": ("#5b8def", "o", "--"),
              "ptq_mse": ("#1f4fbf", "s", "--"), "qat_ste": ("#e8833a", "^", "-"),
              "qat_lsq": ("#c0392b", "D", "-")}
    real = None
    rj = os.path.join(out, "results.json")
    if os.path.exists(rj):
        with open(rj) as f:
            real = json.load(f)

    # --- bits vs accuracy (full range + zoom)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, zoom in zip(axes, (False, True)):
        for m in METHODS:
            rs = sorted([r for r in runs if r["method"] == m], key=lambda r: r["w_bits"])
            if not rs:
                continue
            c, mk, ls = styles[m]
            ax.plot([r["w_bits"] for r in rs], [r["test_acc"] for r in rs], ls, marker=mk, color=c,
                    label=LABELS[m])
        ax.axhline(fp32_acc, color="k", ls=":", lw=1, label=f"FP32 ({fp32_acc:.2f}%)")
        if real and "INT8-static" in real["results"]:
            ax.plot([8], [real["results"]["INT8-static"]["test_acc"]], "*", ms=13, color="#2e9e5b",
                    label="PyTorch INT8 static (real kernel)")
        bits = sorted({r["w_bits"] for r in runs})
        ax.set_xticks(bits)
        ax.set_xlabel("bits (weights = activations)" if all(r["w_bits"] == r["a_bits"] for r in runs) else "weight bits")
        ax.set_ylabel("test accuracy (%)")
        ax.grid(alpha=0.3)
        if zoom:
            ax.set_ylim(max(0, fp32_acc - 12), fp32_acc + 1.5)
            ax.set_title("zoom: near FP32")
        else:
            ax.set_ylim(0, 100)
            ax.set_title("bits vs accuracy")
            ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "bits_vs_accuracy.png"), dpi=150)
    plt.close(fig)

    # --- bits vs cost: theoretical size, theoretical BOPs, measured CPU latency
    rs = {}
    for r in runs:   # cost depends only on bits and layer setting, not on method
        rs.setdefault(r["w_bits"], r)
    bits = sorted(rs)
    n_panels = 3 if real else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels, 4))
    labels = ["FP32"] + [f"W{b}A{rs[b]['a_bits']}" for b in bits[::-1]]
    sizes = [fp32_cost["size_mb"]] + [rs[b]["size_mb"] for b in bits[::-1]]
    bops = [fp32_cost["bops_g"]] + [rs[b]["bops_g"] for b in bits[::-1]]
    axes[0].bar(labels, sizes, color="#5b8def")
    axes[0].set_ylabel("packed weight size (MB)")
    axes[0].set_title("model size")
    axes[1].bar(labels, [fp32_cost["bops_g"] / b for b in bops], color="#e8833a")
    axes[1].set_ylabel("BOPs reduction vs FP32 (×)")
    axes[1].set_title("theoretical speed-up (BOPs)")
    for ax, vals, fmt in ((axes[0], sizes, "{:.2f}"), (axes[1], [fp32_cost["bops_g"] / b for b in bops], "{:.0f}×")):
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
    if real:
        names = [n for n in ("FP32", "FP16", "INT8-static") if n in real["results"]]
        lat = [real["results"][n]["latency_ms_b64"] for n in names]
        axes[2].bar(names, lat, color=["#9aa5b1", "#c0392b", "#2e9e5b"][:len(names)])
        axes[2].set_yscale("log")
        axes[2].set_ylabel("latency, batch 64 (ms, log)")
        th = real.get("meta", {}).get("threads", "?")
        axes[2].set_title(f"measured CPU latency (threads={th})\n<8 bit: no CPU kernel")
        for i, v in enumerate(lat):
            axes[2].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "bits_vs_cost.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(os.path.join(args.out, "qat"), exist_ok=True)
    device = train_device()

    train_ds, val_ds, test_ds, calib_pool = get_datasets(seed=args.seed, fake=args.fake)
    train_ld = make_loader(train_ds, args.batch_size, True, args.workers)
    val_ld = make_loader(val_ds, 256, False, args.workers)
    test_ld = make_loader(test_ds, 256, False, args.workers)
    calib_ld = make_loader(calib_pool, 128, True, args.workers)   # shuffled training images, eval transform

    fp32 = SmallCNN()
    fp32.load_state_dict(torch.load(os.path.join(args.out, "fp32.pt"), map_location="cpu"))
    fp32.eval()
    fp32_acc, _, ref_preds = evaluate(fp32.to(device), test_ld, device)
    ref_preds = ref_preds.cpu()
    fp32.cpu()
    # FP32 cost: same layers, 32 bit everywhere
    fp32_cost = model_cost(make_qmodel(fp32, 32, 32, keep_first_last_8bit=False))
    print(f"device={device}  FP32 test {fp32_acc:.2f}%  size {fp32_cost['size_mb']:.3f} MB  "
          f"{fp32_cost['macs_m']:.1f} M MACs")

    json_path = os.path.join(args.out, "bits_sweep.json")
    runs = []
    if args.resume and os.path.exists(json_path):
        with open(json_path) as f:
            runs = json.load(f)["runs"]
    done = {(r["method"], r["w_bits"], r["a_bits"], r["all_layers"]) for r in runs}

    for method in args.methods:
        for b in args.bits:
            a_bits = args.a_bits or b
            key = (method, b, a_bits, args.all_layers)
            if key in done:
                print(f"skip {method} W{b}A{a_bits} (already done)")
                continue
            print(f"\n== {LABELS[method]}  W{b}A{a_bits}")
            t0 = time.time()
            torch.manual_seed(args.seed)
            qm = build(method, fp32, b, a_bits, args, calib_ld, device)
            hist = []
            if method.startswith("qat"):
                before, _, _ = evaluate(qm, val_ld, device)
                print(f"    before QAT  val {before:.2f}%")
                hist = qat(qm, train_ld, val_ld, args.qat_epochs, args.qat_lr, device)
                torch.save(qm.state_dict(), os.path.join(args.out, "qat", f"{method}_w{b}a{a_bits}.pt"))
            val_acc, _, _ = evaluate(qm, val_ld, device)
            test_acc, _, preds = evaluate(qm, test_ld, device)
            agree = 100.0 * (preds.cpu() == ref_preds).float().mean().item()
            cost = model_cost(qm)
            r = {"method": method, "w_bits": b, "a_bits": a_bits, "all_layers": args.all_layers,
                 "test_acc": test_acc, "val_acc": val_acc, "agree_with_fp32": agree,
                 "size_mb": cost["size_mb"], "bops_g": cost["bops_g"],
                 "minutes": (time.time() - t0) / 60, "qat_history": hist}
            runs = [x for x in runs if (x["method"], x["w_bits"], x["a_bits"], x["all_layers"]) != key] + [r]
            print(f"    test {test_acc:.2f}% ({test_acc - fp32_acc:+.2f} pp)  agree {agree:.2f}%  "
                  f"size {cost['size_mb']:.3f} MB  {cost['bops_g']:.3f} GBOPs  {r['minutes']:.1f} min")
            write_tables(runs, fp32_acc, args.out)   # save after every run
            plot(runs, fp32_acc, fp32_cost, args.out, args.fig)

    print("\n" + write_tables(runs, fp32_acc, args.out))
    plot(runs, fp32_acc, fp32_cost, args.out, args.fig)
    print(f"\nfigures: {args.fig}/bits_vs_accuracy.png, {args.fig}/bits_vs_cost.png")


if __name__ == "__main__":
    main()
