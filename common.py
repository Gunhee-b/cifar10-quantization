"""Shared pieces: data, model, evaluation and timing helpers."""
import platform
import time

import torch
import torch.nn as nn
from torch.ao.quantization import DeQuantStub, QuantStub
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


# ----------------------------------------------------------------------------- data
def get_transforms(img_size=32):
    train_tf = transforms.Compose([
        transforms.Resize(img_size),                 # CIFAR-10 is already 32x32; kept so the size is configurable
        transforms.RandomCrop(img_size, padding=4),  # augmentation (train only)
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),                       # [0, 255] -> [0, 1]
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD), # per-channel standardization
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    return train_tf, eval_tf


def get_datasets(root="data", img_size=32, val_size=5000, seed=0, fake=False):
    """Train / validation / test splits.

    The official training set (50k) is split into train (45k) and validation (5k).
    Validation uses the eval transform (no augmentation). The official test set (10k)
    is only used for final numbers.
    """
    train_tf, eval_tf = get_transforms(img_size)
    if fake:  # smoke test without downloading CIFAR-10
        mk = lambda n, tf, s: datasets.FakeData(n, (3, img_size, img_size), 10, tf, random_offset=s)
        full_train, full_train_eval, test = mk(600, train_tf, 0), mk(600, eval_tf, 0), mk(200, eval_tf, 1)
        val_size = 100
    else:
        full_train = datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
        full_train_eval = datasets.CIFAR10(root, train=True, download=True, transform=eval_tf)
        test = datasets.CIFAR10(root, train=False, download=True, transform=eval_tf)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(full_train), generator=g).tolist()
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    train = Subset(full_train, train_idx)
    val = Subset(full_train_eval, val_idx)
    calib_pool = Subset(full_train_eval, train_idx)  # calibration data comes from train, never from test
    return train, val, test, calib_pool


def make_loader(ds, batch_size, shuffle, workers=2):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      persistent_workers=workers > 0)


# ----------------------------------------------------------------------------- model
def conv_bn_relu(cin, cout):
    # Conv-BN-ReLU as separate modules so they can be fused before quantization
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
    )


class SmallCNN(nn.Module):
    """Compact VGG-style CNN (~0.29M parameters).

    32x32 -> [32,32] -> pool -> [64,64] -> pool -> [128,128] -> pool -> GAP -> FC(10)
    QuantStub / DeQuantStub mark where tensors enter and leave the INT8 region.
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.quant = QuantStub()
        self.features = nn.Sequential(
            conv_bn_relu(3, 32), conv_bn_relu(32, 32), nn.MaxPool2d(2),
            conv_bn_relu(32, 64), conv_bn_relu(64, 64), nn.MaxPool2d(2),
            conv_bn_relu(64, 128), conv_bn_relu(128, 128), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(128, num_classes)
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return self.dequant(x)

    def fuse(self):
        """Fuse Conv+BN+ReLU in place (eval mode) for quantization."""
        for m in self.features:
            if isinstance(m, nn.Sequential):
                torch.ao.quantization.fuse_modules(m, ["0", "1", "2"], inplace=True)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- devices
def train_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def quant_engine():
    """qnnpack for ARM CPUs (Apple Silicon, Raspberry Pi-class boards), x86 otherwise."""
    arm = platform.machine().lower() in ("arm64", "aarch64")
    engine = "qnnpack" if arm else "x86"
    if engine not in torch.backends.quantized.supported_engines:
        engine = torch.backends.quantized.supported_engines[-1]
    return engine


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, loader, device="cpu", dtype=None):
    """Return (accuracy %, mean loss, predictions)."""
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    correct = total = 0
    loss_sum = 0.0
    preds = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if dtype is not None:
            x = x.to(dtype)
        out = model(x).float()
        loss_sum += crit(out, y).item()
        p = out.argmax(1)
        preds.append(p.cpu())
        correct += (p == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total, loss_sum / total, torch.cat(preds)


@torch.no_grad()
def time_inference(model, batch_size, img_size=32, dtype=torch.float32, warmup=20, runs=100):
    """Median CPU latency (ms) for one forward pass of `batch_size` images."""
    model.eval()
    x = torch.randn(batch_size, 3, img_size, img_size).to(dtype)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2]
