"""Part 1-2: prepare CIFAR-10 and train the FP32 baseline.

Outputs (in --out):
  fp32.pt          best checkpoint by validation accuracy
  history.json     per-epoch train/val loss and accuracy
  curves.png       loss and accuracy curves
  summary.txt      architecture, parameter count, test accuracy
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn

from common import SmallCNN, count_params, evaluate, get_datasets, make_loader, train_device


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--fake", action="store_true", help="smoke test on random data")
    return p.parse_args()


def plot_curves(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = range(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, hist["train_loss"], label="train")
    ax[0].plot(ep, hist["val_loss"], label="validation")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cross-entropy loss"); ax[0].legend()
    ax[1].plot(ep, hist["train_acc"], label="train")
    ax[1].plot(ep, hist["val_acc"], label="validation")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy (%)"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = train_device()

    train_ds, val_ds, test_ds, _ = get_datasets(img_size=args.img_size, seed=args.seed, fake=args.fake)
    train_ld = make_loader(train_ds, args.batch_size, True, args.workers)
    val_ld = make_loader(val_ds, 256, False, args.workers)
    test_ld = make_loader(test_ds, 256, False, args.workers)
    print(f"device={device}  train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    model = SmallCNN().to(device)
    print(model)
    print(f"parameters: {count_params(model):,}")

    crit = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                          weight_decay=args.weight_decay, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_ld))

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best = -1.0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = correct = total = 0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * y.numel()
            correct += (out.argmax(1) == y).sum().item()
            total += y.numel()
        val_acc, val_loss, _ = evaluate(model, val_ld, device)
        hist["train_loss"].append(loss_sum / total)
        hist["train_acc"].append(100.0 * correct / total)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        if val_acc > best:  # keep the checkpoint with the best validation accuracy
            best = val_acc
            torch.save(model.state_dict(), os.path.join(args.out, "fp32.pt"))
        print(f"epoch {epoch:3d}  train {hist['train_loss'][-1]:.3f} / {hist['train_acc'][-1]:.1f}%  "
              f"val {val_loss:.3f} / {val_acc:.1f}%")

    model.load_state_dict(torch.load(os.path.join(args.out, "fp32.pt"), map_location=device))
    test_acc, test_loss, _ = evaluate(model, test_ld, device)
    minutes = (time.time() - t_start) / 60

    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(hist, f, indent=1)
    plot_curves(hist, os.path.join(args.out, "curves.png"))
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(f"{model}\n\nparameters: {count_params(model):,}\n"
                f"best val acc: {best:.2f}%\ntest acc: {test_acc:.2f}%  (loss {test_loss:.3f})\n"
                f"training time: {minutes:.1f} min on {device}\n")
    print(f"\nbest val {best:.2f}%   test {test_acc:.2f}%   ({minutes:.1f} min on {device})")


if __name__ == "__main__":
    main()
