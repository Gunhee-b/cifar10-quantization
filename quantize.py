"""Part 3: post-training quantization (PTQ) and comparison on CPU.

Variants
  FP32          baseline
  FP16          weights and activations in half precision
  INT8-dynamic  dynamic quantization (only nn.Linear is supported, so convs stay FP32)
  INT8-static   static PTQ: Conv+BN+ReLU fusion, calibration on training images, INT8 convs

For each variant: file size, test accuracy, agreement with FP32 predictions,
and median CPU latency (batch 1 and batch 64).

Outputs (in --out): results.json, results.md, *.pt for each variant
"""
import argparse
import copy
import json
import os

import torch
import torch.nn as nn
from torch.ao.quantization import convert, get_default_qconfig, prepare, quantize_dynamic

from common import SmallCNN, evaluate, get_datasets, make_loader, quant_engine, time_inference


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    p.add_argument("--calib-images", type=int, default=1024, help="training images used for calibration")
    p.add_argument("--threads", type=int, default=1, help="CPU threads for timing (1 = edge-like)")
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fake", action="store_true", help="smoke test on random data")
    return p.parse_args()


def file_size_mb(model, path):
    torch.save(model.state_dict(), path)
    return os.path.getsize(path) / 1e6


def static_ptq(fp32_model, calib_loader, engine):
    m = copy.deepcopy(fp32_model).eval()
    m.fuse()                                   # Conv+BN+ReLU -> one fused module
    m.qconfig = get_default_qconfig(engine)    # observers: activations per-tensor, weights per engine default
    prepare(m, inplace=True)                   # insert observers
    with torch.no_grad():                      # calibration: record activation ranges
        for x, _ in calib_loader:
            m(x)
    convert(m, inplace=True)                   # replace modules with INT8 kernels
    return m


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    engine = quant_engine()
    torch.backends.quantized.engine = engine
    print(f"quantization engine: {engine}   timing threads: {args.threads}")

    _, _, test_ds, calib_pool = get_datasets(img_size=args.img_size, fake=args.fake)
    test_ld = make_loader(test_ds, 256, False, args.workers)
    n_calib = min(args.calib_images, len(calib_pool))
    calib_ds = torch.utils.data.Subset(calib_pool, range(n_calib))
    calib_ld = make_loader(calib_ds, 64, False, args.workers)

    fp32 = SmallCNN()
    fp32.load_state_dict(torch.load(os.path.join(args.out, "fp32.pt"), map_location="cpu"))
    fp32.eval()

    variants = {
        "FP32": (fp32, torch.float32),
        "FP16": (copy.deepcopy(fp32).half(), torch.float16),
        "INT8-dynamic": (quantize_dynamic(copy.deepcopy(fp32), {nn.Linear}, dtype=torch.qint8), torch.float32),
        "INT8-static": (static_ptq(fp32, calib_ld, engine), torch.float32),
    }

    results = {}
    ref_preds = None
    for name, (model, dtype) in variants.items():
        size = file_size_mb(model, os.path.join(args.out, f"{name.lower()}.pt"))
        try:
            acc, _, preds = evaluate(model, test_ld, "cpu", dtype)
            lat1 = time_inference(model, 1, args.img_size, dtype)
            lat64 = time_inference(model, 64, args.img_size, dtype, warmup=5, runs=20)
        except RuntimeError as e:   # e.g. an op without a CPU kernel for this dtype
            print(f"{name}: skipped ({str(e).splitlines()[0]})")
            continue
        if ref_preds is None:
            ref_preds = preds
        agree = 100.0 * (preds == ref_preds).float().mean().item()
        results[name] = {"size_mb": size, "test_acc": acc, "agree_with_fp32": agree,
                         "latency_ms_b1": lat1, "latency_ms_b64": lat64}
        print(f"{name:13s} size {size:6.3f} MB  acc {acc:6.2f}%  agree {agree:6.2f}%  "
              f"b1 {lat1:7.3f} ms  b64 {lat64:8.2f} ms")

    base = results["FP32"]
    lines = ["| Variant | Size (MB) | Size vs FP32 | Test acc (%) | Δ acc (pp) | Agree w/ FP32 (%) "
             "| Latency b=1 (ms) | Latency b=64 (ms) | Speed-up b=64 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['size_mb']:.3f} | {r['size_mb'] / base['size_mb']:.2f}× | "
                     f"{r['test_acc']:.2f} | {r['test_acc'] - base['test_acc']:+.2f} | {r['agree_with_fp32']:.2f} | "
                     f"{r['latency_ms_b1']:.3f} | {r['latency_ms_b64']:.2f} | "
                     f"{base['latency_ms_b64'] / r['latency_ms_b64']:.2f}× |")
    table = "\n".join(lines)
    meta = {"engine": engine, "threads": args.threads, "calib_images": n_calib,
            "torch": torch.__version__}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=1)
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write(f"engine={engine}, threads={args.threads}, calibration images={n_calib}, "
                f"torch {torch.__version__}\n\n{table}\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
