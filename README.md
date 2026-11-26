# CIFAR-10 Small CNN: Quantization from INT8 down to 2 Bits

A compact CNN (0.29M parameters) trained on CIFAR-10 and quantized two ways:
1. **Real INT8 kernels** with PyTorch post-training quantization: FP32, FP16, INT8 dynamic and INT8 static compared on file size, accuracy and CPU latency.
2. **Low-bit sweep (8 → 2 bits)** with simulated quantization: three PTQ methods and two QAT methods (STE, LSQ) compared on accuracy, model size and theoretical compute.

KC-ML2 Take-Home Project (CV Classification and Quantization) · Gunhee Bae

## Results

### INT8 with real kernels

| Variant | Size (MB) | Test acc (%) | Same prediction as FP32 | CPU latency, batch 64, 8 threads (ms) |
| --- | --- | --- | --- | --- |
| FP32 | 1.169 | 89.02 | 100% | 40.28 |
| FP16 | 0.590 | 89.04 | 99.98% | 192.09 |
| INT8 dynamic | 1.169 | 89.03 | 99.96% | 39.53 |
| **INT8 static** | **0.301** | **88.99** | **99.12%** | **9.23 (4.36× faster)** |

![size and latency](figures/quant_summary.png)

### Below 8 bits: PTQ vs. QAT

Test accuracy (%), weights and activations at the same bit width; first conv and classifier at 8 bits.

| Method | W8A8 | W6A6 | W4A4 | W3A3 | W2A2 |
| --- | --- | --- | --- | --- | --- |
| PTQ min-max, per-tensor | 88.96 | 88.79 | 80.63 | 40.03 | 10.00 |
| PTQ min-max, per-channel | 88.95 | 88.82 | 84.79 | 60.55 | 10.02 |
| PTQ MSE clipping, per-channel | 88.96 | 88.95 | 87.92 | 77.78 | 10.87 |
| QAT STE (10 epochs) | 88.99 | 89.05 | 88.81 | 83.04 | 30.35 |
| **QAT LSQ (10 epochs)** | **89.11** | **88.99** | **88.74** | **88.30** | **86.87** |
| Packed weight size (MB) / BOPs reduction vs FP32 | 0.29 / 16× | 0.22 / 28× | 0.15 / 60× | 0.11 / 100× | 0.08 / 190× |

![bits vs accuracy](figures/bits_vs_accuracy.png)

![bits vs cost](figures/bits_vs_cost.png)

**Key findings**
- **INT8 static PTQ:** 3.9× smaller with −0.03 pp accuracy. The simulated W8A8 result (88.96%) matches the real INT8 kernel (88.99%), which validates the simulation used for lower bits.
- **Speed depends on the setting:** INT8 static is 4.36× faster with 8 threads, 1.13× with 1 thread, and slower than FP32 at batch 1 on a single thread. FP16 halves the size but runs 5–23× slower on CPU.
- **Down to 6 bits, every method is free** (≤ 0.23 pp loss).
- **At 4 bits, the scale choice matters:** per-tensor −8.4 pp → per-channel −4.2 pp → MSE clipping −1.1 pp, all without training.
- **At 2 bits, all PTQ collapses to chance (10%).** QAT with a fixed max-based scale (STE) reaches only 30%; QAT with learned scales (LSQ) keeps **86.87% (−2.2 pp)** with 15× smaller weights than FP32.
- Sub-8-bit speed is theoretical (BOPs): CPUs have no 2–6 bit kernels, so only FP32 / FP16 / INT8 latency is measured.

Analysis (Part 4): **[REPORT.md](REPORT.md)**

![training curves](figures/curves.png)

## Repository contents

```
.
├── common.py         # data splits, SmallCNN model, evaluation and timing helpers
├── train.py          # Part 1–2: preprocessing, training, curves, test accuracy
├── quantize.py       # Part 3: FP16 / INT8 dynamic / INT8 static PTQ with real kernels
├── lowbit.py         # simulated quantizer (per-tensor / per-channel, min-max / MSE, STE, LSQ), BN folding, cost model
├── bitsweep.py       # 8 → 2 bit sweep: PTQ vs QAT, tables and figures
├── requirements.txt
├── figures/          # training curves, INT8 size/latency, bits vs accuracy, bits vs cost
└── REPORT.md         # Part 4: analysis
```

## How to run

Tested on macOS (Apple Silicon, M4 Pro), Python 3.11, PyTorch 2.15.0.

```bash
conda create -n quant python=3.11 -y
conda activate quant
python -m pip install -r requirements.txt

python train.py --epochs 30          # downloads CIFAR-10 to data/, writes results/
python quantize.py                   # INT8 with real kernels, 1 CPU thread
python quantize.py --threads 8       # 8 CPU threads (used by the bits-vs-cost figure)
python bitsweep.py                   # 8/6/4/3/2-bit sweep, 5 methods (about 10 min on M4 Pro GPU)
```

| Script output (`results/`) | Content |
| --- | --- |
| `summary.txt` | architecture, parameter count, test accuracy, training time |
| `curves.png`, `history.json` | training and validation loss and accuracy per epoch |
| `results.md`, `results.json` | size, accuracy, agreement with FP32, latency for each real-kernel variant |
| `bits_sweep.md`, `.csv`, `.json` | low-bit sweep: accuracy, agreement, packed size, BOPs, QAT validation history |
| `*.pt`, `qat/*.pt` | saved models for each precision and each QAT setting |

**Options**
- `quantize.py`: `--calib-images N` sets the number of calibration images (default 1,024).
- `bitsweep.py`: `--bits`, `--methods` (`ptq_tensor ptq_channel ptq_mse qat_ste qat_lsq`), `--qat-epochs` (default 10), `--a-bits 8` for weight-only quantization, `--all-layers` to also quantize the first conv and classifier, `--resume` to skip finished settings.
- All scripts: `--fake` runs a quick smoke test on random data without downloading CIFAR-10.

**Notes**
- **Quantization engine:** chosen automatically, `qnnpack` on ARM (Apple Silicon, Raspberry Pi-class boards) and `x86` on Intel/AMD.
- **Simulated low-bit quantization:** values are rounded to the low-bit integer grid and rescaled to float, so accuracy is exact but speed is not; size and BOPs are computed from the bit widths.
- **Data use:** calibration and QAT use training images only, QAT checkpoints are chosen on the validation split, and the test set is used only for final evaluation.
- **Deprecation warnings:** `torch.ao.quantization` prints them on recent PyTorch. The scripts still work; porting to `torchao` is listed as future work.
- **macOS setup:** if `python` points to a different interpreter than the conda env (for example through a shell alias), `torch` will not be found even though it is installed. Check with `python -m pip --version`.
