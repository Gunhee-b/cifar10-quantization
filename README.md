# CIFAR-10 Small CNN + Post-Training Quantization

A compact CNN (0.29M parameters) trained on CIFAR-10 and quantized with PyTorch post-training quantization. FP32, FP16, INT8 dynamic and INT8 static are compared on file size, accuracy and CPU latency.

KC-ML2 Take-Home Project (CV Classification and Quantization) · Gunhee Bae

## Results

| Variant | Size (MB) | Test acc (%) | Same prediction as FP32 | CPU latency, batch 64, 8 threads (ms) |
| --- | --- | --- | --- | --- |
| FP32 | 1.169 | 89.02 | 100% | 40.28 |
| FP16 | 0.590 | 89.04 | 99.98% | 192.09 |
| INT8 dynamic | 1.169 | 89.03 | 99.96% | 39.53 |
| **INT8 static** | **0.301** | **88.99** | **99.12%** | **9.23 (4.36× faster)** |

![size and latency](figures/quant_summary.png)

**Key findings**
- **INT8 static PTQ:** 3.9× smaller with −0.03 pp accuracy.
- **Speed depends on the setting:** INT8 static is 4.36× faster with 8 threads, 1.13× with 1 thread, and slower than FP32 at batch 1 on a single thread.
- **FP16 on CPU:** halves the size but runs 5–23× slower, because the CPU has no fast FP16 kernels.
- **INT8 dynamic:** changes nothing for this model, because only the final Linear layer (0.45% of parameters) is quantized.

Analysis (Part 4): **[REPORT.md](REPORT.md)**

![training curves](figures/curves.png)

## Repository contents

```
.
├── common.py         # data splits, SmallCNN model, evaluation and timing helpers
├── train.py          # Part 1–2: preprocessing, training, curves, test accuracy
├── quantize.py       # Part 3: FP16 / INT8 dynamic / INT8 static PTQ and comparison
├── requirements.txt
├── figures/          # training curves, size and latency chart
└── REPORT.md         # Part 4: analysis
```

## How to run

Tested on macOS (Apple Silicon, M4 Pro), Python 3.11, PyTorch 2.15.0.

```bash
conda create -n quant python=3.11 -y
conda activate quant
python -m pip install -r requirements.txt

python train.py --epochs 30          # downloads CIFAR-10 to data/, writes results/
python quantize.py                   # 1 CPU thread
python quantize.py --threads 8       # 8 CPU threads
```

| Script output (`results/`) | Content |
| --- | --- |
| `summary.txt` | architecture, parameter count, test accuracy, training time |
| `curves.png`, `history.json` | training and validation loss and accuracy per epoch |
| `results.md`, `results.json` | size, accuracy, agreement with FP32, latency for each variant |
| `*.pt` | saved models for each precision |

Options: `--fake` runs a quick smoke test on random data without downloading CIFAR-10; `--calib-images N` sets the number of calibration images (default 1,024).

**Notes**
- **Quantization engine:** chosen automatically, `qnnpack` on ARM (Apple Silicon, Raspberry Pi-class boards) and `x86` on Intel/AMD.
- **Calibration data:** uses training images only; the test set is used only for final evaluation.
- **Deprecation warnings:** `torch.ao.quantization` prints them on recent PyTorch. The scripts still work; porting to `torchao` is listed as future work.
- **macOS setup:** if `python` points to a different interpreter than the conda env (for example through a shell alias), `torch` will not be found even though it is installed. Check with `python -m pip --version`.
