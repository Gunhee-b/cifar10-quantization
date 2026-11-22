# Analysis: Post-Training Quantization of a Small CNN on CIFAR-10

Gunhee Bae · KC-ML2 Take-Home Project (CV Classification and Quantization)

## 1. Setup

| Item | Setting |
| --- | --- |
| Data | CIFAR-10; official train set split 45,000 / 5,000 (train / validation, seed 0); official test set (10,000) used only for final numbers |
| Preprocessing | Per-channel normalization; random crop (padding 4) and horizontal flip for training only |
| Model | VGG-style CNN: 6 × (Conv3×3–BN–ReLU), 3 max-pools, global average pooling, FC(128→10). **288,746 parameters** |
| Training | SGD (momentum 0.9, Nesterov, weight decay 5e-4), OneCycle LR (max 0.05), batch 128, 30 epochs, Apple M4 Pro GPU (MPS), **2.1 min** |
| FP32 result | best validation **88.92%**, test **89.02%** |
| Quantization | PyTorch eager-mode PTQ, engine `qnnpack` (ARM CPU). Calibration: 1,024 training images (never test images) |
| Timing | CPU only, median of 100 runs (batch 1) / 20 runs (batch 64) after warm-up, 1 and 8 threads |

![training curves](figures/curves.png)

Validation accuracy fluctuates while the learning rate is high (epochs 1–18) and settles as OneCycle anneals it; the final train/validation gap is about 4 pp (93.3% vs 88.9%), so overfitting is mild.

## 2. Results

| Variant | Size (MB) | Test acc (%) | Δ acc (pp) | Same prediction as FP32 | Batch 64, 1 thread (ms) | Batch 64, 8 threads (ms) | Batch 1, 8 threads (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | 1.169 | 89.02 | — | 100% | 53.05 | 40.28 | 0.866 |
| FP16 | 0.590 | 89.04 | +0.02 | 99.98% | 1242.38 | 192.09 | 20.205 |
| INT8 dynamic | 1.169 | 89.03 | +0.01 | 99.96% | 48.93 | 39.53 | 1.146 |
| **INT8 static** | **0.301** | **88.99** | **−0.03** | **99.12%** | 46.97 (1.13×) | **9.23 (4.36×)** | 0.462 (1.87×) |

![size and latency](figures/quant_summary.png)

## 3. Effect of quantization on accuracy

**Static INT8 PTQ costs almost nothing in accuracy (−0.03 pp)**, while shrinking the model 3.9×. Two details matter:

- **Accuracy hides changed predictions.** INT8 agrees with FP32 on 99.12% of test images, so about 88 of 10,000 predictions changed. Some flipped from right to wrong and others from wrong to right, so the accuracy barely moved. Agreement with the FP32 model is a stricter check than accuracy alone.
- **Why the drop is small.** BatchNorm is folded into the convolutions before quantization, the activations after ReLU are non-negative with a moderate range, and 1,024 calibration images were enough to estimate those ranges. The model is also small (no extreme outlier channels), which keeps per-tensor activation scales accurate.

## 4. Compression vs. precision

| Precision | What changes | What I observed |
| --- | --- | --- |
| FP16 | 16-bit weights and activations | 2× smaller, accuracy unchanged, but **23× slower on CPU (1 thread)**. CPUs have no fast FP16 convolution kernels; FP16 pays off on GPUs or NPUs with native FP16 units |
| INT8 dynamic | Only `nn.Linear` is quantized; activations quantized at run time | **No size or speed gain.** The only Linear layer (FC 128→10) holds 1,290 parameters, 0.45% of the model. Dynamic quantization suits Linear/LSTM-heavy models (e.g. Transformers), not CNNs |
| INT8 static | Conv+BN+ReLU fused; weights and activations INT8 with calibrated scales | 3.9× smaller, −0.03 pp, fastest when the integer kernels can run in parallel |

**The speed gain depends on the hardware and how the model is run, not only on the bit width.**

- With **8 threads and batch 64**, INT8 static is **4.36× faster** (40.3 → 9.2 ms). INT8 scales well with threads (47.0 → 9.2 ms), FP32 hardly does (53.1 → 40.3 ms).
- With **1 thread**, the gain shrinks to 1.13×. At **batch 1, 1 thread**, INT8 is even slower than FP32 (0.85 vs 0.53 ms). For a 0.29M-parameter model, a single image is so little work that fixed costs dominate: quantizing the input, dequantizing the output and per-call overhead.
- In a smoke test of the same script on an x86 cloud CPU (`x86` engine, random weights), INT8 static was about 12× faster at batch 64 with one thread. The same code gave very different speed-ups on different CPUs and quantization engines.

So the claim "INT8 is faster" has to be measured on the target device, at the target batch size and thread count.

## 5. Benefits for edge deployment

- **Memory and storage.** 1.17 MB → 0.30 MB. On microcontrollers or memory-limited boards, 4× smaller weights decide whether the model fits at all, and reduce memory traffic, which often costs more energy than computation.
- **Latency and energy, when supported.** Integer multiply–accumulate is cheaper than floating point, and NPUs and DSPs on edge SoCs are usually built for INT8. The 4.36× gain above came only from a generic CPU kernel; dedicated INT8 hardware typically gives more.
- **Accuracy is preserved** with PTQ alone (no retraining), which keeps deployment cheap.
- **Caveat.** The benefit requires a runtime with optimized INT8 kernels for the target (here `qnnpack`). Without them, as at batch 1 here, quantization can even be slower.

## 6. Limitations and next steps

- Timings come from a laptop CPU (Apple M4 Pro), not a real edge device, and from a single run per setting. **Next:** run the same `quantize.py` on a RUBIK Pi 3 (ARM, Qualcomm SoC) and on its NPU.
- `torch.ao.quantization` is deprecated in recent PyTorch. **Next:** port to `torchao` (PT2E export with an XNNPACK backend) and compare kernels.
- Calibration size fixed at 1,024 images and default per-tensor activation observers. **Next:** sweep calibration size (32 / 256 / 1,024) and try histogram observers.
- PTQ only. **Next:** quantization-aware training (QAT) and lower precisions (INT4 weights) to see where accuracy starts to break.
