# Analysis: Quantizing a Small CNN on CIFAR-10, from INT8 down to 2 Bits

Gunhee Bae · KC-ML2 Take-Home Project (CV Classification and Quantization)

## 1. Setup

| Item | Setting |
| --- | --- |
| Data | CIFAR-10; official train set split 45,000 / 5,000 (train / validation, seed 0); official test set (10,000) used only for final numbers |
| Preprocessing | Per-channel normalization; random crop (padding 4) and horizontal flip for training only |
| Model | VGG-style CNN: 6 × (Conv3×3–BN–ReLU), 3 max-pools, global average pooling, FC(128→10). **288,746 parameters** |
| Training | SGD (momentum 0.9, Nesterov, weight decay 5e-4), OneCycle LR (max 0.05), batch 128, 30 epochs, Apple M4 Pro GPU (MPS), **2.1 min** |
| FP32 result | best validation **88.92%**, test **89.02%** |
| INT8 PTQ (Sections 2–4) | PyTorch eager-mode PTQ, engine `qnnpack` (ARM CPU). Calibration: 1,024 training images (never test images) |
| Timing | CPU only, median of 100 runs (batch 1) / 20 runs (batch 64) after warm-up, 1 and 8 threads |
| Low-bit sweep (Section 5) | Simulated quantization at 8 / 6 / 4 / 3 / 2 bits (weights = activations), BN folded into conv. First conv and classifier kept at 8 bits. Calibration on 1,024 training images. QAT: 10 epochs from the FP32 weights, SGD lr 0.005 with cosine decay, checkpoint chosen on validation |

![training curves](figures/curves.png)

Validation accuracy fluctuates while the learning rate is high (epochs 1–18) and settles as OneCycle anneals it; the final train/validation gap is about 4 pp (93.3% vs 88.9%), so overfitting is mild.

## 2. Results (real INT8 kernels)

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

## 5. Going below 8 bits: PTQ vs. QAT

PyTorch has CPU kernels only for FP32, FP16 and INT8, so 2–6 bit models are **simulated**: values are rounded to the integer grid of the given bit width and scaled back to float. This gives the exact accuracy that a real low-bit kernel would give, but not its speed. Speed is therefore reported as theoretical cost (packed weight size and BOPs = MACs × weight bits × activation bits) next to the measured INT8 latency. As a check, the simulated W8A8 per-tensor PTQ (88.96%) matches PyTorch's real INT8 kernel (88.99%).

| Method | How the quantization scale is chosen | Training |
| --- | --- | --- |
| PTQ min-max, per-tensor | largest absolute value of the whole layer | none |
| PTQ min-max, per-channel | largest value of each output channel | none |
| PTQ MSE clipping, per-channel | clipping range that minimizes the quantization error (some outliers clipped) | none |
| QAT STE | weights: per-channel max, recomputed each step; activations: fixed from calibration. Rounding passed through with a straight-through estimator | 10 epochs |
| QAT LSQ | scales are trainable parameters (Learned Step Size Quantization, Esser et al., 2020), initialized from MSE calibration | 10 epochs |

**Test accuracy (%), FP32 = 89.02**

| Method | W8A8 | W6A6 | W4A4 | W3A3 | W2A2 |
| --- | --- | --- | --- | --- | --- |
| PTQ min-max, per-tensor | 88.96 | 88.79 | 80.63 | 40.03 | 10.00 |
| PTQ min-max, per-channel | 88.95 | 88.82 | 84.79 | 60.55 | 10.02 |
| PTQ MSE clipping, per-channel | 88.96 | 88.95 | 87.92 | 77.78 | 10.87 |
| QAT STE | 88.99 | 89.05 | 88.81 | 83.04 | 30.35 |
| **QAT LSQ** | **89.11** | **88.99** | **88.74** | **88.30** | **86.87** |
| Packed weight size (MB) / BOPs reduction vs FP32 | 0.29 / 16× | 0.22 / 28× | 0.15 / 60× | 0.11 / 100× | 0.08 / 190× |

![bits vs accuracy](figures/bits_vs_accuracy.png)

![bits vs cost](figures/bits_vs_cost.png)

**What the sweep shows**

- **Down to 6 bits, quantization is free** for every method (at most −0.23 pp). INT8 is a conservative choice for this model.
- **At 4 bits, how the scale is chosen decides the result.** With only 16 levels, one large value sets the step size for the whole tensor. Per-tensor min-max loses 8.4 pp; giving each output channel its own scale halves the loss (−4.2 pp); clipping rare outliers to get finer steps for the bulk of the values (MSE) brings it to −1.1 pp, still without any training.
- **At 3 and 2 bits, PTQ breaks.** At 2 bits every PTQ variant is at chance level (10%). Five quantized layers are stacked, and each adds error that the next layer cannot correct without training.
- **QAT recovers most of the loss, but only if the scale can adapt.** STE-QAT matches FP32 at 4 bits (−0.2 pp) but reaches only 30% at 2 bits. Its weight scale is fixed to the channel maximum; with the 2-bit grid {−2, −1, 0, 1} × scale, every weight smaller than half the maximum rounds to zero, so most weights are effectively pruned, and training cannot change that. LSQ learns the scale together with the weights and reaches **88.30% at 3 bits (−0.7 pp) and 86.87% at 2 bits (−2.2 pp)**, already at 79.6% validation accuracy after the first epoch.
- **Agreement with FP32 means something different for QAT.** PTQ models at 8 bits agree with FP32 on 99.2–99.5% of images, while QAT models agree on only about 96% at the same accuracy. QAT adds 10 epochs of training and produces a different model of the same quality, not a copy. For QAT, accuracy is the right metric; agreement measures PTQ fidelity. For the same reason, small gains over FP32 (e.g. +0.09 pp for LSQ W8A8) are within run-to-run noise, not an effect of quantization.
- **Cost.** W2A2 needs 15× less weight storage than FP32 (1.15 → 0.08 MB packed) and 190× fewer bit operations. This is less than the ideal 256× because the first conv and the classifier stay at 8 bits. These are theoretical numbers; a real speed-up needs hardware or kernels that support 2–4 bit arithmetic. QAT costs about one minute per setting on the M4 Pro GPU, against seconds for PTQ.

**Practical choice:** with INT8 hardware, use INT8 PTQ (free). With 4-bit support, MSE-clipped per-channel PTQ costs 1.1 pp with no training, and QAT closes the gap. 3 and 2 bits are usable only with QAT with learned scales (LSQ).

## 6. Benefits for edge deployment

- **Memory and storage.** 1.17 MB → 0.30 MB at INT8, and down to about 0.08 MB at 2 bits with LSQ-QAT (−2.2 pp). On microcontrollers or memory-limited boards, smaller weights decide whether the model fits at all, and reduce memory traffic, which often costs more energy than computation.
- **Latency and energy, when supported.** Integer multiply–accumulate is cheaper than floating point, and NPUs and DSPs on edge SoCs are usually built for INT8 (some also for INT4). The 4.36× gain above came only from a generic CPU kernel; dedicated INT8 hardware typically gives more.
- **Accuracy is preserved** with PTQ alone at 8 and 6 bits (no retraining), which keeps deployment cheap. Below that, precision becomes a trade between training cost and model size.
- **Caveat.** The benefit requires a runtime with optimized kernels for the target bit width (here `qnnpack` for INT8). Without them, as at batch 1 here, quantization can even be slower.

## 7. Limitations and next steps

- Timings come from a laptop CPU (Apple M4 Pro), not a real edge device, and from a single run per setting. **Next:** run the same `quantize.py` on a RUBIK Pi 3 (ARM, Qualcomm SoC) and on its NPU.
- Sub-8-bit speed is theoretical (BOPs), not measured. **Next:** export INT4 / W4A8 models to a runtime with low-bit kernels and measure.
- Each low-bit result is a single run (one seed); differences below about 0.3 pp should not be over-interpreted. **Next:** 3 seeds per setting.
- Weights and activations always used the same bit width, and the first and last layers stayed at 8 bits. **Next:** weight-only quantization (`--a-bits 8`), quantizing all layers (`--all-layers`), and longer QAT at 2 bits.
- `torch.ao.quantization` is deprecated in recent PyTorch. **Next:** port to `torchao` (PT2E export with an XNNPACK backend) and compare kernels.
