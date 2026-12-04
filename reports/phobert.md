# PhoBERT (vinai/phobert-base-v2) fine-tuned

**Setup.** Comments are normalized and word-segmented with pyvi (same function as at serving time), then
tokenized with the PhoBERT BPE tokenizer (max 160 tokens; the longest train comment has
160 tokens). The [CLS] vector feeds one 4-way softmax per aspect (none / Positive / Negative /
Neutral), trained with cross-entropy. AdamW (encoder lr 3e-05, head lr 0.001, weight decay 0.01),
linear schedule with 10% warm-up, batch 16, fp16 mixed precision, 10 epochs, seed 42.
Hardware: NVIDIA GeForce RTX 3050 Laptop GPU.

**Model selection on dev only.** After every epoch the decision threshold is tuned on dev
(0.05–0.7); the checkpoint with the best dev aspect+sentiment macro-F1 is kept
(epoch 10, threshold 0.4). Test is evaluated once with that checkpoint.

## Results

| | Aspect+sentiment macro-F1 | Aspect detection macro-F1 | Label macro-F1 (30) | Micro-F1 |
|---|---:|---:|---:|---:|
| dev | 0.8167 | 0.8954 | 0.6545 | 0.8401 |
| test | 0.8149 | 0.8959 | 0.6890 | 0.8481 |

## Per aspect (test)

| Aspect | Support | Detection F1 | Aspect+sentiment F1 |
|---|---:|---:|---:|
| BATTERY | 1014 | 0.9699 | 0.8816 |
| CAMERA | 588 | 0.9589 | 0.8833 |
| DESIGN | 398 | 0.9031 | 0.8478 |
| FEATURES | 711 | 0.8933 | 0.8231 |
| GENERAL | 1381 | 0.9131 | 0.8819 |
| PERFORMANCE | 1172 | 0.9187 | 0.8362 |
| PRICE | 569 | 0.9246 | 0.7925 |
| SCREEN | 269 | 0.8566 | 0.7929 |
| SER&ACC | 593 | 0.8620 | 0.8232 |
| STORAGE | 27 | 0.7586 | 0.5862 |

## Training curve

| Epoch | Train loss | Dev macro-F1 | Best threshold | Seconds |
|---:|---:|---:|---:|---:|
| 1 | 0.6197 | 0.6613 | 0.4 | 129 |
| 2 | 0.2790 | 0.7604 | 0.1 | 109 |
| 3 | 0.1737 | 0.7967 | 0.1 | 109 |
| 4 | 0.1033 | 0.7974 | 0.25 | 108 |
| 5 | 0.0557 | 0.8134 | 0.5 | 109 |
| 6 | 0.0280 | 0.8070 | 0.4 | 107 |
| 7 | 0.0458 | 0.8154 | 0.6 | 125 |
| 8 | 0.0098 | 0.8034 | 0.1 | 106 |
| 9 | 0.0250 | 0.8122 | 0.45 | 125 |
| 10 | 0.0193 | 0.8167 | 0.4 | 126 |

![training](figures/phobert_training.png)

Total training time: 21.4 min.

## Speed

| Setting | ms/comment |
|---|---:|
| gpu, single | 17.01 |
| gpu, batch | 9.78 |
| cpu, single | 53.83 |
| cpu, batch | 76.26 |

GPU: NVIDIA GeForce RTX 3050 Laptop GPU. CPU: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel. "single" = one comment per call (incl. segmentation),
"batch" = batches of 64.

Full numbers: `reports/phobert_metrics.json`.
