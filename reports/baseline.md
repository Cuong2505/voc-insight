# Baseline: TF-IDF + Logistic Regression

**Setup.** Text is NFC-normalized, lowercased and word-segmented with pyvi. Features: word 1–2-gram TF-IDF
(segmented tokens) + character 2–5-gram TF-IDF. One logistic regression per label (30 = 10 aspects × 3 sentiments,
One-vs-Rest). At most one sentiment per aspect is kept (the gold data never has two). Seed 42.

**Model selection on dev only.** Grid: C ∈ [1.0, 4.0, 10.0], class_weight ∈ {None, balanced},
threshold ∈ 0.15–0.7 (step 0.05), selected by dev aspect+sentiment macro-F1.
Best: C = 4.0, class_weight = balanced, threshold = 0.4.

## Results

| | Aspect+sentiment macro-F1 | Aspect detection macro-F1 | Label macro-F1 (30) | Micro-F1 |
|---|---:|---:|---:|---:|
| dev | 0.7002 | 0.8119 | 0.4987 | 0.7303 |
| test | 0.6846 | 0.7992 | 0.5189 | 0.7193 |

## Per aspect (test)

| Aspect | Support | Detection F1 | Aspect+sentiment F1 |
|---|---:|---:|---:|
| BATTERY | 1014 | 0.9044 | 0.7517 |
| CAMERA | 588 | 0.8809 | 0.7182 |
| DESIGN | 398 | 0.7771 | 0.6824 |
| FEATURES | 711 | 0.7826 | 0.6619 |
| GENERAL | 1381 | 0.8291 | 0.7703 |
| PERFORMANCE | 1172 | 0.8383 | 0.7171 |
| PRICE | 569 | 0.8474 | 0.7053 |
| SCREEN | 269 | 0.7189 | 0.6269 |
| SER&ACC | 593 | 0.7886 | 0.7118 |
| STORAGE | 27 | 0.6250 | 0.5000 |

## Speed (CPU, Intel64 Family 6 Model 141 Stepping 1, GenuineIntel)

- Training (final fit): 30.8 s
- Latency, one comment per call (incl. segmentation): 9.30 ms/comment
- Throughput, whole test set in one batch: 1.19 ms/comment
  (≈ 11.9 s for 10,000 comments)

Metric definitions: see `src/voc/metrics.py`. Full numbers: `reports/baseline_metrics.json`.
