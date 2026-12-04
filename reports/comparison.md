# Comparison: TF-IDF + LR vs fine-tuned PhoBERT vs Gemini zero-shot

All numbers come from `reports/*_metrics.json`, `reports/gemini_*.json` (produced by the scripts in `scripts/`).
Hyper-parameters and thresholds were chosen on dev only. The Gemini sample is a fixed random subset of
300 test comments (seed 42, `reports/llm_sample_ids.json`); local models are scored on the same rows
and on the full test set.

## Accuracy on the same 300 test comments

| | Aspect+sentiment macro-F1 | Aspect detection macro-F1 | Label macro-F1 (30) | Micro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 0.7440 | 0.8444 | 0.6230 | 0.7346 |
| PhoBERT fine-tuned | 0.8104 | 0.8899 | 0.7286 | 0.8540 |
| Gemini zero-shot (gemini-3.5-flash-lite) | 0.7430 | 0.8295 | 0.6000 | 0.7871 |

## Accuracy on the full test set (n = 2224, local models only)

| | Aspect+sentiment macro-F1 | Aspect detection macro-F1 | Label macro-F1 (30) | Micro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 0.6846 | 0.7992 | 0.5189 | 0.7193 |
| PhoBERT fine-tuned | 0.8149 | 0.8959 | 0.6890 | 0.8481 |

## Latency and cost

| Model | Setting | ms / comment | Time for 10,000 comments | Cost for 10,000 comments |
|---|---|---:|---:|---:|
| TF-IDF + LR | CPU, one per call | 9.3 | 12 s CPU | $0 (no API fee) |
| PhoBERT (PyTorch, GPU) | NVIDIA GeForce RTX 3050 Laptop GPU, one per call | 17.0 | 98 s GPU | $0 (no API fee) |
| PhoBERT (ONNX fp32, deployed) | CPU, one per call | 30.9 | 301 s CPU | $0 (no API fee) |
| PhoBERT (ONNX int8, fallback) | CPU, one per call | 15.7 | 132 s CPU | $0 (no API fee) |
| Gemini gemini-3.5-flash-lite | API, 10 comments per request | 448 | 75 min sequential | $2.02 |

Gemini cost = measured tokens per comment × list price (USD / 1M tokens, Standard tier, checked 2026-12-05:
gemini-3.5-flash-lite: input $0.3, output $2.5;
thinking tokens are billed as output). Local models have no per-call fee; their cost is the machine they run on.

A second LLM, `gemini-3.8-flash`, was also tried on the same sample on 2026-12-05, but the API returned
`503 UNAVAILABLE` ("high demand") for most requests (only 4 of 30 batches completed after ~1 hour of retries),
so it is not reported. The 4 completed batches are kept in `reports/llm_cache/` and the run can be resumed with
`python scripts/run_llm.py --model gemini-3.8-flash`.

## Decision: deploy fine-tuned PhoBERT

- **Accuracy:** on the same 300 comments PhoBERT scores 0.810 aspect+sentiment macro-F1 vs 0.743 for Gemini
  zero-shot and 0.744 for TF-IDF + LR; on the full test set it beats the baseline by 13.0 points.
- **Speed:** ~31 ms per comment on a laptop CPU (no GPU needed to serve) vs ~450 ms per comment for Gemini even
  when 10 comments share one request.
- **Cost and control:** no per-call fee, works offline, and customer comments never leave the company's servers.
  Gemini would cost about $2.02 per 10,000 comments at today's list price, and is exposed to price
  changes and outages (seen on 2026-12-05).
- **Where the LLM still helps:** no training data needed and new aspects can be added by editing the prompt;
  that makes it a good tool for the weekly written report (one call per week, not per comment) and for
  labelling new data.
- **Trade-off accepted:** the 538 MB fp32 ONNX model is served rather than the int8 one (half the size), because
  int8 cost ~2.5 F1 points on test (see `reports/onnx.md`).
