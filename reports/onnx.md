# Model compression for deployment (ONNX + int8)

The best PhoBERT checkpoint is exported to ONNX (opset 17). Serving (FastAPI, Streamlit) then needs only
`onnxruntime` + the tokenizer, no PyTorch. Same decision threshold as the PyTorch model (0.4).

## Choosing the int8 quantization (dev set)

ONNX Runtime dynamic quantization (int8 weights, activations quantized on the fly). The default setting
(all ops incl. the embedding `Gather`, one scale per tensor) loses ~10 points, so four variants were compared
on dev; fp32 ONNX scores 0.8167 on dev.

| Variant | Dev aspect+sentiment macro-F1 | Size (MB) | |
|---|---:|---:|---|
| all ops, per-tensor (ORT default) | 0.7408 | 135 | |
| all ops, per-channel, reduce_range | 0.7948 | 136 | |
| MatMul only, per-tensor | 0.7304 | 283 | |
| MatMul only, per-channel, reduce_range | 0.8046 | 284 | ✅ chosen |

## Accuracy (test, n = 2224)

| | Aspect+sentiment macro-F1 | Aspect detection macro-F1 | Label macro-F1 (30) | Micro-F1 |
|---|---:|---:|---:|---:|
| PyTorch fp32 (reference) | 0.8149 | 0.8959 | 0.6890 | 0.8481 |
| ONNX fp32 | 0.8149 | 0.8959 | 0.6890 | 0.8481 |
| ONNX int8 (MatMul only, per-channel, reduce_range) | 0.7894 | 0.8809 | 0.6565 | 0.8249 |

## Size and CPU speed (Intel64 Family 6 Model 141 Stepping 1, GenuineIntel)

| Variant | Size (MB) | ms/comment, one per call | ms/comment, batches of 32 (length-sorted) | Same prediction as PyTorch |
|---|---:|---:|---:|---:|
| ONNX fp32 | 538 | 30.9 | 30.1 | 100.0% |
| ONNX int8 (MatMul only, per-channel, reduce_range) | 284 | 15.7 | 13.2 | 66.6% |

**Decision:** the API and dashboard serve the fp32 graph by default, because it keeps the full test F1; the int8 graph is
half the size and twice as fast on CPU but loses ~2.5 points on test, so it is only a fallback for memory-limited hosting
(`VOC_ONNX_FILE=model.int8.onnx`).
