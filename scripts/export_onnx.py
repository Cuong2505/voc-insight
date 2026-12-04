"""Export the fine-tuned PhoBERT to ONNX, pick an int8 quantization on dev, check accuracy/speed on test.

Writes models/phobert-onnx/ (model.onnx, model.int8.onnx, tokenizer, voc_config.json),
reports/onnx.md and reports/onnx_metrics.json.
"""

from __future__ import annotations

import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from voc.data import load_split
from voc.metrics import decode, evaluate
from voc.models.phobert import PhoBertABSA
from voc.preprocess import segment, to_multi_hot
from voc.report import REPORTS, measure_latency, save_json, summary_table
from voc.serving import OnnxABSA

SRC = Path("models/phobert")
DST = Path("models/phobert-onnx")

# Dynamic (weight-only) int8 quantization variants; the best on dev becomes model.int8.onnx.
VARIANTS: dict[str, dict] = {
    "all ops, per-tensor (ORT default)": {},
    "all ops, per-channel, reduce_range": {"per_channel": True, "reduce_range": True},
    "MatMul only, per-tensor": {"op_types_to_quantize": ["MatMul"]},
    "MatMul only, per-channel, reduce_range": {"op_types_to_quantize": ["MatMul"], "per_channel": True,
                                               "reduce_range": True},
}


def export() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    clf = PhoBertABSA.load(SRC, device="cpu")
    enc = clf.tokenizer(["máy dùng ổn_định , pin trâu"], return_tensors="pt")
    torch.onnx.export(
        clf.model.eval(),
        (enc["input_ids"], enc["attention_mask"]),
        str(DST / "model.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    for f in SRC.iterdir():
        if f.name not in {"model.pt", "config.json"}:
            shutil.copy(f, DST / f.name)


def select_quantization(dev_seg: list[str], y_dev: np.ndarray) -> tuple[str, dict[str, dict]]:
    """Quantize with every variant, score on dev, keep the best as model.int8.onnx."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    results: dict[str, dict] = {}
    for i, (name, kwargs) in enumerate(VARIANTS.items()):
        path = DST / f"tmp_q{i}.onnx"
        quantize_dynamic(str(DST / "model.onnx"), str(path), weight_type=QuantType.QInt8, **kwargs)
        m = OnnxABSA(DST, path.name)
        f1 = evaluate(y_dev, decode(m.predict_proba_segmented(dev_seg), m.threshold, True))
        results[name] = {"file": path.name, "dev_f1": f1["aspect_sentiment_macro_f1"],
                         "size_mb": path.stat().st_size / 1e6}
        print(name, results[name])
    best = max(results, key=lambda k: results[k]["dev_f1"])
    shutil.move(DST / results[best]["file"], DST / "model.int8.onnx")
    for r in results.values():
        (DST / r["file"]).unlink(missing_ok=True)
    return best, results


def main() -> None:
    export()
    dev, test = load_split("dev"), load_split("test")
    dev_seg = [segment(t) for t in dev["comment"]]
    ref = OnnxABSA(DST, "model.onnx")
    y_dev = to_multi_hot(dev["labels"])
    dev_fp32 = evaluate(y_dev, decode(ref.predict_proba_segmented(dev_seg), ref.threshold, True))
    best, variants = select_quantization(dev_seg, y_dev)

    y = to_multi_hot(test["labels"])
    texts = test["comment"].tolist()
    seg = [segment(t) for t in texts]
    torch_proba = np.load(REPORTS / "phobert_test_proba.npy")
    threshold = ref.threshold
    rows = {"PyTorch fp32 (reference)": evaluate(y, decode(torch_proba, threshold, True))}
    info = {}
    for name, fname in (("ONNX fp32", "model.onnx"), (f"ONNX int8 ({best})", "model.int8.onnx")):
        m = OnnxABSA(DST, fname)
        t0 = time.perf_counter()
        proba = m.predict_proba_segmented(seg)
        batch_ms = (time.perf_counter() - t0) * 1000 / len(seg)
        rows[name] = evaluate(y, decode(proba, threshold, True))
        info[name] = {
            "file": fname,
            "size_mb": (DST / fname).stat().st_size / 1e6,
            "cpu_batch_ms_per_comment": batch_ms,
            "cpu_single_ms_per_comment": measure_latency(lambda t: m.predict_proba(t), texts[:200]),
            "pred_agreement_vs_torch": float((decode(proba, threshold, True) == decode(torch_proba, threshold, True))
                                             .all(axis=1).mean()),
        }
    save_json({"metrics": rows, "onnx": info, "dev_fp32_f1": dev_fp32["aspect_sentiment_macro_f1"],
               "quantization_variants_dev": variants, "chosen": best, "cpu": platform.processor()},
              "onnx_metrics.json")

    var_lines = "\n".join(f"| {k} | {v['dev_f1']:.4f} | {v['size_mb']:.0f} |" + (" ✅ chosen |" if k == best else " |")
                          for k, v in variants.items())
    lines = "\n".join(
        f"| {k} | {v['size_mb']:.0f} | {v['cpu_single_ms_per_comment']:.1f} | {v['cpu_batch_ms_per_comment']:.1f} | "
        f"{v['pred_agreement_vs_torch'] * 100:.1f}% |" for k, v in info.items())
    md = f"""# Model compression for deployment (ONNX + int8)

The best PhoBERT checkpoint is exported to ONNX (opset 17). Serving (FastAPI, Streamlit) then needs only
`onnxruntime` + the tokenizer, no PyTorch. Same decision threshold as the PyTorch model ({threshold}).

## Choosing the int8 quantization (dev set)

ONNX Runtime dynamic quantization (int8 weights, activations quantized on the fly). The default setting
(all ops incl. the embedding `Gather`, one scale per tensor) loses ~10 points, so four variants were compared
on dev; fp32 ONNX scores {dev_fp32['aspect_sentiment_macro_f1']:.4f} on dev.

| Variant | Dev aspect+sentiment macro-F1 | Size (MB) | |
|---|---:|---:|---|
{var_lines}

## Accuracy (test, n = {len(texts)})

{summary_table(rows)}

## Size and CPU speed ({platform.processor()})

| Variant | Size (MB) | ms/comment, one per call | ms/comment, batches of 32 (length-sorted) | Same prediction as PyTorch |
|---|---:|---:|---:|---:|
{lines}

**Decision:** the API and dashboard serve the fp32 graph by default, because it keeps the full test F1; the int8 graph is
half the size and twice as fast on CPU but loses ~2.5 points on test, so it is only a fallback for memory-limited hosting
(`VOC_ONNX_FILE=model.int8.onnx`).
"""
    (REPORTS / "onnx.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
