"""Export the fine-tuned PhoBERT to ONNX, quantize to int8, and check accuracy/speed on test.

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


def export() -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    DST.mkdir(parents=True, exist_ok=True)
    clf = PhoBertABSA.load(SRC, device="cpu")
    model = clf.model.eval()
    enc = clf.tokenizer(["máy dùng ổn_định , pin trâu"], return_tensors="pt")
    torch.onnx.export(
        model,
        (enc["input_ids"], enc["attention_mask"]),
        str(DST / "model.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(DST / "model.onnx"), str(DST / "model.int8.onnx"), weight_type=QuantType.QInt8)
    for f in SRC.iterdir():
        if f.name not in {"model.pt", "config.json"}:
            shutil.copy(f, DST / f.name)


def main() -> None:
    export()
    test = load_split("test")
    y = to_multi_hot(test["labels"])
    texts = test["comment"].tolist()
    seg = [segment(t) for t in texts]

    torch_proba = np.load(REPORTS / "phobert_test_proba.npy")
    threshold = PhoBertABSA.load(SRC, device="cpu").threshold
    rows = {"PyTorch fp32 (reference)": evaluate(y, decode(torch_proba, threshold, True))}
    info = {}
    for name, fname in (("ONNX fp32", "model.onnx"), ("ONNX int8 (dynamic quantization)", "model.int8.onnx")):
        m = OnnxABSA(DST, fname)
        t0 = time.perf_counter()
        proba = m.predict_proba_segmented(seg)
        batch_ms = (time.perf_counter() - t0) * 1000 / len(seg)
        rows[name] = evaluate(y, decode(proba, m.threshold, True))
        info[name] = {
            "file": fname,
            "size_mb": (DST / fname).stat().st_size / 1e6,
            "cpu_batch_ms_per_comment": batch_ms,
            "cpu_single_ms_per_comment": measure_latency(lambda t: m.predict_proba(t), texts[:200]),
            "max_abs_prob_diff_vs_torch": float(np.abs(proba - torch_proba).max()),
            "pred_agreement_vs_torch": float((decode(proba, threshold, True) == decode(torch_proba, threshold, True))
                                             .all(axis=1).mean()),
        }
    save_json({"metrics": rows, "onnx": info, "cpu": platform.processor()}, "onnx_metrics.json")
    lines = "\n".join(
        f"| {k} | {v['size_mb']:.0f} | {v['cpu_single_ms_per_comment']:.1f} | {v['cpu_batch_ms_per_comment']:.1f} | "
        f"{v['pred_agreement_vs_torch'] * 100:.1f}% |" for k, v in info.items())
    md = f"""# Model compression for deployment (ONNX + int8)

The best PhoBERT checkpoint is exported to ONNX (opset 17) and quantized with ONNX Runtime dynamic int8
quantization (weights int8, activations quantized on the fly). Serving (FastAPI, Streamlit) then needs only
`onnxruntime` + the tokenizer, no PyTorch. Same threshold as the PyTorch model; evaluated on the full test set.

## Accuracy (test, n = {len(texts)})

{summary_table(rows)}

## Size and CPU speed ({platform.processor()})

| Variant | Size (MB) | ms/comment, one per call | ms/comment, batch 32 | Same prediction as PyTorch |
|---|---:|---:|---:|---:|
{lines}

PyTorch checkpoint (`model.pt`, fp32) for reference: {(SRC / 'model.pt').stat().st_size / 1e6:.0f} MB.
"""
    (REPORTS / "onnx.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
