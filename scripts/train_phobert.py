"""Fine-tune vinai/phobert-base-v2 for ABSA on UIT-ViSFD.

Model and decision threshold are selected on dev; test is evaluated once with the best checkpoint.
Writes models/phobert/, reports/phobert.md, reports/phobert_metrics.json, reports/figures/phobert_training.png.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from voc.data import load_split
from voc.metrics import decode, evaluate
from voc.models.phobert import BASE_MODEL, N_CLASSES, AspectHead, PhoBertABSA, labels_to_classes, logits_to_proba
from voc.preprocess import segment, to_multi_hot
from voc.report import REPORTS, aspect_table, evaluate_dict, measure_latency, save_json, summary_table

SEED = 42
THRESHOLDS = np.round(np.arange(0.05, 0.71, 0.05), 2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def best_threshold(y: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    scores = {float(t): evaluate(y, decode(proba, t, True))["aspect_sentiment_macro_f1"] for t in THRESHOLDS}
    th = max(scores, key=scores.get)
    return th, scores[th]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--max-length", type=int, default=160)
    ap.add_argument("--grad-checkpointing", action="store_true")
    args = ap.parse_args()

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "none"
    print("device:", device, gpu)

    splits = {s: load_split(s) for s in ("train", "dev", "test")}
    y = {s: to_multi_hot(d["labels"]) for s, d in splits.items()}
    seg = {s: [segment(t) for t in d["comment"]] for s, d in splits.items()}

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    enc = {s: tokenizer(seg[s], truncation=True, max_length=args.max_length) for s in seg}
    lengths = [len(ids) for ids in enc["train"]["input_ids"]]
    print("train token length p50/p99/max:", np.percentile(lengths, 50), np.percentile(lengths, 99), max(lengths))

    encoder = AutoModel.from_pretrained(BASE_MODEL, add_pooling_layer=False)
    if args.grad_checkpointing:
        encoder.gradient_checkpointing_enable()
    model = AspectHead(encoder).to(device)

    def batches(split: str, shuffle: bool):
        idx = np.random.permutation(len(seg[split])) if shuffle else np.arange(len(seg[split]))
        targets = labels_to_classes(y[split])
        for i in range(0, len(idx), args.batch_size):
            b = idx[i : i + args.batch_size]
            padded = tokenizer.pad({"input_ids": [enc[split]["input_ids"][j] for j in b]}, return_tensors="pt")
            yield (padded["input_ids"].to(device), padded["attention_mask"].to(device),
                   torch.from_numpy(targets[b]).to(device))

    @torch.inference_mode()
    def predict(split: str) -> np.ndarray:
        model.eval()
        out = []
        for ids, mask, _ in batches(split, shuffle=False):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                out.append(logits_to_proba(model(ids, mask)))
        model.train()
        return np.concatenate(out)

    params = [
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": model.classifier.parameters(), "lr": args.head_lr},
    ]
    optimizer = torch.optim.AdamW(params, weight_decay=0.01)
    steps = args.epochs * ((len(seg["train"]) + args.batch_size - 1) // args.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    history, best = [], {"dev_f1": -1.0}
    save_dir = "models/phobert"
    t_start = time.perf_counter()
    model.train()
    for epoch in range(1, args.epochs + 1):
        t0, total = time.perf_counter(), 0.0
        for ids, mask, target in batches("train", shuffle=True):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(ids, mask)
            loss = loss_fn(logits.float().view(-1, N_CLASSES), target.view(-1))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(ids)
        th, dev_f1 = best_threshold(y["dev"], predict("dev"))
        row = {"epoch": epoch, "train_loss": total / len(seg["train"]), "dev_f1": dev_f1, "threshold": th,
               "seconds": time.perf_counter() - t0}
        history.append(row)
        print(json.dumps(row), flush=True)
        if dev_f1 > best["dev_f1"]:
            best = dict(row)
            PhoBertABSA(model, tokenizer, args.max_length, th, device).save(save_dir)
    train_seconds = time.perf_counter() - t_start
    print("best:", best)

    # Final evaluation with the best checkpoint.
    del model, optimizer
    torch.cuda.empty_cache()
    clf = PhoBertABSA.load(save_dir, device=device)
    dev_pred = decode(clf.predict_proba_segmented(seg["dev"]), clf.threshold, True)
    test_proba = clf.predict_proba_segmented(seg["test"])
    test_pred = decode(test_proba, clf.threshold, True)
    dev_m, test_m = evaluate(y["dev"], dev_pred), evaluate(y["test"], test_pred)
    np.save(REPORTS / "phobert_test_proba.npy", test_proba.astype(np.float32))

    texts = splits["test"]["comment"].tolist()
    lat = {"gpu_single": measure_latency(clf.predict, texts[:300]) if device == "cuda" else None}
    t0 = time.perf_counter()
    clf.predict(texts)
    lat["gpu_batch" if device == "cuda" else "cpu_batch"] = (time.perf_counter() - t0) * 1000 / len(texts)
    cpu = PhoBertABSA.load(save_dir, device="cpu")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    lat["cpu_single"] = measure_latency(cpu.predict, texts[:100])
    t0 = time.perf_counter()
    cpu.predict(texts[:500])
    lat["cpu_batch"] = (time.perf_counter() - t0) * 1000 / 500

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ep = [h["epoch"] for h in history]
    ax1.plot(ep, [h["train_loss"] for h in history], "o-", color="#e76f51", label="train loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["dev_f1"] for h in history], "s-", color="#2a9d8f", label="dev aspect+sentiment macro-F1")
    ax2.set_ylabel("dev macro-F1")
    fig.legend(loc="center right", bbox_to_anchor=(0.88, 0.5)); ax1.set_title("PhoBERT fine-tuning")
    fig.tight_layout(); fig.savefig(REPORTS / "figures" / "phobert_training.png", dpi=150)

    save_json({"model": BASE_MODEL, "args": vars(args), "best_epoch": best, "history": history,
               "dev": dev_m, "test": evaluate_dict(y["test"], test_pred), "latency_ms_per_comment": lat,
               "train_seconds": train_seconds, "gpu": gpu, "cpu": platform.processor()}, "phobert_metrics.json")

    hist_rows = "\n".join(f"| {h['epoch']} | {h['train_loss']:.4f} | {h['dev_f1']:.4f} | {h['threshold']} | "
                          f"{h['seconds']:.0f} |" for h in history)
    md = f"""# PhoBERT (vinai/phobert-base-v2) fine-tuned

**Setup.** Comments are normalized and word-segmented with pyvi (same function as at serving time), then
tokenized with the PhoBERT BPE tokenizer (max {args.max_length} tokens; the longest train comment has
{max(lengths)} tokens). The [CLS] vector feeds one 4-way softmax per aspect (none / Positive / Negative /
Neutral), trained with cross-entropy. AdamW (encoder lr {args.lr}, head lr {args.head_lr}, weight decay 0.01),
linear schedule with 10% warm-up, batch {args.batch_size}, fp16 mixed precision, {args.epochs} epochs, seed {SEED}.
Hardware: {gpu}.

**Model selection on dev only.** After every epoch the decision threshold is tuned on dev
({THRESHOLDS.min()}–{THRESHOLDS.max()}); the checkpoint with the best dev aspect+sentiment macro-F1 is kept
(epoch {best['epoch']}, threshold {best['threshold']}). Test is evaluated once with that checkpoint.

## Results

{summary_table({"dev": dev_m, "test": test_m})}

## Per aspect (test)

{aspect_table(y["test"], test_pred)}

## Training curve

| Epoch | Train loss | Dev macro-F1 | Best threshold | Seconds |
|---:|---:|---:|---:|---:|
{hist_rows}

![training](figures/phobert_training.png)

Total training time: {train_seconds / 60:.1f} min.

## Speed

| Setting | ms/comment |
|---|---:|
""" + "\n".join(f"| {k.replace('_', ', ')} | {v:.2f} |" for k, v in lat.items() if v is not None) + f"""

GPU: {gpu}. CPU: {platform.processor()}. "single" = one comment per call (incl. segmentation),
"batch" = batches of 64.

Full numbers: `reports/phobert_metrics.json`.
"""
    (REPORTS / "phobert.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
