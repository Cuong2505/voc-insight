"""Zero-shot ABSA with Gemini: JSON output validated in code, every call cached on disk."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ValidationError, field_validator

from voc.preprocess import ASPECTS, LABEL_INDEX, LABELS, SENTIMENTS

PROMPT_VERSION = "v1"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
CACHE_DIR = Path("reports/llm_cache")

SYSTEM_PROMPT = """Bạn là hệ thống phân tích cảm xúc theo khía cạnh (aspect-based sentiment analysis) cho bình luận
tiếng Việt về điện thoại trên sàn thương mại điện tử.

Khía cạnh (chỉ dùng đúng các mã sau):
- SCREEN: màn hình (độ sáng, màu, cảm ứng màn hình, kích thước màn hình).
- CAMERA: camera, chụp ảnh, quay phim.
- FEATURES: tính năng (vân tay, nhận diện khuôn mặt, wifi, sóng, bluetooth, loa, âm thanh, cảm biến, phần mềm, hệ điều hành).
- BATTERY: pin, thời lượng pin, sạc.
- PERFORMANCE: hiệu năng (tốc độ, mượt hay lag, chơi game, chip, RAM, nóng máy).
- STORAGE: bộ nhớ trong, dung lượng lưu trữ, thẻ nhớ.
- DESIGN: thiết kế, kiểu dáng, màu sắc vỏ, chất liệu, cầm nắm.
- PRICE: giá cả. Nhắc tới giá mà không khen chê rõ ràng thì là Neutral.
- GENERAL: đánh giá chung về máy (máy tốt, ổn, hài lòng, thất vọng...).
- SER&ACC: dịch vụ và phụ kiện (nhân viên, cửa hàng, giao hàng, bảo hành, đổi trả, tai nghe, sạc kèm theo, ốp).

Cảm xúc: Positive, Negative, Neutral. Mỗi khía cạnh xuất hiện tối đa một lần trong một bình luận.
Chỉ ghi khía cạnh được nhắc tới trong bình luận; bình luận không nói gì về điện thoại thì trả về danh sách rỗng.

Đầu vào là danh sách bình luận có id. Trả về JSON đúng schema:
{"results": [{"id": <id>, "aspects": [{"aspect": "<ASPECT>", "sentiment": "<Sentiment>"}]}]}
Mỗi id đầu vào phải có đúng một phần tử trong results."""


class AspectSentiment(BaseModel):
    aspect: str
    sentiment: str

    @field_validator("aspect")
    @classmethod
    def _aspect(cls, v: str) -> str:
        if v not in ASPECTS:
            raise ValueError(f"unknown aspect {v!r}")
        return v

    @field_validator("sentiment")
    @classmethod
    def _sentiment(cls, v: str) -> str:
        if v not in SENTIMENTS:
            raise ValueError(f"unknown sentiment {v!r}")
        return v


class CommentResult(BaseModel):
    id: int
    aspects: list[AspectSentiment]


class BatchResult(BaseModel):
    results: list[CommentResult]


def validate_response(text: str, ids: Sequence[int]) -> dict[int, list[str]]:
    """Parse and validate a model response; return ``{id: [aspect#sentiment, ...]}``.

    Raises ``ValueError`` if the JSON is malformed, uses unknown labels, or misses/duplicates ids.
    """
    try:
        parsed = BatchResult.model_validate_json(text)
    except ValidationError as e:
        raise ValueError(f"invalid JSON response: {e.errors()[:3]}") from e
    got = [r.id for r in parsed.results]
    if sorted(got) != sorted(ids):
        raise ValueError(f"ids mismatch: expected {sorted(ids)}, got {sorted(got)}")
    out: dict[int, list[str]] = {}
    for r in parsed.results:
        labels: list[str] = []
        seen: set[str] = set()
        for a in r.aspects:
            if a.aspect not in seen:  # keep the first sentiment if an aspect is repeated
                seen.add(a.aspect)
                labels.append(f"{a.aspect}#{a.sentiment}")
        out[r.id] = labels
    return out


def labels_to_proba(label_lists: Sequence[Sequence[str]]) -> np.ndarray:
    """LLM output has no calibrated scores: predicted labels get probability 1."""
    y = np.zeros((len(label_lists), len(LABELS)), dtype=np.float32)
    for i, labels in enumerate(label_lists):
        for lab in labels:
            y[i, LABEL_INDEX[lab]] = 1.0
    return y


class GeminiABSA:
    """Batches comments into one request, validates the JSON and caches raw responses."""

    def __init__(self, model: str = DEFAULT_MODEL, batch_size: int = 10, cache_dir: Path = CACHE_DIR,
                 max_retries: int = 4, min_interval: float = 0.0) -> None:
        self.model = model
        self.batch_size = batch_size
        self.cache_path = cache_dir / f"{model}_{PROMPT_VERSION}.jsonl"
        self.max_retries = max_retries
        self.min_interval = min_interval
        self._cache = self._load_cache()
        self._client = None
        self._last_call = 0.0

    def _load_cache(self) -> dict[str, dict]:
        if not self.cache_path.exists():
            return {}
        rows = (json.loads(line) for line in self.cache_path.read_text(encoding="utf-8").splitlines() if line)
        return {r["key"]: r for r in rows}

    def _key(self, payload: str) -> str:
        return hashlib.sha256(f"{self.model}|{PROMPT_VERSION}|{payload}".encode()).hexdigest()

    def client(self):
        if self._client is None:
            from dotenv import load_dotenv
            from google import genai

            load_dotenv()
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set (put it in .env)")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _call(self, payload: str) -> dict:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=BatchResult,
            temperature=0.0,
        )
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        t0 = time.perf_counter()
        resp = self.client().models.generate_content(model=self.model, contents=payload, config=config)
        self._last_call = time.monotonic()
        usage = resp.usage_metadata
        return {
            "text": resp.text,
            "latency_s": time.perf_counter() - t0,
            "input_tokens": getattr(usage, "prompt_token_count", None) or 0,
            "output_tokens": (getattr(usage, "candidates_token_count", None) or 0)
            + (getattr(usage, "thoughts_token_count", None) or 0),
        }

    def predict_batch(self, texts: Sequence[str]) -> tuple[list[list[str]], dict]:
        """Labels for up to ``batch_size`` comments plus the (possibly cached) call record."""
        ids = list(range(1, len(texts) + 1))
        payload = json.dumps([{"id": i, "comment": t} for i, t in zip(ids, texts)], ensure_ascii=False)
        key = self._key(payload)
        record = self._cache.get(key)
        if record is None:
            last_err: Exception | None = None
            for attempt in range(self.max_retries):
                try:
                    rec = self._call(payload)
                    validate_response(rec["text"], ids)
                    record = {"key": key, "payload": payload, "attempts": attempt + 1, **rec}
                    break
                except Exception as e:  # network/quota/invalid JSON -> back off and retry
                    last_err = e
                    time.sleep(min(60, 5 * 2**attempt))
            if record is None:
                raise RuntimeError(f"Gemini failed after {self.max_retries} attempts: {last_err}")
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._cache[key] = record
        parsed = validate_response(record["text"], ids)
        return [parsed[i] for i in ids], record

    def predict_labels(self, texts: Sequence[str]) -> tuple[list[list[str]], list[dict]]:
        labels, records = [], []
        for i in range(0, len(texts), self.batch_size):
            lab, rec = self.predict_batch(texts[i : i + self.batch_size])
            labels.extend(lab)
            records.append(rec)
        return labels, records

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return labels_to_proba(self.predict_labels(texts)[0])
