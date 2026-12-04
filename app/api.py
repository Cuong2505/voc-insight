"""FastAPI service: POST /analyze returns aspect–sentiment pairs with confidence for each comment.

Run: uvicorn app.api:app --port 8000   (model dir from VOC_MODEL_DIR, default models/phobert-onnx)
Set VOC_DB=path/to.db to also store every analyzed comment in SQLite.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Protocol

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from voc.serving import AspectPrediction

MAX_BATCH = 100
MAX_CHARS = 2000


class Analyzer(Protocol):
    def analyze(self, texts: list[str]) -> list[list[AspectPrediction]]: ...


class AnalyzeRequest(BaseModel):
    """Either ``comment`` (one) or ``comments`` (up to 100)."""

    comment: str | None = Field(None, max_length=MAX_CHARS)
    comments: list[str] | None = Field(None, max_length=MAX_BATCH)

    @model_validator(mode="after")
    def _one_of(self) -> AnalyzeRequest:
        if (self.comment is None) == (self.comments is None):
            raise ValueError("provide exactly one of 'comment' or 'comments'")
        if self.comments is not None and (not self.comments or any(len(c) > MAX_CHARS for c in self.comments)):
            raise ValueError(f"'comments' must contain 1..{MAX_BATCH} strings of at most {MAX_CHARS} chars")
        return self

    def texts(self) -> list[str]:
        return [self.comment] if self.comment is not None else list(self.comments or [])


class AspectOut(BaseModel):
    aspect: str
    sentiment: str
    confidence: float


class CommentOut(BaseModel):
    comment: str
    aspects: list[AspectOut]


class AnalyzeResponse(BaseModel):
    model: str
    latency_ms: float
    results: list[CommentOut]


def create_app(analyzer: Analyzer | None = None, model_name: str = "phobert-base-v2 fine-tuned (ONNX)",
               db_path: str | None = None) -> FastAPI:
    """Build the app; ``analyzer`` is injectable for tests, otherwise the ONNX model is loaded at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.analyzer is None:
            from voc.serving import OnnxABSA

            app.state.analyzer = OnnxABSA(os.environ.get("VOC_MODEL_DIR", "models/phobert-onnx"))
        if db_path:
            from voc.store import connect

            app.state.db = connect(db_path)
        yield
        if app.state.db is not None:
            app.state.db.close()

    app = FastAPI(title="VoC Insight API", version="1.0.0", lifespan=lifespan,
                  description="Aspect-based sentiment analysis for Vietnamese phone reviews (UIT-ViSFD aspects).")
    app.state.analyzer = analyzer
    app.state.db = None

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "model": model_name, "model_loaded": request.app.state.analyzer is not None}

    @app.post("/analyze", response_model=AnalyzeResponse)
    def analyze(req: AnalyzeRequest, request: Request) -> AnalyzeResponse:
        texts = req.texts()
        if any(not t.strip() for t in texts):
            raise HTTPException(status_code=422, detail="comments must not be empty")
        t0 = time.perf_counter()
        preds = request.app.state.analyzer.analyze(texts)
        latency = (time.perf_counter() - t0) * 1000
        results = [CommentOut(comment=t, aspects=[AspectOut(**vars(a)) for a in p]) for t, p in zip(texts, preds)]
        if request.app.state.db is not None:
            from voc.store import insert_many

            insert_many(request.app.state.db, [
                {"text": t, "aspects": [(a.aspect, a.sentiment, a.confidence) for a in p], "source": "api"}
                for t, p in zip(texts, preds)
            ])
        return AnalyzeResponse(model=model_name, latency_ms=round(latency, 2), results=results)

    return app


app = create_app(db_path=os.environ.get("VOC_DB"))
