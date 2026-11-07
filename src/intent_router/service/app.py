"""FastAPI app: POST /predict -> top-k intents with calibrated confidence and an auto-route flag.

MODEL_DIR=/path/to/serving_bundle uvicorn intent_router.service.app:app --port 8000
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from intent_router.service.predictor import OnnxIntentPredictor
from intent_router.service.schemas import HealthResponse, IntentScore, PredictRequest, PredictResponse


def _default_model_dir() -> str:
    from intent_router import config

    return str(config.SERVING_DIR)


def create_app(model_dir: str | None = None, threads: int | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        d = model_dir or os.environ.get("MODEL_DIR") or _default_model_dir()
        n = threads or int(os.environ.get("ORT_THREADS", "4"))
        app.state.predictor = OnnxIntentPredictor(d, threads=n)
        yield

    app = FastAPI(title="Banking77 intent router", version="0.1.0", lifespan=lifespan)

    def predictor(request: Request) -> OnnxIntentPredictor:
        p = getattr(request.app.state, "predictor", None)
        if p is None:  # pragma: no cover - only if lifespan did not run
            raise HTTPException(status_code=503, detail="model not loaded")
        return p

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        p = predictor(request)
        return HealthResponse(
            status="ok", model_version=p.version, n_intents=len(p.labels), threshold=p.threshold
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request) -> PredictResponse:
        p = predictor(request)
        pred = p.predict([req.text], top_k=req.top_k)[0]
        return PredictResponse(
            intent=pred.intent,
            confidence=pred.confidence,
            auto_route=pred.auto_route,
            threshold=p.threshold,
            top_k=[IntentScore(intent=i, confidence=c) for i, c in pred.top],
            model_version=p.version,
        )

    return app


app = create_app()
