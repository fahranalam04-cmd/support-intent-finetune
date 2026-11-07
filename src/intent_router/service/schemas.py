"""Request / response contract of the routing API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Raw customer message")
    top_k: int = Field(3, ge=1, le=10, description="How many ranked intents to return")

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must contain non-whitespace characters")
        return v


class IntentScore(BaseModel):
    intent: str
    confidence: float = Field(..., ge=0.0, le=1.0, description="Temperature-calibrated probability")


class PredictResponse(BaseModel):
    intent: str = Field(..., description="Top-1 intent")
    confidence: float = Field(..., ge=0.0, le=1.0)
    auto_route: bool = Field(..., description="True if confidence >= threshold (else send to a human agent)")
    threshold: float
    top_k: list[IntentScore]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    n_intents: int
    threshold: float
