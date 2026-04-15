from typing import Any

from pydantic import BaseModel, Field


class SessionCreated(BaseModel):
    session_id: str
    duration_sec: float
    sample_rate: int
    num_samples: int


class EmotionProb(BaseModel):
    label: str
    prob: float


class StreamEvent(BaseModel):
    type: str = Field(..., description="hop | done | error | started")
    t_end_sec: float | None = None
    hop_index: int | None = None
    # Raw SER
    valence: float | None = None
    arousal: float | None = None
    dominance: float | None = None
    emotion_probs: list[EmotionProb] | None = None
    emotion_label_primary: str | None = None
    product_label: str | None = None
    # Smoothed
    valence_smoothed: float | None = None
    arousal_smoothed: float | None = None
    # ASR / semantic
    transcript: str | None = None
    semantic: dict[str, Any] | None = None
    # Fusion
    fusion_score: float | None = None
    state: str | None = None
    drivers: dict[str, float] | None = None
    confidence: float | None = None
    # Baseline (optional)
    msp_valence: float | None = None
    msp_arousal: float | None = None
    msp_dominance: float | None = None
    message: str | None = None
