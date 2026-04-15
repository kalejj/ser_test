"""Fuse acoustic SER signals with semantic flags."""

from __future__ import annotations

from ser.semantic import SemanticResult


def fuse(
    valence: float,
    arousal: float,
    semantic: SemanticResult,
    speech_ratio: float,
) -> tuple[float, dict[str, float], str]:
    """
    Returns fusion_score (0..1 higher = more concern), driver weights, coarse state.
    """
    acoustic_stress = (1.0 - valence) * 0.5 + arousal * 0.5
    sem_score = 0.0
    if semantic.complaint:
        sem_score += 0.15
    if semantic.cancellation:
        sem_score += 0.12
    if semantic.escalation:
        sem_score += 0.25
    if semantic.risk_keyword:
        sem_score += 0.3
    if semantic.positive_phrase and semantic.text_sentiment_hint > 0:
        sem_score -= 0.1

    fusion = min(
        1.0,
        max(
            0.0,
            acoustic_stress * 0.55 + sem_score + max(0.0, 0.2 - speech_ratio) * 0.1,
        ),
    )

    drivers = {
        "acoustic": float(acoustic_stress),
        "semantic": float(min(1.0, max(0.0, sem_score * 2))),
    }

    # Positive transcript + mild acoustic negativity -> soften
    if semantic.positive_phrase and valence > 0.5 and not semantic.complaint:
        fusion *= 0.85

    if fusion >= 0.72 and (semantic.escalation or semantic.risk_keyword):
        state = "escalation-risk"
    elif fusion >= 0.55 and (semantic.complaint or valence < 0.4):
        state = "frustrated"
    elif semantic.positive_phrase and valence > 0.52 and not semantic.complaint:
        state = "positive"
    elif fusion >= 0.45 or arousal > 0.62:
        state = "tense"
    else:
        state = "neutral"

    return fusion, drivers, state
