"""MERaLiON-SER-v1: categorical logits + dimensional VAD."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForAudioClassification, AutoProcessor


def _patch_logspace_for_meta_init() -> None:
    """Transformers v5 builds models on meta device; MERaLiON calls torch.logspace without device=."""
    _orig = torch.logspace

    def _safe(*args, **kwargs):
        kwargs.setdefault("device", "cpu")
        return _orig(*args, **kwargs)

    torch.logspace = _safe  # type: ignore[method-assign]


def _restore_logspace(_orig) -> None:
    torch.logspace = _orig  # type: ignore[method-assign]


def _tensor_from_output(out: Any, key: str) -> torch.Tensor:
    if isinstance(out, dict):
        return out[key]
    v = getattr(out, key, None)
    if v is None:
        raise KeyError(key)
    return v


class MERaLiONSER:
    def __init__(self, model_id: str, device: str | None = None) -> None:
        self.model_id = model_id
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._lock = threading.Lock()
        self.processor = AutoProcessor.from_pretrained(model_id)
        _orig_ls = torch.logspace
        try:
            _patch_logspace_for_meta_init()
            self.model = AutoModelForAudioClassification.from_pretrained(
                model_id,
                trust_remote_code=True,
            )
        finally:
            _restore_logspace(_orig_ls)
        self.model.to(self.device)
        self.model.eval()
        cfg = self.model.config
        raw = getattr(cfg, "id2label", {}) or {}
        self.id2label: dict[int, str] = {int(k): str(v) for k, v in dict(raw).items()}

    @torch.inference_mode()
    def predict(self, audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
        """audio: float32 mono, ~16 kHz. Matches HF card: attention_mask + only model kwargs."""
        with self._lock:
            inputs = self.processor(
                audio,
                sampling_rate=sample_rate,
                return_tensors="pt",
                return_attention_mask=True,
            )
            fwd = {k: v.to(self.device) for k, v in inputs.items() if k in ("input_features", "attention_mask")}
            if not fwd:
                fwd = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model(**fwd)
        logits_t = _tensor_from_output(out, "logits").float()
        if logits_t.dim() > 1:
            logits_t = logits_t[0]
        logits = logits_t.cpu().numpy().ravel()
        dims_t = _tensor_from_output(out, "dims").float()
        if dims_t.dim() > 1:
            dims_t = dims_t[0]
        dims = dims_t.cpu().numpy().ravel()
        probs = torch.softmax(logits_t.cpu(), dim=-1).numpy().ravel()
        labels = [self.id2label.get(i, str(i)) for i in range(len(probs))]
        v, a, d = float(dims[0]), float(dims[1]), float(dims[2]) if dims.size > 2 else 0.5
        primary_i = int(np.argmax(probs))
        return {
            "emotion_probs": {labels[i]: float(probs[i]) for i in range(len(labels))},
            "emotion_label_primary": labels[primary_i],
            "valence": v,
            "arousal": a,
            "dominance": d,
        }


def map_product_label(
    valence: float,
    arousal: float,
    emotion_primary: str,
    probs: dict[str, float],
) -> str:
    """Map model outputs to coarse product labels (heuristic)."""
    ep = emotion_primary.lower()
    angry_p = probs.get("Angry", probs.get("angry", 0.0))
    fearful_p = probs.get("Fearful", probs.get("fearful", 0.0))
    sad_p = probs.get("Sad", probs.get("sad", 0.0))
    happy_p = probs.get("Happy", probs.get("happy", 0.0))

    if angry_p > 0.25 and valence < 0.45:
        return "frustrated"
    if fearful_p > 0.22 or (arousal > 0.65 and valence < 0.5):
        return "anxious"
    if happy_p > 0.35 and valence > 0.55:
        return "positive"
    if sad_p > 0.28 and valence < 0.42:
        return "sad"
    if arousal > 0.62 and valence < 0.48:
        return "tense"
    if "angry" in ep and angry_p > 0.2:
        return "angry"
    return "neutral"
