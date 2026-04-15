"""Optional audEERING MSP-DIM baseline (dimensional regression).

Hub config has null vocab_size/num_labels (Transformers 5 rejects). Checkpoint uses
``classifier.dense`` / ``classifier.out_proj``; current HF class uses ``projector`` / ``classifier``.
We patch config and remap weights (see audEERING ``wav2vec2-large-robust-12-ft-emotion-msp-dim``).
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor, Wav2Vec2Config, Wav2Vec2ForSequenceClassification

logger = logging.getLogger(__name__)


def _load_audering_msp_state(model_id: str) -> dict[str, torch.Tensor]:
    try:
        wpath = hf_hub_download(model_id, "model.safetensors")
        from safetensors.torch import load_file

        return dict(load_file(wpath))
    except Exception:
        wpath = hf_hub_download(model_id, "pytorch_model.bin")
        return torch.load(wpath, map_location="cpu", weights_only=True)


def _remap_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.startswith("wav2vec2."):
            out[k] = v
        elif k == "classifier.dense.weight":
            out["projector.weight"] = v
        elif k == "classifier.dense.bias":
            out["projector.bias"] = v
        elif k == "classifier.out_proj.weight":
            out["classifier.weight"] = v
        elif k == "classifier.out_proj.bias":
            out["classifier.bias"] = v
    return out


def _build_msp_config_dict(model_id: str) -> dict:
    cfg_path = Path(hf_hub_download(model_id, "config.json"))
    with cfg_path.open() as f:
        d = json.load(f)
    if d.get("vocab_size") is None:
        d["vocab_size"] = 32
    if d.get("num_labels") is None:
        d["num_labels"] = 3
    # Checkpoint MLP is 1024->1024->3; hub lists classifier_proj_size=256 which breaks loading.
    d["classifier_proj_size"] = 1024
    return d


class MSPDimBaseline:
    """wav2vec2-large-robust-12-ft-emotion-msp-dim — V/A/D style regression (3 outputs)."""

    def __init__(self, model_id: str, device: str | None = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._lock = threading.Lock()
        self.extractor = AutoFeatureExtractor.from_pretrained(model_id)
        cfg_dict = _build_msp_config_dict(model_id)
        config = Wav2Vec2Config.from_dict(cfg_dict)
        self.model = Wav2Vec2ForSequenceClassification(config)
        raw_state = _load_audering_msp_state(model_id)
        remapped = _remap_state_dict(raw_state)
        self.model.load_state_dict(remapped, strict=True)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
        with self._lock:
            inputs = self.extractor(
                audio,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model(**inputs)
            logits = out.logits.float().cpu().numpy().ravel()
        if logits.size >= 3:
            # HF README: arousal, dominance, valence — 각각 약 0…1 (선형 헤드, 학습 타깃 스케일)
            arousal, dominance, valence = (
                float(logits[0]),
                float(logits[1]),
                float(logits[2]),
            )
            valence = float(np.clip(valence, 0.0, 1.0))
            arousal = float(np.clip(arousal, 0.0, 1.0))
            dominance = float(np.clip(dominance, 0.0, 1.0))
        else:
            valence = arousal = dominance = 0.0
        return {
            "msp_valence": valence,
            "msp_arousal": arousal,
            "msp_dominance": dominance,
        }
