"""flush_tail: 스트림이 hop 그리드에 맞지 않게 끝날 때 마지막 hop."""

import numpy as np
from unittest.mock import MagicMock

from ser.config import Settings
from ser.pipeline import PipelineResources, SessionPipeline


def _fake_ser_out():
    return {
        "emotion_probs": {"neutral": 1.0},
        "valence": 0.5,
        "arousal": 0.5,
        "dominance": 0.5,
        "emotion_label_primary": "neutral",
    }


def _feed_samples(p: SessionPipeline, total: int, chunk: int = 800) -> None:
    for i in range(0, total, chunk):
        p.append_chunk(np.zeros(min(chunk, total - i), dtype=np.float32))


def test_flush_tail_empty_when_grid_aligned():
    s = Settings()
    mock_m = MagicMock()
    mock_m.predict.return_value = _fake_ser_out()
    res = PipelineResources(settings=s, meralion=mock_m, msp=None)
    p = SessionPipeline(res, window_sec=1.0, hop_sec=1.0)
    _feed_samples(p, 16000 * 3)
    assert p.flush_tail() == []


def test_flush_tail_one_when_partial_hop():
    s = Settings()
    mock_m = MagicMock()
    mock_m.predict.return_value = _fake_ser_out()
    res = PipelineResources(settings=s, meralion=mock_m, msp=None)
    p = SessionPipeline(res, window_sec=1.0, hop_sec=1.0)
    _feed_samples(p, 16000 * 3 + 3200)
    out = p.flush_tail()
    assert len(out) == 1
    assert out[0]["type"] == "hop"
