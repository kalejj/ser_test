"""Trend tracking, confidence."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class TrendTracker:
    maxlen: int = 8
    vals_v: deque[float] = field(init=False)
    vals_a: deque[float] = field(init=False)

    def __post_init__(self) -> None:
        self.vals_v = deque(maxlen=self.maxlen)
        self.vals_a = deque(maxlen=self.maxlen)

    def push(self, v: float, a: float) -> tuple[str, str]:
        self.vals_v.append(v)
        self.vals_a.append(a)
        tv = "flat"
        ta = "flat"
        if len(self.vals_v) >= 2:
            dv = self.vals_v[-1] - self.vals_v[0]
            if dv > 0.03:
                tv = "up"
            elif dv < -0.03:
                tv = "down"
        if len(self.vals_a) >= 2:
            da = self.vals_a[-1] - self.vals_a[0]
            if da > 0.03:
                ta = "up"
            elif da < -0.03:
                ta = "down"
        return tv, ta


def confidence_from(speech_ratio: float, vad_min: float, transcript_len: int) -> float:
    c = 0.5 + 0.5 * min(1.0, speech_ratio / max(vad_min, 0.05))
    if transcript_len < 2:
        c *= 0.92
    return float(max(0.0, min(1.0, c)))


def confidence_acoustic(speech_ratio: float, vad_min: float) -> float:
    """SER hop용: VAD 비율만 반영(전사와 무관)."""
    c = 0.5 + 0.5 * min(1.0, speech_ratio / max(vad_min, 0.05))
    return float(max(0.0, min(1.0, c)))
