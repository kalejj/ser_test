"""Streaming SER pipeline (음성만). STT는 main WebSocket에서 WhisperLiveKit 태스크로 처리."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ser.config import Settings
from ser.models.meralion import MERaLiONSER, map_product_label
from ser.models.msp_dim import MSPDimBaseline
from ser.preprocess import prepare_window_for_model
from ser.audio_io import RingBuffer
from ser.postprocess import TrendTracker, confidence_acoustic


@dataclass
class PipelineResources:
    settings: Settings
    meralion: MERaLiONSER
    msp: MSPDimBaseline | None = None


class SessionPipeline:
    def __init__(
        self,
        res: PipelineResources,
        *,
        window_sec: float | None = None,
        hop_sec: float | None = None,
        enable_msp_dim: bool = True,
    ) -> None:
        self.s = res.settings
        self.meralion = res.meralion
        self.msp = res.msp
        self._enable_msp_dim = bool(enable_msp_dim)
        w = float(window_sec if window_sec is not None else self.s.window_sec)
        h = float(hop_sec if hop_sec is not None else self.s.hop_sec)
        self._window_sec = w
        self._hop_sec = h
        self._window_samples = int(w * self.s.sample_rate)
        self._hop_samples = int(h * self.s.sample_rate)
        self.ring = RingBuffer(max_samples=self._window_samples)
        self._next_hop_at_samples = self._window_samples
        self.hop_index = 0
        self.trend = TrendTracker(maxlen=8)

    def append_chunk(self, chunk: np.ndarray) -> list[dict[str, Any]]:
        """Append one chunk of float32 mono @ sample_rate; return list of hop events."""
        chunk = np.asarray(chunk, dtype=np.float32).ravel()
        if chunk.size == 0:
            return []
        self.ring.append(chunk)
        tw = self.ring.total_written
        if tw < self._window_samples:
            return []
        events: list[dict[str, Any]] = []
        if tw >= self._next_hop_at_samples:
            self.hop_index += 1
            ev = self._run_hop()
            if ev is not None:
                events.append(ev)
            self._next_hop_at_samples += self._hop_samples
        return events

    def flush_tail(self) -> list[dict[str, Any]]:
        """스트림이 hop 그리드 중간에서 끝난 경우 마지막 링 버퍼 윈도우로 hop 한 번 더 낸다."""
        tw = self.ring.total_written
        if tw < self._window_samples:
            return []
        rem = (tw - self._window_samples) % self._hop_samples
        if rem == 0:
            return []
        self.hop_index += 1
        ev = self._run_hop()
        return [ev] if ev is not None else []

    def _run_hop(self) -> dict[str, Any] | None:
        ws = self._window_samples
        window, have = self.ring.last_window(ws)
        x, speech_ratio = prepare_window_for_model(window, self.s.sample_rate, self.s.vad_energy_db)
        t_end = self.ring.total_written / self.s.sample_rate
        ser = self.meralion.predict(x, self.s.sample_rate)
        probs_map = ser["emotion_probs"]
        v_raw, a_raw = ser["valence"], ser["arousal"]
        d_raw = ser.get("dominance", 0.5)
        primary = ser["emotion_label_primary"]
        product = map_product_label(v_raw, a_raw, primary, probs_map)

        msp_out: dict[str, float] = {}
        if self._enable_msp_dim and self.msp is not None:
            msp_out = self.msp.predict(x, self.s.sample_rate)

        trend_v, trend_a = self.trend.push(v_raw, a_raw)
        conf = confidence_acoustic(speech_ratio, self.s.vad_min_speech_ratio)

        probs_list = sorted(
            [{"label": k, "prob": float(v)} for k, v in probs_map.items()],
            key=lambda z: z["prob"],
            reverse=True,
        )[:7]

        ev: dict[str, Any] = {
            "type": "hop",
            "t_end_sec": float(t_end),
            "window_sec": float(self._window_sec),
            "hop_sec": float(self._hop_sec),
            "hop_index": self.hop_index,
            "valence": v_raw,
            "arousal": a_raw,
            "dominance": d_raw,
            "emotion_probs": probs_list,
            "emotion_label_primary": primary,
            "product_label": product,
            "confidence": conf,
            "valence_trend": trend_v,
            "arousal_trend": trend_a,
        }
        if msp_out:
            ev.update(msp_out)
        return ev
