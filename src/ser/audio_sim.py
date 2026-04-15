"""Wall-clock chunk iterator for simulated real-time streams."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import numpy as np


async def iter_realtime_chunks(
    audio: np.ndarray,
    sample_rate: int,
    chunk_ms: float,
    wall_clock: bool = True,
) -> AsyncIterator[np.ndarray]:
    """Yield successive chunks. If wall_clock, sleep so wall time matches audio duration."""
    chunk_samples = max(1, int(sample_rate * chunk_ms / 1000.0))
    pos = 0
    n = len(audio)
    while pos < n:
        end = min(pos + chunk_samples, n)
        slice_ = audio[pos:end]
        dur_sec = (end - pos) / float(sample_rate)
        if wall_clock and dur_sec > 0:
            await asyncio.sleep(dur_sec)
        yield slice_.astype(np.float32, copy=False)
        pos = end
