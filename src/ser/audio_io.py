"""Ring buffer for streaming audio samples."""

from __future__ import annotations

import numpy as np


class RingBuffer:
    def __init__(self, max_samples: int) -> None:
        self.max_samples = int(max_samples)
        self._buf = np.zeros(self.max_samples, dtype=np.float32)
        self._total_written = 0

    @property
    def total_written(self) -> int:
        return self._total_written

    def append(self, chunk: np.ndarray) -> None:
        c = np.asarray(chunk, dtype=np.float32).ravel()
        if c.size == 0:
            return
        n = c.size
        if n >= self.max_samples:
            c = c[-self.max_samples :]
            n = c.size
        end = self._total_written % self.max_samples
        first = min(n, self.max_samples - end)
        self._buf[end : end + first] = c[:first]
        remain = n - first
        if remain > 0:
            self._buf[:remain] = c[first:]
        self._total_written += n

    def last_window(self, window_samples: int) -> tuple[np.ndarray, int]:
        """Return copy of last `window_samples` (zero-padded at start if not enough yet)."""
        out = np.zeros(window_samples, dtype=np.float32)
        if self._total_written == 0:
            return out, 0
        have = min(window_samples, self._total_written)
        if self._total_written < self.max_samples:
            out[-have:] = self._buf[self._total_written - have : self._total_written]
            return out, have
        start = self._total_written - have
        idx = start % self.max_samples
        if idx + have <= self.max_samples:
            out[-have:] = self._buf[idx : idx + have]
        else:
            first = self.max_samples - idx
            out[-have:-have + first] = self._buf[idx:]
            out[-have + first :] = self._buf[: have - first]
        return out, have
