"""Sliding window / hop scheduling in sample counts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HopScheduler:
    sample_rate: int
    hop_samples: int
    _since_last_hop: int = 0

    def feed(self, n_samples: int) -> int:
        """Add n_samples; return number of hop boundaries crossed."""
        self._since_last_hop += n_samples
        hops = 0
        while self._since_last_hop >= self.hop_samples:
            self._since_last_hop -= self.hop_samples
            hops += 1
        return hops

    def reset(self) -> None:
        self._since_last_hop = 0
