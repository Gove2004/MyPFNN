"""Small metric containers used by the training loop and its log output."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass(frozen=True)
class BatchMetrics:
    loss: float
    mse: float
    reg: float


@dataclass
class ChunkMetrics:
    batches: List[BatchMetrics] = field(default_factory=list)

    def add(self, metrics: BatchMetrics) -> None:
        self.batches.append(metrics)

    @property
    def count(self) -> int:
        return len(self.batches)

    @property
    def loss(self) -> float:
        return float(np.mean([m.loss for m in self.batches]))

    @property
    def mse(self) -> float:
        return float(np.mean([m.mse for m in self.batches]))

    @property
    def reg(self) -> float:
        return float(np.mean([m.reg for m in self.batches]))


class LossTrend:
    """Keeps macro means for the final first/last report."""

    def __init__(self) -> None:
        self._means: List[float] = []

    def add(self, mean: float) -> None:
        self._means.append(mean)

    @property
    def means(self) -> List[float]:
        return list(self._means)

    def summary(self) -> str | None:
        if len(self._means) < 2:
            return None
        delta = self._means[-1] - self._means[0]
        return (f"first {self._means[0]:.6f} -> last {self._means[-1]:.6f} "
                f"(delta {delta:+.6f})")
