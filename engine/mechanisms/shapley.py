"""Shapley-value cost or surplus sharing among coalition members."""
from __future__ import annotations

from typing import Callable, FrozenSet, Mapping, Protocol, Sequence, runtime_checkable


@runtime_checkable
class ShapleyAllocation(Protocol):
    def allocate(
        self, players: Sequence[str], value: Callable[[FrozenSet[str]], float]
    ) -> Mapping[str, float]:
        """Each player's Shapley value under characteristic function `value` (exact or sampled)."""
        ...
