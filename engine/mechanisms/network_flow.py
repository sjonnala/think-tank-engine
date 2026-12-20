"""Capacity-constrained allocation as a network flow (min-cost or max-flow)."""
from __future__ import annotations

from typing import Mapping, Protocol, runtime_checkable

Edge = tuple[str, str]


@runtime_checkable
class NetworkFlowMechanism(Protocol):
    def solve(
        self,
        capacities: Mapping[Edge, float],
        costs: Mapping[Edge, float],
        supply: Mapping[str, float],
    ) -> Mapping[Edge, float]:
        """Flow on each edge meeting node supply/demand (negative supply = demand) at least cost."""
        ...
