"""Leader-follower (Stackelberg) mechanism over an agent-based follower model."""
from __future__ import annotations

from typing import Mapping, Protocol, runtime_checkable


@runtime_checkable
class StackelbergMechanism(Protocol):
    """The leader picks levers; bounded-rational followers respond; the planner scores the outcome."""

    def lever_names(self) -> list[str]:
        """Keys of world_state.tunable_levers this mechanism exposes to the leader."""
        ...

    def follower_response(self, levers: Mapping[str, float], seed: int) -> Mapping[str, float]:
        """Run the follower model for one lever setting and seed; return aggregate metrics."""
        ...

    def planner_objective(self, metrics: Mapping[str, float]) -> float:
        """Scalar objective J (lower or higher is better as the spec's planner_objectives say)."""
        ...
