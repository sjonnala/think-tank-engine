"""Two-sided matching (e.g. deferred acceptance) between demand and supply agents."""
from __future__ import annotations

from typing import Mapping, Protocol, Sequence, runtime_checkable


@runtime_checkable
class MatchingMechanism(Protocol):
    def match(
        self,
        proposers: Mapping[str, Sequence[str]],
        receivers: Mapping[str, Sequence[str]],
        capacities: Mapping[str, int],
    ) -> Mapping[str, str | None]:
        """Return proposer -> receiver (or None) from ranked preference lists and receiver capacities."""
        ...

    def is_stable(self, assignment: Mapping[str, str | None]) -> bool:
        """True if no proposer-receiver pair would both rather be matched to each other."""
        ...
