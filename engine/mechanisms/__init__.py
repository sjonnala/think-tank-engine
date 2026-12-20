"""Typed interfaces for mechanism archetypes named in domain.yaml (`archetype:`).

These are deliberately thin Protocols: they fix the vocabulary a cartridge's simulation code should
expose so gates, reports and future shared tooling can rely on it, without committing to an
implementation. The elder_care_raas sims predate them and are not required to implement them.
"""
from engine.mechanisms.matching import MatchingMechanism
from engine.mechanisms.network_flow import NetworkFlowMechanism
from engine.mechanisms.shapley import ShapleyAllocation
from engine.mechanisms.stackelberg import StackelbergMechanism

ARCHETYPES = {
    "stackelberg_abm": StackelbergMechanism,
    "matching": MatchingMechanism,
    "shapley": ShapleyAllocation,
    "network_flow": NetworkFlowMechanism,
}

__all__ = ["ARCHETYPES", "MatchingMechanism", "NetworkFlowMechanism", "ShapleyAllocation", "StackelbergMechanism"]
