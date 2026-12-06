"""Reproducible CMDP dual-optimization experiments on tabular ICU-Sepsis."""

from . import audit, clinical, frontier, pareto, reference, sensitivity, trajectory
from .common import CommandSpec

COMMANDS: tuple[CommandSpec, ...] = (
    audit.SPEC,
    clinical.SPEC,
    pareto.SPEC,
    sensitivity.SPEC,
    reference.SPEC,
    trajectory.SPEC,
    frontier.SPEC,
)

__all__ = [
    "COMMANDS",
    "CommandSpec",
    "audit",
    "clinical",
    "frontier",
    "pareto",
    "reference",
    "sensitivity",
    "trajectory",
]
