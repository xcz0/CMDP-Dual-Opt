"""Shared solver outputs, validation and trace metrics."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np


@dataclass
class SolverResult:
    policy: np.ndarray | None
    edge_occupancy: np.ndarray | None
    budget_multipliers: np.ndarray | None
    trace: list[dict]
    status: str
    diagnostics: dict = field(default_factory=dict)
    average_policy: np.ndarray | None = None
    average_edge_occupancy: np.ndarray | None = None
    flow_dual: np.ndarray | None = None
    tail_edge_occupancy: np.ndarray | None = None
    tail_policy: np.ndarray | None = None
    checkpoints: dict = field(default_factory=dict)


def budget_vector(budgets):
    budgets = np.asarray(budgets, dtype=float)
    if budgets.shape != (2,) or not np.all(np.isfinite(budgets)):
        raise ValueError("budgets must contain two finite values")
    return budgets


def validate_iterations(max_iter, log_every, **steps):
    for name, value in (("max_iter", max_iter), ("log_every", log_every)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in steps.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def trace_row(iteration, start, J, multipliers, budgets):
    row = dict(
        iteration=iteration,
        elapsed=perf_counter() - start,
        reward=float(J[0]),
        cost1=float(J[1]),
        cost2=float(J[2]),
        violation1=float(J[1] - budgets[0]) if budgets is not None else None,
        violation2=float(J[2] - budgets[1]) if budgets is not None else None,
        lambda1=float(multipliers[0]),
        lambda2=float(multipliers[1]),
    )

    if len(multipliers) == 3:
        row["tau"] = float(multipliers[2])
    return row


def project_multipliers(multipliers, step, costs, budgets, scale):
    scaled_violation = (costs - budgets) / scale
    return np.maximum(0, multipliers + step * scaled_violation)


def budget_scale(budgets, normalize):
    if normalize and (budgets <= 0).any():
        raise ValueError("normalization requires positive budgets")
    return budgets if normalize else np.ones(2)
