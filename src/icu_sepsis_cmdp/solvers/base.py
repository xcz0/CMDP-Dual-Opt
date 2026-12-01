"""Shared solver outputs, timing, parameter validation, and trace helpers."""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from .._types import ArrayLike, FloatArray


@dataclass
class SolverResult:
    """Unified output container for reference and iterative CMDP solvers."""

    policy: FloatArray | None
    edge_occupancy: FloatArray | None
    budget_multipliers: FloatArray | None
    trace: list[dict[str, Any]]
    status: str
    diagnostics: dict[str, Any] = field(default_factory=dict)
    average_policy: FloatArray | None = None
    average_edge_occupancy: FloatArray | None = None
    flow_dual: FloatArray | None = None
    tail_edge_occupancy: FloatArray | None = None
    tail_policy: FloatArray | None = None
    checkpoints: dict[int, dict[str, FloatArray]] = field(default_factory=dict)


class RunTimer:
    """Track initialization, core-update, and diagnostic wall-clock durations."""

    def __init__(self) -> None:
        self.start = perf_counter()
        self.init_s = 0.0
        self.diagnostic_s = 0.0

    def finish_init(self) -> float:
        """Record elapsed time since construction as initialization time."""
        self.init_s = perf_counter() - self.start
        return self.init_s

    def begin_diagnostic(self) -> tuple[float, float]:
        """Mark the start of a diagnostic block and return (tick, core_s)."""
        tick = perf_counter()
        core_s = tick - self.start - self.diagnostic_s - self.init_s
        return tick, core_s

    def end_diagnostic(self, tick: float, core_s: float) -> dict[str, float]:
        """Accumulate diagnostic duration and return the four-field timing dict."""
        now = perf_counter()
        self.diagnostic_s += now - tick
        return {
            "core_s": core_s,
            "init_s": self.init_s,
            "diagnostic_s": self.diagnostic_s,
            "elapsed": now - self.start,
        }


def budget_vector(budgets: ArrayLike) -> FloatArray:
    """Validate and convert the two clinical budget limits into a float array."""
    budget_arr = np.asarray(budgets, dtype=float)
    if budget_arr.shape != (2,) or not np.all(np.isfinite(budget_arr)):
        raise ValueError("budgets must contain two finite values")
    return budget_arr


def validate_positive_int(name: str, value: int) -> None:
    """Require a strictly positive integer argument."""
    if not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_iterations(max_iter: int, log_every: int, **steps: float) -> None:
    """Validate iteration counts and positive finite step/tolerance parameters."""
    validate_positive_int("max_iter", max_iter)
    validate_positive_int("log_every", log_every)
    for name, value in steps.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def validate_relaxation(alpha: float) -> None:
    """Validate the ADMM over-relaxation parameter alpha in (0, 2)."""
    if not np.isfinite(alpha) or not 0 < alpha < 2:
        raise ValueError("alpha must lie in (0, 2)")


def trace_row(
    iteration: int,
    start: float,
    returns: ArrayLike,
    multipliers: ArrayLike,
    budgets: FloatArray | None,
) -> dict[str, Any]:
    """Build one trace record with primal returns, violations, and dual multipliers."""
    return_arr = np.asarray(returns, dtype=float)
    mult_arr = np.asarray(multipliers, dtype=float)
    row: dict[str, Any] = dict(
        iteration=iteration,
        elapsed=perf_counter() - start,
        reward=float(return_arr[0]),
        cost1=float(return_arr[1]),
        cost2=float(return_arr[2]),
        violation1=float(return_arr[1] - budgets[0]) if budgets is not None else None,
        violation2=float(return_arr[2] - budgets[1]) if budgets is not None else None,
        lambda1=float(mult_arr[0]),
        lambda2=float(mult_arr[1]),
    )
    if len(mult_arr) == 3:
        row["tau"] = float(mult_arr[2])
    return row


def project_multipliers(
    multipliers: FloatArray,
    step: float | FloatArray,
    costs: FloatArray,
    budgets: FloatArray,
    scale: float | FloatArray,
) -> FloatArray:
    """Perform one projected dual ascent step on nonnegative budget multipliers."""
    scaled_violation = (costs - budgets) / scale
    return np.maximum(0.0, multipliers + step * scaled_violation)


def budget_scale(budgets: FloatArray, normalize: bool) -> FloatArray:
    """Return budget scaling factors or ones when normalization is disabled."""
    if normalize and (budgets <= 0).any():
        raise ValueError("normalization requires positive budgets")
    return budgets if normalize else np.ones(2)
