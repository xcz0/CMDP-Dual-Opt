"""Shared solver outputs, timing, parameter validation, and trace helpers."""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from .._types import ArrayLike, FloatArray
from ..core import FiniteKLSupport, Model, recover_policy, trajectory_kl
from ..core.evaluation import _evaluate_normalized


REFERENCE_TOL = 1e-8


@dataclass(frozen=True)
class PolicySolution:
    policy: FloatArray
    edge_occupancy: FloatArray


def iterate_metrics(returns: FloatArray, kl: float | None = None) -> dict[str, float]:
    """Record one iterate in the same units and columns used by the trace table."""
    reward, cost1, cost2 = returns
    metrics = dict(reward=float(reward), cost1=float(cost1), cost2=float(cost2))
    if kl is not None:
        metrics["trajectory_kl"] = kl
    return metrics


@dataclass(kw_only=True)
class Checkpoint:
    """Metrics for all logged iterates, with solutions saved at requested milestones."""

    iteration: int
    updates: int
    evaluations: int
    prices: FloatArray
    timing: dict[str, float]
    variants: dict[str, dict[str, float]]
    solutions: dict[str, PolicySolution] = field(default_factory=dict)
    input_prices: FloatArray | None = None


@dataclass(kw_only=True)
class SolverResult:
    status: str
    solutions: dict[str, PolicySolution] = field(default_factory=dict)
    budget_multipliers: FloatArray | None = None
    flow_dual: FloatArray | None = None
    trace: list[Checkpoint] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    certificate_arrays: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_trace(
        cls,
        status: str,
        trace: list[Checkpoint],
        diagnostics: dict[str, Any],
        *,
        flow_dual: FloatArray | None = None,
    ) -> "SolverResult":
        """Use the final recorded solutions and prices for an iterative run."""
        final = trace[-1]
        return cls(
            status=status,
            solutions=final.solutions,
            budget_multipliers=final.prices,
            trace=trace,
            diagnostics=diagnostics,
            flow_dual=flow_dual,
        )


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
        """Accumulate diagnostic time and snapshot the three phases."""
        now = perf_counter()
        self.diagnostic_s += now - tick
        return dict(
            init_s=self.init_s,
            core_s=core_s,
            diagnostic_s=self.diagnostic_s,
            elapsed_s=now - self.start,
        )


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


def _admm_checkpoint_status(
    iteration: int,
    max_iter: int,
    log_every: int,
    converged: bool,
) -> tuple[str | None, bool]:
    """Return the terminal status, if any, and whether to record this iterate."""
    if converged:
        return "converged", True
    if iteration == max_iter:
        return "iteration_limit", True
    return None, iteration == 1 or iteration % log_every == 0


def record_admm_checkpoint(
    model: Model,
    timer: RunTimer,
    trace: list[Checkpoint],
    edge_mass: FloatArray,
    prices: FloatArray,
    *,
    iteration: int,
    residuals: dict[str, float],
    save_solution: bool,
    support: FiniteKLSupport | None = None,
) -> None:
    """Evaluate the recovered full-model policy at a logged ADMM iterate."""
    tick, core_s = timer.begin_diagnostic()
    if support is not None:
        edge_mass = support.expand_occupancy(edge_mass)
    policy = recover_policy(model, edge_mass)
    evaluation = _evaluate_normalized(model, policy)
    occupancy = evaluation.edge_occupancy
    kl = trajectory_kl(model, occupancy) if support is not None else None
    trace.append(
        Checkpoint(
            iteration=iteration,
            updates=iteration,
            evaluations=len(trace) + 1,
            prices=prices,
            variants={"last": iterate_metrics(evaluation.returns, kl) | residuals},
            solutions={"last": PolicySolution(policy, occupancy)}
            if save_solution
            else {},
            timing=timer.end_diagnostic(tick, core_s),
        )
    )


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
