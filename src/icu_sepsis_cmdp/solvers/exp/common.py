"""Shared domain helpers, cone layout, and analytic zero-radius case for EXP."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..._types import ArrayLike, FloatArray
from ...core.evaluation import Evaluation, evaluate
from ...core.kl import FiniteKLSupport, trajectory_kl
from ...core.model import Model
from ..base import SolverResult, budget_vector

REFERENCE_TOL = 1e-8


@dataclass
class ExpResult(SolverResult):
    """SolverResult extended with compact conic certificate arrays."""

    certificate_arrays: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class ConeLayout:
    """Primal and dual block boundaries on the reduced finite-KL support."""

    n_states: int
    n_edges: int

    @classmethod
    def from_support(cls, support: FiniteKLSupport) -> "ConeLayout":
        return cls(n_states=support.n_states, n_edges=support.n_edges)

    @property
    def n_primal(self) -> int:
        return 2 * self.n_edges + self.n_states

    @property
    def n_eq(self) -> int:
        return 2 * self.n_states

    def split_primal(self, x: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Split Clarabel primal vector into (mu, t, nu)."""
        arr = np.asarray(x, dtype=float)
        m = self.n_edges
        mu, t, nu = np.split(arr, [m, 2 * m])
        return mu, t, nu

    def split_dual(
        self, z: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Split Clarabel dual vector into (flow_dual, marginal_dual, prices, cone)."""
        arr = np.asarray(z, dtype=float)
        n = self.n_states
        flow_dual, marginal_dual, prices, cone = np.split(
            arr, [n, 2 * n, 2 * n + 3]
        )
        return flow_dual, marginal_dual, prices, cone

    def prices(self, z: ArrayLike) -> FloatArray:
        """Extract the three budget shadow prices from Clarabel's dual vector."""
        n = self.n_states
        return np.asarray(z[2 * n : 2 * n + 3], dtype=float)


def within_reference_tol(errors: Sequence[float]) -> bool:
    """Return True when all residual errors are finite and within REFERENCE_TOL."""
    arr = np.asarray(errors, dtype=float)
    return bool(np.isfinite(arr).all() and np.max(arr) <= REFERENCE_TOL)


def policy_metrics(
    model: Model, evaluation: Evaluation, budgets: ArrayLike, kl_budget: float
) -> dict[str, Any]:
    """Evaluate all three budgets in their original units for one policy."""
    budget_arr = np.asarray(budgets, dtype=float)
    kl = trajectory_kl(model, evaluation.edge_occupancy)
    deviations = np.r_[evaluation.cost_returns - budget_arr, kl - kl_budget]
    return dict(
        reward=evaluation.reward_return,
        clinical_costs=evaluation.cost_returns,
        trajectory_kl=kl,
        budget_deviations=deviations,
        budget_violation=float(np.maximum(0.0, deviations).max()),
        policy_flow_residual=float(
            np.max(np.abs(model.B @ evaluation.edge_occupancy - model.d0))
        ),
    )


def trajectory_budgets(
    model: Model, budgets: ArrayLike, kl_budget: float
) -> FloatArray:
    """Validate gamma=1, finite clinical budgets, and nonnegative finite kl_budget."""
    if model.gamma != 1:
        raise ValueError("trajectory KL requires gamma=1")
    if not np.isfinite(kl_budget) or kl_budget < 0:
        raise ValueError("kl_budget must be finite and nonnegative")
    return np.r_[budget_vector(budgets), float(kl_budget)]


def zero_radius(model: Model, limits: FloatArray) -> SolverResult:
    """Solve the analytic kl_budget == 0 case using model.expert directly."""
    evaluation = evaluate(model, model.expert)
    metrics = policy_metrics(model, evaluation, limits[:2], float(limits[2]))
    if metrics["budget_violation"] > REFERENCE_TOL:
        return SolverResult(None, None, None, [], "infeasible", metrics)
    return SolverResult(
        model.expert.copy(), evaluation.edge_occupancy, None, [], "optimal", metrics
    )
