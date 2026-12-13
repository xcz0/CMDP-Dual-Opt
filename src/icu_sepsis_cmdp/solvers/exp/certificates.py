"""KKT certification, Bellman dual verification, and price refinement for EXP."""

from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import rel_entr

from ..._types import ArrayLike, FloatArray
from ...core import (
    Evaluation,
    FiniteKLSupport,
    Model,
    evaluate,
    finite_kl_subgraph,
    trajectory_kl_dual,
)
from ..base import SolverResult, PolicySolution
from .common import (
    ConicSolution,
    REFERENCE_TOL,
    policy_metrics,
    trajectory_budgets,
    within_reference_tol,
)


def exp_violation(x: FloatArray, y: FloatArray, z: FloatArray) -> float:
    """Maximum violation of the closed exponential cone, avoiding exp overflow."""
    violation = np.maximum.reduce((np.zeros_like(x), -y, -z))
    # For x <= 0 the exponential is bounded; y = 0 uses the closure x <= 0.
    neg_x = (y > 0) & (x <= 0)
    with np.errstate(over="ignore", under="ignore"):
        violation[neg_x] = np.maximum(
            violation[neg_x], y[neg_x] * np.exp(x[neg_x] / y[neg_x]) - z[neg_x]
        )
    pos_x = (y > 0) & (x > 0)
    # A positive x requires z >= y and x <= y log(z/y).
    violation[pos_x] = np.maximum.reduce(
        (
            violation[pos_x],
            y[pos_x] - z[pos_x],
            x[pos_x] + rel_entr(y[pos_x], np.maximum(y[pos_x], z[pos_x])),
        )
    )
    return float(np.maximum(violation, np.where(y <= 0, x, 0.0)).max())


def kkt_certificate(
    model: Model,
    support: FiniteKLSupport,
    limits: FloatArray,
    conic: ConicSolution,
    evaluation: Evaluation,
    policy_slack: FloatArray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute full conic primal/dual KKT residuals and export certificate arrays."""
    mu, t, nu = conic.mu, conic.t, conic.nu
    flow_dual = conic.flow_dual
    marginal_dual = conic.marginal_dual
    prices = conic.prices
    cone_dual = conic.cone_dual.reshape(support.n_edges, 3)
    u, v, w = cone_dual.T

    states = support.state_indices
    prior = support.prior
    flow = support.flow
    clinical = model.C[:, support.edges]
    reference = nu[states] * prior
    cone_slack = limits - np.r_[clinical @ mu, t.sum()]
    stationarity = np.r_[
        flow.T @ flow_dual
        + marginal_dual[states]
        + clinical.T @ prices[:2]
        - model.r[support.edges]
        - v,
        prices[2] + u,
        -marginal_dual - np.bincount(states, prior * w),
    ]
    objective = float(support.d0 @ flow_dual + limits @ prices)

    report: dict[str, Any] = dict(
        flow_residual=float(np.max(abs(flow @ mu - support.d0))),
        marginal_residual=float(np.max(abs(np.bincount(states, mu) - nu))),
        cone_budget_slack=cone_slack,
        cone_budget_complementarity=prices * cone_slack,
        primal_cone_violation=exp_violation(-t, mu, reference),
        price_violation=float(max(0.0, -prices.min())),
        dual_cone_violation=exp_violation(-v, -u, np.e * w),
        stationarity_residual=float(np.max(abs(stationarity))),
        max_edge_complementarity=float(np.max(abs(-t * u + mu * v + reference * w))),
        policy_budget_slack=policy_slack,
        policy_budget_complementarity=prices * policy_slack,
        dual_objective=objective,
        duality_gap=objective - evaluation.reward_return,
    )
    arrays: dict[str, np.ndarray] = dict(
        reachable_states=np.flatnonzero(support.reachable),
        support_edges=np.flatnonzero(support.edges),
        cone_mu=mu,
        cone_t=t,
        cone_nu=nu,
        cone_dual=cone_dual,
        cone_flow_dual=flow_dual,
        cone_marginal_dual=marginal_dual,
        budget_multipliers=prices,
    )
    return report, arrays


def verify_bellman_dual(
    model: Model,
    limits: FloatArray,
    policy: FloatArray,
    evaluation: Evaluation,
    prices: FloatArray,
    *,
    support: FiniteKLSupport | None = None,
) -> tuple[dict[str, Any], FloatArray | None, FloatArray | None]:
    """Run independent Soft-Bellman policy iteration at nonnegative cone prices."""
    # Keep the raw prices in the cone certificate; Bellman requires nonnegative prices.
    bellman_prices = np.maximum(prices, 0.0)
    try:
        dual = trajectory_kl_dual(model, limits, bellman_prices, support=support)
    except RuntimeError as error:
        return {"error": str(error)}, None, None

    visits = evaluation.state_occupancy
    tv = 0.5 * (visits[model.states] @ np.abs(policy - dual.policy)) / visits.sum()
    report = dict(
        objective=dual.objective,
        duality_gap=dual.objective - evaluation.reward_return,
        residual=dual.bellman_residual,
        prices=bellman_prices,
        kl_price_above_tolerance=bool(prices[2] > REFERENCE_TOL),
        budget_slack=dual.budget_slack,
        visit_weighted_policy_tv=float(tv),
    )
    return report, dual.value, dual.policy


def certificates_within_tolerance(kkt: dict[str, Any], bellman_gap: float) -> bool:
    """Check conic feasibility, stationarity, complementarity and both objective gaps."""
    errors = [
        kkt["flow_residual"],
        kkt["marginal_residual"],
        max(0.0, -float(kkt["cone_budget_slack"].min())),
        kkt["primal_cone_violation"],
        kkt["price_violation"],
        kkt["dual_cone_violation"],
        kkt["stationarity_residual"],
        kkt["max_edge_complementarity"],
        float(np.max(np.abs(kkt["cone_budget_complementarity"]))),
        float(np.max(np.abs(kkt["policy_budget_complementarity"]))),
        abs(kkt["duality_gap"]),
        abs(bellman_gap),
    ]
    return within_reference_tol(errors)


def refine_prices(
    model: Model,
    budgets: ArrayLike,
    *,
    kl_budget: float,
    initial_prices: ArrayLike,
) -> SolverResult:
    """Recover a policy via Bellman dual complementarity and check its objective gap."""
    limits = trajectory_budgets(model, budgets, kl_budget)
    support = finite_kl_subgraph(model)
    warm_value: FloatArray | None = None

    def complementarity(prices: FloatArray) -> FloatArray:
        nonlocal warm_value
        dual = trajectory_kl_dual(
            model, limits, prices, support=support, value=warm_value
        )
        warm_value = dual.value
        return np.minimum(prices, dual.budget_slack)

    fit = least_squares(
        complementarity,
        np.maximum(np.asarray(initial_prices, dtype=float), 0.0),
        bounds=(0.0, np.inf),
        xtol=1e-13,
        ftol=1e-13,
        gtol=1e-13,
        max_nfev=100,
    )
    dual = trajectory_kl_dual(model, limits, fit.x, support=support, value=warm_value)
    evaluation = evaluate(model, dual.policy)
    diagnostics = policy_metrics(model, evaluation, budgets, kl_budget)
    gap = dual.objective - evaluation.reward_return
    diagnostics.update(
        dual_objective=dual.objective,
        duality_gap=gap,
        bellman_residual=dual.bellman_residual,
    )
    errors = [
        abs(gap),
        dual.bellman_residual,
        diagnostics["budget_violation"],
        diagnostics["policy_flow_residual"],
    ]
    if not within_reference_tol(errors):
        return SolverResult(status="inaccurate", diagnostics=diagnostics)
    return SolverResult(
        status="optimal",
        solutions={"last": PolicySolution(dual.policy, evaluation.edge_occupancy)},
        budget_multipliers=fit.x,
        diagnostics=diagnostics,
    )
