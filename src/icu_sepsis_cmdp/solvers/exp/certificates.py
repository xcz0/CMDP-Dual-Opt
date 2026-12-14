"""KKT certification, Bellman dual verification, and price refinement for EXP."""

from dataclasses import replace
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import rel_entr

from ..._types import ArrayLike, BoolArray, FloatArray
from ...core import (
    Evaluation,
    FiniteKLSupport,
    Model,
    evaluate,
    finite_kl_subgraph,
    trajectory_kl_dual,
)
from ..base import PolicySolution, SolverResult
from .common import (
    REFERENCE_TOL,
    ConicSolution,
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
    """Certify maximum reward on the finite-KL support."""
    objective = float(
        support.initial_distribution @ conic.flow_dual + limits @ conic.prices
    )
    slack = limits - np.r_[model.costs[:, support.edges] @ conic.mu, conic.t.sum()]
    return cone_kkt(
        model,
        support,
        conic,
        slack,
        policy_slack,
        equality=np.zeros(3, dtype=bool),
        reward=model.reward[support.edges],
        temperature=conic.prices[2],
        dual_objective=objective,
        gap=objective - evaluation.reward_return,
    )


def cone_kkt(
    model: Model,
    support: FiniteKLSupport,
    conic: ConicSolution,
    cone_slack: FloatArray,
    policy_slack: FloatArray,
    *,
    equality: BoolArray,
    reward: FloatArray | float,
    temperature: float,
    dual_objective: float,
    gap: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Check conic KKT in original units, allowing signed equality prices."""
    mu, t, nu = conic.mu, conic.t, conic.nu
    flow_dual = conic.flow_dual
    marginal_dual = conic.marginal_dual
    prices = conic.prices
    cone_dual = conic.cone_dual.reshape(support.n_edges, 3)
    u, v, w = cone_dual.T

    states = support.edge_states
    prior = support.reference_policy
    flow = support.flow
    clinical = model.costs[:, support.edges]
    reference = nu[states] * prior
    inequality = ~equality
    stationarity = np.r_[
        flow.T @ flow_dual
        + marginal_dual[states]
        + clinical.T @ prices[:2]
        - reward
        - v,
        temperature + u,
        -marginal_dual - np.bincount(states, prior * w),
    ]

    report: dict[str, Any] = dict(
        flow_residual=float(np.max(abs(flow @ mu - support.initial_distribution))),
        marginal_residual=float(np.max(abs(np.bincount(states, mu) - nu))),
        cone_budget_slack=cone_slack,
        cone_budget_violation=float(
            np.max(np.where(equality, abs(cone_slack), -cone_slack), initial=0.0)
        ),
        cone_budget_complementarity=np.where(inequality, prices * cone_slack, 0.0),
        primal_cone_violation=exp_violation(-t, mu, reference),
        price_violation=float(-prices[inequality].min(initial=0.0)),
        dual_cone_violation=exp_violation(-v, -u, np.e * w),
        stationarity_residual=float(np.max(abs(stationarity))),
        max_edge_complementarity=float(np.max(abs(-t * u + mu * v + reference * w))),
        policy_budget_slack=policy_slack,
        policy_budget_complementarity=np.where(inequality, prices * policy_slack, 0.0),
        dual_objective=dual_objective,
        duality_gap=gap,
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
    tv = 0.5 * (visits[model.edge_states] @ np.abs(policy - dual.policy)) / visits.sum()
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


def verify_kl_min_bellman_dual(
    model: Model,
    face: FiniteKLSupport,
    budgets: FloatArray,
    tight_mask: BoolArray,
    policy: FloatArray,
    evaluation: Evaluation,
    kl_value: float,
    prices: FloatArray,
) -> tuple[dict[str, Any], FloatArray, FloatArray]:
    """Run independent tau=1 Soft-Bellman dual evaluation on the face subgraph."""
    bellman_prices = np.where(tight_mask, prices, np.maximum(prices, 0.0))
    prior_mass = np.bincount(
        face.edge_states, weights=face.reference_policy, minlength=face.n_states
    )
    prior_tilde = face.reference_policy / prior_mass[face.edge_states]
    r_tilde = np.log(prior_mass[face.edge_states]) - np.asarray(
        model.costs[:, face.edges].T @ bellman_prices, dtype=float
    )
    # Renormalization on a proper face adds log(retained mass) to reward.
    face_model = replace(
        face.restrict_model(model),
        reward=r_tilde,
        costs=np.zeros((2, face.n_edges), dtype=float),
        reference_policy=prior_tilde,
    )
    dual = trajectory_kl_dual(face_model, np.zeros(3), [0.0, 0.0, 1.0])
    lower_bound = -(dual.objective + float(budgets @ bellman_prices))
    full_value = face.expand_value(dual.value)
    full_policy = face.expand_policy(model, dual.policy)

    visits = evaluation.state_occupancy
    tv = 0.5 * (visits[model.edge_states] @ np.abs(policy - full_policy)) / visits.sum()
    bellman_eval = evaluate(model, full_policy)
    report: dict[str, Any] = dict(
        lower_bound=lower_bound,
        duality_gap=kl_value - lower_bound,
        residual=dual.bellman_residual,
        prices=bellman_prices,
        budget_slack=budgets - bellman_eval.cost_returns,
        visit_weighted_policy_tv=float(tv),
    )
    return report, full_value, full_policy


def certificates_within_tolerance(
    kkt: dict[str, Any], bellman_gap: float, bellman_residual: float = 0.0
) -> bool:
    """Check conic feasibility, stationarity, complementarity and both objective gaps."""
    errors = [
        kkt["flow_residual"],
        kkt["marginal_residual"],
        kkt["cone_budget_violation"],
        kkt["primal_cone_violation"],
        kkt["price_violation"],
        kkt["dual_cone_violation"],
        kkt["stationarity_residual"],
        kkt["max_edge_complementarity"],
        float(np.max(np.abs(kkt["cone_budget_complementarity"]))),
        float(np.max(np.abs(kkt["policy_budget_complementarity"]))),
        abs(kkt["duality_gap"]),
        abs(bellman_gap),
        bellman_residual,
    ]
    return within_reference_tol(errors)


def primal_within_tolerance(diagnostics: dict[str, Any], *extra: float) -> bool:
    """Check raw flow, policy recovery and both primal-dual gaps."""
    return within_reference_tol(
        [
            diagnostics["negative_mass"],
            diagnostics["flow_residual"],
            diagnostics["policy_flow_residual"],
            diagnostics["budget_violation"],
            diagnostics["solver_gap"],
            abs(diagnostics["duality_gap"]),
            *extra,
        ]
    )


def certified_cone_result(
    policy: FloatArray,
    evaluation: Evaluation,
    conic: ConicSolution,
    diagnostics: dict[str, Any],
    cone_certificate: tuple[dict[str, Any], dict[str, np.ndarray]],
    bellman: tuple[dict[str, Any], FloatArray | None, FloatArray | None],
    *,
    radius: bool = False,
) -> SolverResult:
    """Expose the policy and certificate arrays only after both checks pass."""
    kkt, arrays = cone_certificate
    bellman_report, bellman_value, bellman_policy = bellman
    diagnostics.update(kkt=kkt, bellman=bellman_report)
    if (
        bellman_value is None
        or bellman_policy is None
        or not certificates_within_tolerance(
            kkt, bellman_report["duality_gap"], bellman_report["residual"]
        )
    ):
        return SolverResult(status="inaccurate", diagnostics=diagnostics)

    arrays.update(bellman_value=bellman_value, bellman_policy=bellman_policy)
    return SolverResult(
        status="optimal",
        solutions={"last": PolicySolution(policy, evaluation.edge_occupancy)},
        budget_multipliers=conic.prices,
        flow_dual=bellman_value if radius else None,
        diagnostics=diagnostics,
        certificate_arrays=arrays,
    )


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
