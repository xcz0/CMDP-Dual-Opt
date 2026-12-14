"""Declarative CVXPY exponential-cone solver (Clarabel backend) and Slater witness."""

from time import perf_counter
from typing import Any

import cvxpy as cp
import numpy as np
from scipy import sparse
from scipy.special import rel_entr

from ..._types import ArrayLike, FloatArray
from ...core import (
    FiniteKLSupport,
    Model,
    evaluate_normalized,
    finite_kl_subgraph,
    recover_policy,
)
from ..base import SolverResult
from .certificates import (
    certified_cone_result,
    kkt_certificate,
    primal_within_tolerance,
    verify_bellman_dual,
)
from .common import (
    REFERENCE_TOL,
    ConeVariables,
    cone_diagnostics,
    cone_failure_status,
    policy_metrics,
    recover_cone_policy,
    trajectory_budgets,
    zero_radius,
)

CLARABEL_OPTIONS: dict[str, Any] = {
    "direct_solve_method": "qdldl",
    "tol_gap_abs": 1e-9,
    "tol_gap_rel": 1e-9,
    "tol_feas": 1e-9,
}


def _solve_cone(
    model: Model,
    support: FiniteKLSupport,
    limits: FloatArray,
    *,
    margin_scales: FloatArray | None = None,
) -> tuple[cp.Problem, ConeVariables, cp.Constraint]:
    """Solve the reward problem or maximize the common Phase-I margin."""
    cone = ConeVariables(support)
    clinical = sparse.csc_matrix(model.costs[:, support.edges])
    lhs = cp.hstack([cp.matmul(clinical, cone.mu), cp.sum(cone.t)])
    if margin_scales is None:
        budget = lhs <= limits
        objective = cp.Maximize(model.reward[support.edges] @ cone.mu)
    else:
        margin = cp.Variable()
        budget = lhs <= limits - margin * margin_scales
        objective = cp.Maximize(margin)
    problem = cone.solve(objective, [budget], CLARABEL_OPTIONS)
    return problem, cone, budget


def _evaluate_slater_mixture(
    model: Model,
    support: FiniteKLSupport,
    phase_mass: FloatArray,
    budgets: FloatArray,
    kl_budget: float,
    scales: FloatArray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    mu = support.expand_occupancy(np.maximum(phase_mass, 0.0))
    candidate = evaluate_normalized(model, recover_policy(model, mu))
    clinician = evaluate_normalized(model, model.reference_policy)
    clinical_slack = budgets - candidate.cost_returns
    if np.min(clinical_slack / scales[:2]) <= REFERENCE_TOL:
        return {}, {}

    # Preserve at least half of each clinical slack when mixing with the clinician.
    increase = clinician.cost_returns - candidate.cost_returns
    alpha = 0.5 / max(1.0, float(np.max(increase / clinical_slack)))
    mixed = (1.0 - alpha) * candidate.edge_occupancy + alpha * clinician.edge_occupancy
    witness = evaluate_normalized(model, recover_policy(model, mixed))
    metrics = policy_metrics(model, witness, budgets, kl_budget)
    slack = -metrics["budget_deviations"]

    mass = witness.edge_occupancy[support.edges]
    reference = (
        witness.state_occupancy[model.edge_states[support.edges]]
        * support.reference_policy
    )
    entropy = rel_entr(mass, reference)
    t = entropy + slack[2] / (2.0 * len(mass))
    details: dict[str, Any] = dict(
        budget_slack=slack,
        clinician_fraction=alpha,
        flow_residual=metrics["policy_flow_residual"],
        min_edge_mass=float(mass.min()),
        min_epigraph_slack=float(np.min(t - entropy)),
        epigraph_budget_slack=float(kl_budget - t.sum()),
    )
    if (
        np.min(slack / scales) > REFERENCE_TOL
        and details["flow_residual"] <= REFERENCE_TOL
        and mass.min() > 0
        and details["min_epigraph_slack"] > 0
        and details["epigraph_budget_slack"] > 0
    ):
        details["status"] = "verified"
        arrays = {
            "slater_occupancy": witness.edge_occupancy,
            "slater_t": t,
            "support_edges": np.flatnonzero(support.edges),
        }
        return details, arrays
    return details, {}


def slater_witness(
    model: Model, budgets: ArrayLike, *, kl_budget: float
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Verify strict feasibility on the reachable positive-prior face."""
    limits = trajectory_budgets(model, budgets, kl_budget)
    if kl_budget == 0:
        return {"status": "no_strict_witness", "reason": "zero_kl_radius"}, {}

    budget_arr = limits[:2]
    support = finite_kl_subgraph(model)
    scales = np.maximum(1.0, np.abs(limits))
    phase, cone, _ = _solve_cone(model, support, limits, margin_scales=scales)
    report: dict[str, Any] = {"status": "unverified", "solver_status": phase.status}
    if phase.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or cone.mu.value is None:
        return report, {}
    margin = float(np.asarray(phase.value).item())
    report["phase_margin"] = margin
    if margin <= REFERENCE_TOL:
        return report, {}

    details, arrays = _evaluate_slater_mixture(
        model, support, cone.mu.value, budget_arr, kl_budget, scales
    )
    report.update(details)
    return report, arrays


def solve(model: Model, budgets: ArrayLike, *, kl_budget: float) -> SolverResult:
    """Maximize survival under SOFA, dose and path KL budgets (in this order)."""
    limits = trajectory_budgets(model, budgets, kl_budget)
    if kl_budget == 0:
        result = zero_radius(model, limits)
        result.diagnostics.update(method="zero_kl", kkt=None, bellman=None)
        return result

    start = perf_counter()
    support = finite_kl_subgraph(model)
    problem, cone, budget = _solve_cone(model, support, limits)
    conic = None
    if (
        problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
        and budget.dual_value is not None
    ):
        conic = cone.solution(np.asarray(budget.dual_value))
    solve_wall = perf_counter() - start
    diagnostics = cone_diagnostics(problem, conic)
    diagnostics["init_time_s"] = max(
        0.0, solve_wall - (diagnostics["solve_time_s"] or 0.0)
    )
    if conic is None:
        return SolverResult(
            status=cone_failure_status(problem.status), diagnostics=diagnostics
        )

    primal_obj = float(np.asarray(problem.value).item())
    dual_obj = float(
        support.initial_distribution @ conic.flow_dual + limits @ conic.prices
    )
    diagnostics.update(
        primal_objective=primal_obj,
        dual_objective=dual_obj,
        solver_gap=abs(primal_obj - dual_obj),
    )
    policy, evaluation = recover_cone_policy(model, support, conic, limits, diagnostics)
    diagnostics["duality_gap"] = dual_obj - evaluation.reward_return
    if problem.status != cp.OPTIMAL or not primal_within_tolerance(diagnostics):
        return SolverResult(status="inaccurate", diagnostics=diagnostics)

    kkt = kkt_certificate(
        model,
        support,
        limits,
        conic,
        evaluation,
        -diagnostics["budget_deviations"],
    )
    bellman = verify_bellman_dual(
        model, limits, policy, evaluation, conic.prices, support=support
    )
    return certified_cone_result(policy, evaluation, conic, diagnostics, kkt, bellman)
