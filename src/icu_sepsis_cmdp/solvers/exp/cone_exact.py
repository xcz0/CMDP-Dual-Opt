"""Declarative CVXPY exponential-cone solver (Clarabel backend) and Slater witness."""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import cvxpy as cp
import numpy as np
from scipy import sparse
from scipy.special import rel_entr

from ..._types import ArrayLike, FloatArray
from ...core import (
    Evaluation,
    FiniteKLSupport,
    Model,
    evaluate,
    finite_kl_subgraph,
    recover_policy,
)
from ..base import PolicySolution
from .certificates import (
    certificates_within_tolerance,
    kkt_certificate,
    verify_bellman_dual,
)
from .common import (
    ConicSolution,
    ExpResult,
    REFERENCE_TOL,
    policy_metrics,
    trajectory_budgets,
    within_reference_tol,
    zero_radius,
)

CLARABEL_OPTIONS: dict[str, Any] = {
    "direct_solve_method": "qdldl",
    "tol_gap_abs": 1e-9,
    "tol_gap_rel": 1e-9,
    "tol_feas": 1e-9,
}

_CVXPY_STATUS_MAP: dict[str, str] = {
    cp.INFEASIBLE: "infeasible",
    cp.UNBOUNDED: "unbounded",
    cp.OPTIMAL_INACCURATE: "inaccurate",
    cp.INFEASIBLE_INACCURATE: "inaccurate",
    cp.UNBOUNDED_INACCURATE: "inaccurate",
    cp.USER_LIMIT: "iteration_limit",
}


@dataclass(kw_only=True)
class _ConeSolveResult:
    """Phase I needs occupancy and margin. Certification needs all conic variables."""

    raw_status: str
    problem: cp.Problem
    occupancy: FloatArray | None = None
    margin: float | None = None
    conic: ConicSolution | None = None


def _solve_cone(
    model: Model,
    support: FiniteKLSupport,
    limits: FloatArray,
    *,
    margin_scales: FloatArray | None = None,
) -> _ConeSolveResult:
    """Formulate and solve the trajectory-KL exponential-cone program via CVXPY."""
    n, m = support.n_states, support.n_edges
    states, edge_ids = support.state_indices, np.arange(m)
    incidence = sparse.csc_matrix((np.ones(m), (states, edge_ids)), shape=(n, m))
    ref_matrix = sparse.csc_matrix((support.prior, (edge_ids, states)), shape=(m, n))
    clinical = sparse.csc_matrix(model.C[:, support.edges])

    mu, t, nu = cp.Variable(m), cp.Variable(m), cp.Variable(n)
    flow_eq = cp.matmul(support.flow, mu) == support.d0
    marginal_eq = cp.matmul(incidence, mu) - nu == 0
    budget_lhs = cp.hstack([cp.matmul(clinical, mu), cp.sum(t)])
    margin = None if margin_scales is None else cp.Variable()
    budget_ub = (
        budget_lhs <= limits
        if margin is None
        else budget_lhs <= limits - margin * margin_scales
    )
    objective = cp.Maximize(model.r[support.edges] @ mu if margin is None else margin)
    exp_cone = cp.ExpCone(-t, mu, cp.matmul(ref_matrix, nu))
    problem = cp.Problem(objective, [flow_eq, marginal_eq, budget_ub, exp_cone])
    try:
        problem.solve(solver=cp.CLARABEL, verbose=False, **CLARABEL_OPTIONS)
    except cp.SolverError:
        return _ConeSolveResult(raw_status=cp.SOLVER_ERROR, problem=problem)

    result = _ConeSolveResult(
        raw_status=str(problem.status),
        problem=problem,
        occupancy=None if mu.value is None else np.asarray(mu.value, dtype=float),
    )
    if margin is not None:
        if margin.value is not None:
            result.margin = float(np.asarray(margin.value, dtype=float).item())
        return result

    cone_duals = exp_cone.dual_value
    if (
        result.occupancy is None
        or t.value is None
        or nu.value is None
        or flow_eq.dual_value is None
        or marginal_eq.dual_value is None
        or budget_ub.dual_value is None
        or cone_duals is None
        or any(component is None for component in cone_duals)
    ):
        return result

    result.conic = ConicSolution(
        mu=result.occupancy,
        t=np.asarray(t.value, dtype=float),
        nu=np.asarray(nu.value, dtype=float),
        flow_dual=np.asarray(flow_eq.dual_value, dtype=float),
        marginal_dual=np.asarray(marginal_eq.dual_value, dtype=float),
        prices=np.asarray(budget_ub.dual_value, dtype=float).copy(),
        cone_dual=np.column_stack(
            [np.asarray(component, dtype=float) for component in cone_duals]
        ),
    )
    return result


def _evaluate_slater_mixture(
    model: Model,
    support: FiniteKLSupport,
    phase_mass: ArrayLike,
    budgets: FloatArray,
    kl_budget: float,
    scales: FloatArray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    mu = support.expand_occupancy(np.maximum(np.asarray(phase_mass, dtype=float), 0.0))
    candidate = evaluate(model, recover_policy(model, mu))
    clinician = evaluate(model, model.expert)
    clinical_slack = budgets - candidate.cost_returns
    if np.min(clinical_slack / scales[:2]) <= REFERENCE_TOL:
        return {}, {}

    # Preserve at least half of each clinical slack when mixing with the clinician.
    increase = clinician.cost_returns - candidate.cost_returns
    alpha = 0.5 / max(1.0, float(np.max(increase / clinical_slack)))
    mixed = (1.0 - alpha) * candidate.edge_occupancy + alpha * clinician.edge_occupancy
    witness = evaluate(model, recover_policy(model, mixed))
    metrics = policy_metrics(model, witness, budgets, kl_budget)
    slack = -metrics["budget_deviations"]

    mass = witness.edge_occupancy[support.edges]
    reference = witness.state_occupancy[model.states[support.edges]] * support.prior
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
    try:
        limits = trajectory_budgets(model, budgets, kl_budget)
    except ValueError as error:
        raise ValueError(
            "Slater verification requires gamma=1 and a finite nonnegative KL budget"
        ) from error
    if kl_budget == 0:
        return {"status": "no_strict_witness", "reason": "zero_kl_radius"}, {}

    budget_arr = limits[:2]
    support = finite_kl_subgraph(model)
    scales = np.maximum(1.0, np.abs(limits))
    phase = _solve_cone(model, support, limits, margin_scales=scales)
    report: dict[str, Any] = {"status": "unverified", "solver_status": phase.raw_status}
    if (
        phase.raw_status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
        or phase.occupancy is None
        or phase.margin is None
    ):
        return report, {}
    report["phase_margin"] = phase.margin
    if phase.margin <= REFERENCE_TOL:
        return report, {}

    details, arrays = _evaluate_slater_mixture(
        model, support, phase.occupancy, budget_arr, kl_budget, scales
    )
    report.update(details)
    return report, arrays


def _zero_radius_exp_result(model: Model, limits: FloatArray) -> ExpResult:
    analytic = zero_radius(model, limits)
    return ExpResult(
        status=analytic.status,
        solutions=analytic.solutions,
        diagnostics=dict(
            analytic.diagnostics, method="zero_kl", kkt=None, bellman=None
        ),
    )


def _exp_diagnostics(
    result: _ConeSolveResult,
    support: FiniteKLSupport,
    limits: FloatArray,
) -> dict[str, Any]:
    problem, conic = result.problem, result.conic
    stats = problem.solver_stats
    diagnostics: dict[str, Any] = dict(
        solver_status=result.raw_status,
        iterations=None if stats is None else stats.num_iters,
        setup_time_s=problem.compilation_time,
        solve_time_s=None if stats is None else stats.solve_time,
    )
    if conic is not None and np.isfinite(conic.prices).all():
        diagnostics["cone_prices"] = conic.prices.copy()
    if (
        result.raw_status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
        and problem.value is not None
        and conic is not None
    ):
        primal_obj = float(np.asarray(problem.value, dtype=float).item())
        dual_obj = float(support.d0 @ conic.flow_dual + limits @ conic.prices)
        diagnostics.update(
            primal_objective=primal_obj,
            dual_objective=dual_obj,
            solver_gap=abs(primal_obj - dual_obj),
        )
    return diagnostics


def _recover_and_check_primal(
    model: Model,
    support: FiniteKLSupport,
    budgets: FloatArray,
    kl_budget: float,
    compact_mu: FloatArray,
    diagnostics: dict[str, Any],
) -> tuple[FloatArray, Evaluation, bool]:
    mu = support.expand_occupancy(compact_mu)
    negative_mass = max(0.0, -float(mu.min()))
    flow_residual = float(np.max(np.abs(model.B @ mu - model.d0)))
    policy = recover_policy(model, np.maximum(mu, 0.0))
    evaluation = evaluate(model, policy)
    diagnostics.update(policy_metrics(model, evaluation, budgets, kl_budget))
    diagnostics.update(
        flow_residual=flow_residual,
        negative_mass=negative_mass,
        duality_gap=diagnostics["dual_objective"] - evaluation.reward_return,
    )
    ok = within_reference_tol(
        [
            negative_mass,
            flow_residual,
            diagnostics["policy_flow_residual"],
            diagnostics["budget_violation"],
            diagnostics["solver_gap"],
            abs(diagnostics["duality_gap"]),
        ]
    )
    return policy, evaluation, ok


def solve(model: Model, budgets: ArrayLike, *, kl_budget: float) -> ExpResult:
    """Maximize survival under SOFA, dose and path KL budgets (in this order)."""
    limits = trajectory_budgets(model, budgets, kl_budget)
    budget_arr = limits[:2]
    if kl_budget == 0:
        return _zero_radius_exp_result(model, limits)

    start = perf_counter()
    support = finite_kl_subgraph(model)
    result = _solve_cone(model, support, limits)
    solve_wall = perf_counter() - start
    diagnostics = _exp_diagnostics(result, support, limits)
    diagnostics["init_time_s"] = max(
        0.0, solve_wall - (diagnostics["solve_time_s"] or 0.0)
    )
    conic = result.conic
    if result.raw_status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or conic is None:
        status = _CVXPY_STATUS_MAP.get(result.raw_status, "failed")
        return ExpResult(status=status, diagnostics=diagnostics)

    policy, evaluation, primal_ok = _recover_and_check_primal(
        model, support, budget_arr, kl_budget, conic.mu, diagnostics
    )
    if not primal_ok or result.raw_status != cp.OPTIMAL:
        return ExpResult(status="inaccurate", diagnostics=diagnostics)

    kkt, arrays = kkt_certificate(
        model,
        support,
        limits,
        conic,
        evaluation,
        -diagnostics["budget_deviations"],
    )
    bellman_report, bellman_value, bellman_policy = verify_bellman_dual(
        model, limits, policy, evaluation, conic.prices, support=support
    )
    diagnostics.update(kkt=kkt, bellman=bellman_report)
    if (
        bellman_value is None
        or bellman_policy is None
        or not certificates_within_tolerance(kkt, bellman_report["duality_gap"])
    ):
        return ExpResult(status="inaccurate", diagnostics=diagnostics)

    arrays.update(bellman_value=bellman_value, bellman_policy=bellman_policy)
    return ExpResult(
        status="optimal",
        solutions={"last": PolicySolution(policy, evaluation.edge_occupancy)},
        budget_multipliers=conic.prices,
        diagnostics=diagnostics,
        certificate_arrays=arrays,
    )
