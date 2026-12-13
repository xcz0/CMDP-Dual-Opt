"""Exact minimum feasible KL radius and LP optimal-face saturation radius solvers."""

from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ..._types import ArrayLike, BoolArray, FloatArray
from ...core import (
    Evaluation,
    FiniteKLSupport,
    Model,
    evaluate,
    finite_kl_subgraph,
    recover_policy,
    trajectory_kl,
    trajectory_kl_dual,
)
from ..base import SolverResult, PolicySolution, budget_vector
from ..lp import exact as lp_exact
from .certificates import certificates_within_tolerance, cone_kkt
from .common import (
    ConicSolution,
    ConeVariables,
    REFERENCE_TOL,
    cone_diagnostics,
    cone_failure_status,
    within_reference_tol,
)

CLARABEL_RADIUS_OPTIONS: dict[str, Any] = {
    "direct_solve_method": "qdldl",
    "tol_gap_abs": 1e-10,
    "tol_gap_rel": 1e-10,
    "tol_feas": 1e-10,
}

# Numerical tolerance for the dimensionless 0/1 relative-interior LP certificate.
FACE_INDICATOR_TOL = 1e-8


@dataclass(kw_only=True)
class _SupportLpResult:
    raw_status: str
    primal_objective: float | None = None
    dual_objective: float | None = None
    primal_ok: bool = False
    dual_ok: bool = False


def _validate_radius_inputs(model: Model, budgets: ArrayLike) -> FloatArray:
    if model.gamma != 1:
        raise ValueError("trajectory KL requires gamma=1")
    return budget_vector(budgets)


def _reduce_face(
    model: Model, support: FiniteKLSupport, active_edges: BoolArray
) -> FiniteKLSupport | None:
    """Keep reachable edges that stay inside the allowed subgraph."""
    if not active_edges.any():
        return None

    transition_t = support.transition.astype(bool).T
    reachable = support.d0 > 0
    while True:
        reach_edges = active_edges & reachable[support.state_indices]
        expanded = reachable | (transition_t @ reach_edges)
        if np.array_equal(reachable, expanded):
            break
        reachable = expanded
    if not np.array_equal(reach_edges, active_edges):
        return None

    states = np.zeros(model.n, dtype=bool)
    states[support.reachable] = reachable
    edges = np.zeros(model.r.size, dtype=bool)
    edges[support.edges] = reach_edges
    if not np.array_equal(
        np.bincount(model.states[edges], minlength=model.n) > 0, states
    ):
        return None
    return FiniteKLSupport.from_masks(model, states, edges)


def _budget_scales(costs: FloatArray, budgets: FloatArray) -> FloatArray:
    scales = np.maximum(np.max(np.abs(costs), axis=1), np.abs(budgets))
    # A power of two rescales the binary input without rounding coefficients.
    _, exponent = np.frexp(np.where(scales > 0, scales, 1.0))
    return np.ldexp(np.ones_like(scales), exponent - 1)


@dataclass
class _FeasibleFace:
    status: str
    graph: FiniteKLSupport | None = None
    tight: BoolArray | None = None
    arrays: dict[str, np.ndarray] = field(default_factory=dict)


def _feasible_face(
    model: Model,
    support: FiniteKLSupport,
    budgets: FloatArray,
    allowed_edges: BoolArray,
    required_tight: BoolArray,
) -> _FeasibleFace:
    """Find all potentially positive edge masses and budget slacks on a face.

    Write the flow and scaled budget equations as A x = b, x >= 0.
    Homogenize x = (z + h) / t, with 0 <= z <= 1, h >= 0 and t >= 1.
    Maximizing sum(z) makes z_i = 1 for every potentially positive coordinate:
    average their feasible witnesses and increase t. The equality dual exposes
    the forced zeros. Both witnesses are checked before reducing the cone.
    """
    costs = model.C[:, support.edges]
    scales = _budget_scales(costs, budgets)
    matrix = sparse.csc_matrix(
        sparse.bmat(
            [
                [support.flow, None],
                [sparse.csc_matrix(costs / scales[:, None]), sparse.eye(2)],
            ],
            format="csc",
        )
    )
    allowed = np.r_[allowed_edges, ~required_tight]
    if not allowed_edges.any():
        return _FeasibleFace("infeasible")
    a = matrix[:, allowed]
    b = np.r_[support.d0, budgets / scales]
    n = a.shape[1]
    eq = sparse.hstack((a, a, sparse.csc_matrix(-b[:, None])), format="csc")
    solved = linprog(
        np.r_[-np.ones(n), np.zeros(n + 1)],
        A_eq=eq,
        b_eq=np.zeros(b.size),
        bounds=[(0, 1)] * n + [(0, None)] * n + [(1, None)],
        method="highs-ds",
        options=lp_exact.HIGHS_OPTIONS,
    )
    if solved.status == 2:
        return _FeasibleFace("infeasible")
    if not solved.success:
        return _FeasibleFace("inaccurate")
    z, h, t = solved.x[:n], solved.x[n : 2 * n], solved.x[-1]
    positive = z > 0.5
    y = -solved.eqlin.marginals
    exposure = a.T @ y
    errors = [
        np.max(np.abs(z - positive)),
        np.max(np.abs(a @ ((z + h) / t) - b)),
        max(0.0, -float(h.min()), 1.0 - t),
        np.max(np.abs(exposure[positive]), initial=0.0),
        np.max(1.0 - exposure[~positive], initial=0.0),
        abs(b @ y),
    ]
    # A small positive budget can still allow positive mass. When the dual
    # claims a forced zero, require b'y = 0 up to dot-product roundoff.
    roundoff = b.size * np.finfo(float).eps * (abs(b) @ abs(y))
    if (
        abs(b @ y) > roundoff
        or not np.isfinite(errors).all()
        or max(errors) > FACE_INDICATOR_TOL
    ):
        return _FeasibleFace("inaccurate")
    active = np.zeros_like(allowed)
    active[allowed] = positive
    graph = _reduce_face(model, support, active[:-2])
    if graph is None:
        return _FeasibleFace("inaccurate")
    witness = np.zeros(allowed.size)
    witness[allowed] = (z + h) / t
    return _FeasibleFace(
        "optimal",
        graph,
        ~active[-2:],
        dict(
            finite_support_edges=np.flatnonzero(support.edges),
            face_allowed_coordinates=allowed,
            face_witness=witness,
            face_exposing_dual=y,
            face_budget_scales=scales,
            tight_budgets=~active[-2:],
        ),
    )


def _solve_support_lp(
    model: Model, support: FiniteKLSupport, budgets: FloatArray
) -> _SupportLpResult:
    """Solve clinical LP on finite-KL support via interior-point Clarabel."""
    costs = model.C[:, support.edges]
    scales = _budget_scales(costs, budgets)
    clinical = sparse.csc_matrix(costs / scales[:, None])
    budgets = budgets / scales
    r_sup = model.r[support.edges]
    mu = cp.Variable(support.n_edges, nonneg=True)
    flow_eq = cp.matmul(support.flow, mu) == support.d0
    budget_ub = cp.matmul(clinical, mu) <= budgets
    problem = cp.Problem(cp.Maximize(r_sup @ mu), [flow_eq, budget_ub])
    problem.solve(solver=cp.CLARABEL, **CLARABEL_RADIUS_OPTIONS)

    raw_status = str(problem.status)
    if (
        raw_status != cp.OPTIMAL
        or problem.value is None
        or mu.value is None
        or flow_eq.dual_value is None
        or budget_ub.dual_value is None
    ):
        return _SupportLpResult(raw_status=raw_status)

    mu_val = np.asarray(mu.value, dtype=float)
    flow_dual = np.asarray(flow_eq.dual_value, dtype=float)
    prices = np.asarray(budget_ub.dual_value, dtype=float)
    primal_obj = float(r_sup @ np.maximum(mu_val, 0.0))
    dual_obj = float(support.d0 @ flow_dual + budgets @ prices)
    reduced_costs = np.asarray(
        support.flow.T @ flow_dual + clinical.T @ prices - r_sup, dtype=float
    )
    primal_errors = [
        max(0.0, -float(mu_val.min())),
        float(np.max(np.abs(support.flow @ mu_val - support.d0))),
        float(np.max(np.maximum(0.0, clinical @ mu_val - budgets))),
    ]
    dual_errors = [
        max(0.0, -float(prices.min())),
        max(0.0, -float(reduced_costs.min())),
        abs(dual_obj - primal_obj),
    ]
    return _SupportLpResult(
        raw_status=raw_status,
        primal_objective=primal_obj,
        dual_objective=dual_obj,
        primal_ok=within_reference_tol(primal_errors),
        dual_ok=within_reference_tol(dual_errors),
    )


def _solve_kl_min_cone(
    model: Model, face: FiniteKLSupport, budgets: FloatArray, tight_mask: BoolArray
) -> tuple[cp.Problem, ConicSolution | None]:
    """Minimize sum(t) with free prices for the face's equality constraints."""
    cone = ConeVariables(face)
    costs = model.C[:, face.edges]
    scales = _budget_scales(costs, budgets)
    clinical = sparse.csc_matrix(costs / scales[:, None])
    limits = budgets / scales
    rows: list[tuple[BoolArray, cp.Constraint]] = []
    if tight_mask.any():
        rows.append(
            (tight_mask, cp.matmul(clinical[tight_mask], cone.mu) == limits[tight_mask])
        )
    inequality = ~tight_mask
    if inequality.any():
        rows.append(
            (inequality, cp.matmul(clinical[inequality], cone.mu) <= limits[inequality])
        )
    problem = cone.solve(
        cp.Minimize(cp.sum(cone.t)), [row for _, row in rows], CLARABEL_RADIUS_OPTIONS
    )
    prices = np.empty(2)
    for mask, constraint in rows:
        if constraint.dual_value is None:
            return problem, None
        prices[mask] = constraint.dual_value
    return problem, cone.solution(prices / scales)


def _verify_kl_min_bellman_dual(
    model: Model,
    face: FiniteKLSupport,
    budgets: FloatArray,
    tight_mask: BoolArray,
    policy: FloatArray,
    evaluation: Evaluation,
    kl_value: float,
    prices: FloatArray,
) -> tuple[dict[str, Any], FloatArray | None, FloatArray | None]:
    """Run independent tau=1 Soft-Bellman dual evaluation on the face subgraph."""
    bellman_prices = np.where(tight_mask, prices, np.maximum(prices, 0.0))
    prior_mass = np.bincount(
        face.state_indices, weights=face.prior, minlength=face.n_states
    )
    prior_tilde = face.prior / prior_mass[face.state_indices]
    r_tilde = np.log(prior_mass[face.state_indices]) - np.asarray(
        model.C[:, face.edges].T @ bellman_prices, dtype=float
    )
    face_model = Model(
        n=face.n_states,
        states=face.state_indices,
        actions=model.actions[face.edges],
        edge_transition=face.transition,
        B=face.flow,
        r=r_tilde,
        C=np.zeros((2, face.n_edges), dtype=float),
        d0=face.d0,
        gamma=1.0,
        expert=prior_tilde,
    )
    try:
        dual = trajectory_kl_dual(
            face_model, np.zeros(3, dtype=float), np.array([0.0, 0.0, 1.0])
        )
    except RuntimeError as error:
        return {"error": str(error)}, None, None

    lower_bound = -(dual.objective + float(budgets @ bellman_prices))
    full_value = np.zeros(model.n, dtype=float)
    full_value[face.reachable] = dual.value
    full_policy = model.expert.copy()
    full_policy[face.reachable[model.states]] = 0.0
    full_policy[face.edges] = dual.policy

    visits = evaluation.state_occupancy
    tv = 0.5 * (visits[model.states] @ np.abs(policy - full_policy)) / visits.sum()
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


def _certify_kl_min_solution(
    model: Model,
    face: FiniteKLSupport,
    budgets: FloatArray,
    tight_mask: BoolArray,
    conic: ConicSolution,
    diagnostics: dict[str, Any],
    *,
    expected_reward: float | None = None,
) -> SolverResult:
    """Recover full-model policy and run primal, conic KKT, and Bellman certification."""
    mu_full = face.expand_occupancy(conic.mu)
    negative_mass = max(0.0, -float(mu_full.min()))
    flow_residual = float(np.max(np.abs(model.B @ mu_full - model.d0)))
    policy = recover_policy(model, np.maximum(mu_full, 0.0))
    evaluation = evaluate(model, policy)
    kl_value = trajectory_kl(model, evaluation.edge_occupancy)
    policy_deviations = evaluation.cost_returns - budgets
    policy_slack = -policy_deviations
    policy_flow_residual = float(
        np.max(np.abs(model.B @ evaluation.edge_occupancy - model.d0))
    )
    scales = _budget_scales(model.C, budgets)
    scaled_deviations = (
        np.where(tight_mask, abs(policy_deviations), np.maximum(policy_deviations, 0))
        / scales
    )
    policy_budget_violation = float(
        max(
            float(np.max(np.abs(policy_deviations[tight_mask])))
            if tight_mask.any()
            else 0.0,
            float(np.max(np.maximum(0.0, policy_deviations[~tight_mask])))
            if (~tight_mask).any()
            else 0.0,
        )
    )
    dual_objective = -float(face.d0 @ conic.flow_dual + budgets @ conic.prices)
    primal_objective = float(conic.t.sum())
    solver_gap = abs(primal_objective - dual_objective)

    diagnostics.update(
        primal_objective=primal_objective,
        dual_objective=dual_objective,
        solver_gap=solver_gap,
        reward=evaluation.reward_return,
        clinical_costs=evaluation.cost_returns,
        trajectory_kl=kl_value,
        budget_deviations=policy_deviations,
        budget_violation=policy_budget_violation,
        policy_flow_residual=policy_flow_residual,
        flow_residual=flow_residual,
        negative_mass=negative_mass,
        duality_gap=kl_value - dual_objective,
    )
    primal_checks = [
        negative_mass,
        flow_residual,
        policy_flow_residual,
        policy_budget_violation,
        float(scaled_deviations.max()),
        solver_gap,
        abs(diagnostics["duality_gap"]),
    ]
    if expected_reward is not None:
        reward_error = abs(evaluation.reward_return - expected_reward)
        diagnostics["lp_reward_error"] = reward_error
        primal_checks.append(reward_error)

    if not within_reference_tol(primal_checks):
        return SolverResult(status="inaccurate", diagnostics=diagnostics)

    kkt, arrays = cone_kkt(
        model,
        face,
        conic,
        budgets - model.C[:, face.edges] @ conic.mu,
        policy_slack,
        equality=tight_mask,
        reward=0.0,
        temperature=1.0,
        dual_objective=dual_objective,
        gap=kl_value - dual_objective,
    )
    bellman_report, bellman_value, bellman_policy = _verify_kl_min_bellman_dual(
        model, face, budgets, tight_mask, policy, evaluation, kl_value, conic.prices
    )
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
        flow_dual=bellman_value,
        diagnostics=diagnostics,
        certificate_arrays=arrays,
    )


def _analytic_zero_min_kl(
    model: Model,
    support: FiniteKLSupport,
    budgets: FloatArray,
    expert: Evaluation,
) -> SolverResult:
    """Return exact zero-KL primal-dual certificate when safe clinician is feasible."""
    conic = ConicSolution(
        mu=expert.edge_occupancy[support.edges].copy(),
        t=np.zeros(support.n_edges, dtype=float),
        nu=expert.state_occupancy[support.reachable].copy(),
        flow_dual=np.zeros(support.n_states, dtype=float),
        marginal_dual=-np.ones(support.n_states, dtype=float),
        prices=np.zeros(2, dtype=float),
        cone_dual=np.column_stack(
            [
                -np.ones(support.n_edges, dtype=float),
                -np.ones(support.n_edges, dtype=float),
                np.ones(support.n_edges, dtype=float),
            ]
        ),
    )
    diagnostics: dict[str, Any] = dict(
        method="zero_kl_feasible", solver_status="analytic"
    )
    result = _certify_kl_min_solution(
        model, support, budgets, np.zeros(2, dtype=bool), conic, diagnostics
    )
    if result.status == "optimal":
        result.diagnostics["min_kl"] = 0.0
    return result


def solve_min_kl(model: Model, budgets: ArrayLike) -> SolverResult:
    """Minimize trajectory KL over clinically feasible policies on finite-KL support."""
    budget_arr = _validate_radius_inputs(model, budgets)
    support = finite_kl_subgraph(model)
    expert = evaluate(model, model.expert)
    if np.all(expert.cost_returns <= budget_arr):
        return _analytic_zero_min_kl(model, support, budget_arr, expert)

    clinical_face = _feasible_face(
        model,
        support,
        budget_arr,
        np.ones(support.n_edges, dtype=bool),
        np.zeros(2, dtype=bool),
    )
    face, tight_mask = clinical_face.graph, clinical_face.tight
    if face is None or tight_mask is None:
        diagnostics: dict[str, Any] = {
            "method": "clinical_feasible_face",
            "reason": clinical_face.status,
        }
        if clinical_face.status == "infeasible":
            diagnostics["min_kl"] = float("inf")
        return SolverResult(status=clinical_face.status, diagnostics=diagnostics)
    problem, conic = _solve_kl_min_cone(model, face, budget_arr, tight_mask)
    diagnostics = dict(cone_diagnostics(problem, conic), method="clarabel_min_kl")
    if problem.status != cp.OPTIMAL or conic is None:
        status = cone_failure_status(problem.status)
        return SolverResult(
            status="inaccurate" if status == "infeasible" else status,
            diagnostics=diagnostics,
        )

    result = _certify_kl_min_solution(
        model, face, budget_arr, tight_mask, conic, diagnostics
    )
    if result.status == "optimal":
        result.diagnostics["min_kl"] = float(result.diagnostics["trajectory_kl"])
        result.certificate_arrays.update(clinical_face.arrays)
    return result


def solve_saturation_kl(model: Model, budgets: ArrayLike) -> SolverResult:
    """Minimize trajectory KL on the clinical LP optimal face (minimum saturation radius)."""
    budget_arr = _validate_radius_inputs(model, budgets)
    scales = _budget_scales(model.C, budget_arr)
    clinical = model.C / scales[:, None]
    limits = budget_arr / scales
    lp = lp_exact.solve_occupancy_lp(model, clinical, limits)
    if not lp.success:
        if lp.status == 2:
            return SolverResult(
                status="infeasible",
                diagnostics=dict(
                    method="lp_optimal_face",
                    reason="clinical_lp_infeasible",
                    saturation_kl=float("inf"),
                ),
            )
        return SolverResult(
            status="inaccurate",
            diagnostics=dict(
                method="lp_optimal_face",
                reason="clinical_lp_unverified",
                lp_status=lp.message,
            ),
        )

    mu_lp, value, prices, rc = lp_exact.occupancy_variables(lp)
    reconstructed_rc = model.B.T @ value + clinical.T @ prices - model.r
    lp_reward = float(model.r @ mu_lp)
    lp_slack = limits - clinical @ mu_lp
    errors = [
        np.max(np.abs(model.B @ mu_lp - model.d0)),
        np.max(-lp_slack),
        np.max(-mu_lp),
        np.max(-prices),
        np.max(-rc),
        np.max(np.abs(reconstructed_rc - rc)),
        np.max(np.abs(mu_lp * rc)),
        np.max(np.abs(prices * lp_slack)),
        abs(model.d0 @ value + limits @ prices - lp_reward),
    ]
    if not within_reference_tol(errors):
        return SolverResult(
            status="inaccurate",
            diagnostics=dict(
                method="lp_optimal_face",
                reason="clinical_lp_unverified",
                lp_reward=lp_reward,
            ),
        )

    support = finite_kl_subgraph(model)
    support_lp = _solve_support_lp(model, support, budget_arr)
    if support_lp.raw_status == cp.INFEASIBLE:
        return SolverResult(
            status="no_finite_saturation",
            diagnostics=dict(
                method="lp_optimal_face",
                reason="support_clinically_infeasible",
                lp_reward=lp_reward,
                support_lp_status=support_lp.raw_status,
                saturation_kl=float("inf"),
            ),
        )

    if (
        support_lp.raw_status != cp.OPTIMAL
        or support_lp.primal_objective is None
        or support_lp.dual_objective is None
        or not (support_lp.primal_ok and support_lp.dual_ok)
    ):
        status = cone_failure_status(support_lp.raw_status)
        return SolverResult(
            status="inaccurate" if support_lp.raw_status == cp.OPTIMAL else status,
            diagnostics=dict(
                method="lp_optimal_face",
                reason="support_lp_unverified",
                lp_reward=lp_reward,
                support_lp_status=support_lp.raw_status,
            ),
        )

    reward_gap = lp_reward - support_lp.primal_objective
    dual_reward_gap = lp_reward - support_lp.dual_objective
    # Complementarity with any optimal dual of the ORIGINAL LP characterizes
    # its optimal face, including when the finite-KL support is smaller.
    rc_scale = (
        abs(model.B).T @ abs(value) + abs(clinical).T @ abs(prices) + abs(model.r)
    )
    roundoff = 32 * np.finfo(float).eps * rc_scale
    ambiguous = (rc != 0) & (rc <= roundoff)
    if ambiguous[support.edges].any() or np.any(rc < -roundoff) or np.any(prices < 0):
        return SolverResult(
            status="inaccurate",
            diagnostics=dict(method="lp_optimal_face", reason="ambiguous_lp_dual"),
        )
    allowed_edges = rc[support.edges] == 0
    optimal_face = _feasible_face(model, support, budget_arr, allowed_edges, prices > 0)
    if (
        optimal_face.status == "infeasible"
        and np.any(mu_lp[~support.edges] > 0)
        and dual_reward_gap > 0
    ):
        return SolverResult(
            status="no_finite_saturation",
            diagnostics=dict(
                method="lp_optimal_face",
                reason="support_cannot_attain_lp_optimum",
                lp_reward=lp_reward,
                support_lp_reward=support_lp.primal_objective,
                support_lp_dual_objective=support_lp.dual_objective,
                reward_gap_on_support=reward_gap,
                support_lp_dual_gap=support_lp.dual_objective
                - support_lp.primal_objective,
                saturation_kl=float("inf"),
            ),
        )
    if abs(reward_gap) > REFERENCE_TOL or abs(dual_reward_gap) > REFERENCE_TOL:
        return SolverResult(
            status="inaccurate",
            diagnostics=dict(
                method="lp_optimal_face",
                reason="support_lp_reward_mismatch",
                lp_reward=lp_reward,
                support_lp_reward=support_lp.primal_objective,
                support_lp_dual_objective=support_lp.dual_objective,
            ),
        )

    face, tight_mask = optimal_face.graph, optimal_face.tight
    if face is None or tight_mask is None:
        return SolverResult(
            status="inaccurate",
            diagnostics=dict(
                method="lp_optimal_face",
                reason="unverified_optimal_face",
                lp_reward=lp_reward,
            ),
        )

    included_local = face.edges[support.edges]
    excluded_by_rc = ~allowed_edges
    support_rc = reconstructed_rc[support.edges]
    excluded_rc = support_rc[excluded_by_rc]
    equations = np.vstack(
        (
            face.flow.toarray(),
            clinical[tight_mask][:, face.edges],
        )
    )
    rank = int(np.linalg.matrix_rank(equations))
    face_certificate: dict[str, Any] = dict(
        lp_reward=lp_reward,
        support_lp_reward=support_lp.primal_objective,
        support_lp_dual_objective=support_lp.dual_objective,
        support_lp_gap=abs(support_lp.dual_objective - support_lp.primal_objective),
        lp_multipliers=prices / scales,
        tight_budgets=tight_mask.tolist(),
        face_states=face.n_states,
        face_edges=face.n_edges,
        extra_face_actions=face.n_edges - face.n_states,
        constraint_rank=rank,
        constraint_excess_dof=face.n_edges - rank,
        pruned_zero_rc_edges=int((~included_local & ~excluded_by_rc).sum()),
        max_included_reduced_cost=float(np.max(np.abs(support_rc[included_local]))),
        min_excluded_reduced_cost=float(excluded_rc.min())
        if excluded_rc.size
        else None,
    )

    problem, conic = _solve_kl_min_cone(model, face, budget_arr, tight_mask)
    diagnostics = dict(
        cone_diagnostics(problem, conic), method="clarabel_lp_face_min_kl"
    )
    diagnostics["face_certificate"] = face_certificate
    if problem.status != cp.OPTIMAL or conic is None:
        status = cone_failure_status(problem.status)
        return SolverResult(
            status="inaccurate" if status == "infeasible" else status,
            diagnostics=diagnostics,
        )

    result = _certify_kl_min_solution(
        model,
        face,
        budget_arr,
        tight_mask,
        conic,
        diagnostics,
        expected_reward=lp_reward,
    )
    if result.status == "optimal":
        result.diagnostics["saturation_kl"] = float(result.diagnostics["trajectory_kl"])
        result.certificate_arrays.update(
            optimal_face.arrays,
            lp_flow_dual=value,
            lp_reduced_costs=rc,
            lp_budget_prices=prices / scales,
        )
    return result
