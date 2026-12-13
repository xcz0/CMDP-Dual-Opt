"""Exact minimum feasible KL radius and LP optimal-face saturation radius solvers."""

from dataclasses import dataclass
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
    finite_kl_support,
    trajectory_kl_dual,
)
from ..base import SolverResult, budget_vector
from ..lp import exact as lp_exact
from .certificates import certified_cone_result, cone_kkt, primal_within_tolerance
from .common import (
    ConicSolution,
    ConeVariables,
    REFERENCE_TOL,
    cone_diagnostics,
    cone_failure_status,
    recover_cone_policy,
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
    objectives: tuple[float, float] | None = None


def _validate_radius_inputs(model: Model, budgets: ArrayLike) -> FloatArray:
    if model.gamma != 1:
        raise ValueError("trajectory KL requires gamma=1")
    return budget_vector(budgets)


def _budget_scales(costs: FloatArray, budgets: FloatArray) -> FloatArray:
    scales = np.maximum(np.max(np.abs(costs), axis=1), np.abs(budgets))
    # A power of two rescales the binary input without rounding coefficients.
    _, exponent = np.frexp(np.where(scales > 0, scales, 1.0))
    return np.ldexp(np.ones_like(scales), exponent - 1)


@dataclass
class _FeasibleFace:
    graph: FiniteKLSupport
    tight: BoolArray
    arrays: dict[str, np.ndarray]


def _feasible_face(
    model: Model,
    support: FiniteKLSupport,
    budgets: FloatArray,
    allowed_edges: BoolArray,
    required_tight: BoolArray,
) -> _FeasibleFace | str:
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
        return "infeasible"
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
        return "infeasible"
    if not solved.success:
        return "inaccurate"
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
        return "inaccurate"
    active = np.zeros_like(allowed)
    active[allowed] = positive
    edges = np.zeros_like(support.edges)
    edges[support.edges] = active[:-2]
    reachable, reached_edges = finite_kl_support(model, allowed=edges)
    # Every retained edge must be reachable, every reached state must have an action.
    if not np.array_equal(edges, reached_edges) or not np.array_equal(
        reachable, np.bincount(model.states[edges], minlength=model.n) > 0
    ):
        return "inaccurate"
    witness = np.zeros(allowed.size)
    witness[allowed] = (z + h) / t
    return _FeasibleFace(
        FiniteKLSupport.from_masks(model, reachable, edges),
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
    errors = [
        -mu_val.min(),
        np.max(np.abs(support.flow @ mu_val - support.d0)),
        np.max(clinical @ mu_val - budgets),
        -prices.min(),
        -reduced_costs.min(),
        abs(dual_obj - primal_obj),
    ]
    return _SupportLpResult(
        raw_status=raw_status,
        objectives=(primal_obj, dual_obj) if within_reference_tol(errors) else None,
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
) -> tuple[dict[str, Any], FloatArray, FloatArray]:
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
    dual = trajectory_kl_dual(face_model, np.zeros(3), [0.0, 0.0, 1.0])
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


def _zero_kl_certificate(support: FiniteKLSupport, expert: Evaluation) -> ConicSolution:
    """Analytic zero-KL solution when the clinician satisfies both budgets."""
    return ConicSolution(
        mu=expert.edge_occupancy[support.edges].copy(),
        t=np.zeros(support.n_edges, dtype=float),
        nu=expert.state_occupancy[support.reachable].copy(),
        flow_dual=np.zeros(support.n_states, dtype=float),
        marginal_dual=-np.ones(support.n_states, dtype=float),
        prices=np.zeros(2, dtype=float),
        cone_dual=np.tile([-1.0, -1.0, 1.0], (support.n_edges, 1)),
    )


def _solve_radius(
    model: Model,
    budgets: FloatArray,
    reduced: _FeasibleFace,
    *,
    expert: Evaluation | None = None,
    face_certificate: dict[str, Any] | None = None,
) -> SolverResult:
    """Minimize KL on a verified face and check both independent certificates."""
    face, tight_mask = reduced.graph, reduced.tight
    if expert is not None:
        conic = _zero_kl_certificate(face, expert)
        diagnostics: dict[str, Any] = dict(
            method="zero_kl_feasible", solver_status="analytic"
        )
    else:
        problem, conic = _solve_kl_min_cone(model, face, budgets, tight_mask)
        diagnostics = cone_diagnostics(problem, conic)
        diagnostics["method"] = "clarabel_min_kl"
        if face_certificate is not None:
            diagnostics.update(
                method="clarabel_lp_face_min_kl", face_certificate=face_certificate
            )
        if problem.status != cp.OPTIMAL or conic is None:
            # A cone infeasibility contradicts the relative-interior LP witness.
            status = (
                "inaccurate"
                if problem.status == cp.INFEASIBLE
                else cone_failure_status(problem.status)
            )
            return SolverResult(status=status, diagnostics=diagnostics)

    policy, evaluation = recover_cone_policy(
        model, face, conic, budgets, diagnostics, equality=tight_mask
    )
    kl_value = diagnostics["trajectory_kl"]
    deviations = diagnostics["budget_deviations"]
    violations = np.where(tight_mask, abs(deviations), np.maximum(deviations, 0))
    scaled_error = float(np.max(violations / _budget_scales(model.C, budgets)))
    dual_objective = -float(face.d0 @ conic.flow_dual + budgets @ conic.prices)
    primal_objective = float(conic.t.sum())
    solver_gap = abs(primal_objective - dual_objective)

    diagnostics.update(
        primal_objective=primal_objective,
        dual_objective=dual_objective,
        solver_gap=solver_gap,
        duality_gap=kl_value - dual_objective,
    )
    reward_error = 0.0
    if face_certificate is not None:
        reward_error = abs(evaluation.reward_return - face_certificate["lp_reward"])
        diagnostics["lp_reward_error"] = reward_error
    if not primal_within_tolerance(diagnostics, scaled_error, reward_error):
        return SolverResult(status="inaccurate", diagnostics=diagnostics)

    kkt = cone_kkt(
        model,
        face,
        conic,
        budgets - model.C[:, face.edges] @ conic.mu,
        -deviations,
        equality=tight_mask,
        reward=0.0,
        temperature=1.0,
        dual_objective=dual_objective,
        gap=kl_value - dual_objective,
    )
    bellman = _verify_kl_min_bellman_dual(
        model, face, budgets, tight_mask, policy, evaluation, kl_value, conic.prices
    )
    result = certified_cone_result(
        policy, evaluation, conic, diagnostics, kkt, bellman, radius=True
    )
    if result.status == "optimal":
        key = "min_kl" if face_certificate is None else "saturation_kl"
        diagnostics[key] = 0.0 if expert is not None else kl_value
        result.certificate_arrays.update(reduced.arrays)
    return result


def solve_min_kl(model: Model, budgets: ArrayLike) -> SolverResult:
    """Minimize trajectory KL over clinically feasible policies on finite-KL support."""
    budget_arr = _validate_radius_inputs(model, budgets)
    support = finite_kl_subgraph(model)
    expert = evaluate(model, model.expert)
    tight = np.zeros(2, dtype=bool)
    if np.all(expert.cost_returns <= budget_arr):
        return _solve_radius(
            model, budget_arr, _FeasibleFace(support, tight, {}), expert=expert
        )

    clinical_face = _feasible_face(
        model,
        support,
        budget_arr,
        np.ones(support.n_edges, dtype=bool),
        tight,
    )
    if isinstance(clinical_face, str):
        diagnostics: dict[str, Any] = dict(
            method="clinical_feasible_face", reason=clinical_face
        )
        if clinical_face == "infeasible":
            diagnostics["min_kl"] = float("inf")
        return SolverResult(status=clinical_face, diagnostics=diagnostics)
    return _solve_radius(model, budget_arr, clinical_face)


def solve_saturation_kl(model: Model, budgets: ArrayLike) -> SolverResult:
    """Minimize trajectory KL on the original clinical LP optimal face."""
    budget_arr = _validate_radius_inputs(model, budgets)
    scales = _budget_scales(model.C, budget_arr)
    clinical = model.C / scales[:, None]
    limits = budget_arr / scales
    lp = lp_exact.solve_occupancy_lp(model, clinical, limits)
    diagnostics: dict[str, Any] = dict(method="lp_optimal_face")

    def failure(reason: str, status: str = "inaccurate") -> SolverResult:
        diagnostics["reason"] = reason
        if status in ("infeasible", "no_finite_saturation"):
            diagnostics["saturation_kl"] = float("inf")
        return SolverResult(status=status, diagnostics=diagnostics)

    if not lp.success:
        if lp.status == 2:
            return failure("clinical_lp_infeasible", "infeasible")
        diagnostics["lp_status"] = lp.message
        return failure("clinical_lp_unverified")

    mu_lp, value, prices, rc = lp_exact.occupancy_variables(lp)
    lp_reward = float(model.r @ mu_lp)
    diagnostics["lp_reward"] = lp_reward
    residuals, reconstructed_rc = lp_exact.occupancy_residuals(
        model, clinical, limits, mu_lp, value, prices, rc
    )
    residuals["negative_mass"] = float(-mu_lp.min(initial=0.0))
    residuals["simplex_complementarity"] = float(np.max(abs(mu_lp * rc)))
    if not within_reference_tol([abs(x) for x in residuals.values()]):
        return failure("clinical_lp_unverified")

    support = finite_kl_subgraph(model)
    support_lp = _solve_support_lp(model, support, budget_arr)
    diagnostics["support_lp_status"] = support_lp.raw_status
    if support_lp.raw_status == cp.INFEASIBLE:
        if not np.any(mu_lp[~support.edges] > 0):
            return failure("support_lp_unverified")
        return failure("support_clinically_infeasible", "no_finite_saturation")
    if support_lp.objectives is None:
        status = support_lp.raw_status
        return failure(
            "support_lp_unverified",
            "inaccurate" if status == cp.OPTIMAL else cone_failure_status(status),
        )

    support_reward, support_bound = support_lp.objectives
    reward_gap = lp_reward - support_reward
    dual_reward_gap = lp_reward - support_bound
    diagnostics.update(
        support_lp_reward=support_reward, support_lp_dual_objective=support_bound
    )
    # Complementarity with the original LP dual, never an epsilon reward band.
    rc_scale = (
        abs(model.B).T @ abs(value) + abs(clinical).T @ abs(prices) + abs(model.r)
    )
    roundoff = 32 * np.finfo(float).eps * rc_scale
    ambiguous = (rc != 0) & (rc <= roundoff)
    if ambiguous[support.edges].any() or np.any(rc < -roundoff) or np.any(prices < 0):
        return failure("ambiguous_lp_dual")
    allowed_edges = rc[support.edges] == 0
    optimal_face = _feasible_face(model, support, budget_arr, allowed_edges, prices > 0)
    if (
        optimal_face == "infeasible"
        and np.any(mu_lp[~support.edges] > 0)
        and dual_reward_gap > 0
    ):
        diagnostics.update(
            reward_gap_on_support=reward_gap,
            support_lp_dual_gap=support_bound - support_reward,
        )
        return failure("support_cannot_attain_lp_optimum", "no_finite_saturation")
    if max(abs(reward_gap), abs(dual_reward_gap)) > REFERENCE_TOL:
        return failure("support_lp_reward_mismatch")
    if isinstance(optimal_face, str):
        return failure("unverified_optimal_face")

    face, tight_mask = optimal_face.graph, optimal_face.tight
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
        support_lp_reward=support_reward,
        support_lp_dual_objective=support_bound,
        support_lp_gap=abs(support_bound - support_reward),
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

    optimal_face.arrays.update(
        lp_flow_dual=value, lp_reduced_costs=rc, lp_budget_prices=prices / scales
    )
    return _solve_radius(
        model, budget_arr, optimal_face, face_certificate=face_certificate
    )
