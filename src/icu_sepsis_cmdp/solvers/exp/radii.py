"""Exact minimum feasible KL radius and LP optimal-face saturation radius solvers."""

from typing import Any

import cvxpy as cp
import numpy as np
from scipy import sparse

from ..._types import ArrayLike, BoolArray, FloatArray
from ...core import (
    Evaluation,
    FiniteKLSupport,
    Model,
    evaluate,
    finite_kl_subgraph,
)
from ..base import SolverResult, budget_vector
from . import faces
from .certificates import (
    certified_cone_result,
    cone_kkt,
    primal_within_tolerance,
    verify_kl_min_bellman_dual,
)
from .common import (
    CLARABEL_RADIUS_OPTIONS,
    ConeVariables,
    ConicSolution,
    cone_diagnostics,
    cone_failure_status,
    recover_cone_policy,
)


def _validate_radius_inputs(model: Model, budgets: ArrayLike) -> FloatArray:
    if model.discount_factor != 1:
        raise ValueError("trajectory KL requires gamma=1")
    return budget_vector(budgets)


def _solve_kl_min_cone(
    model: Model, face: FiniteKLSupport, budgets: FloatArray, tight_mask: BoolArray
) -> tuple[cp.Problem, ConicSolution | None]:
    """Minimize sum(t) with free prices for the face's equality constraints."""
    cone = ConeVariables(face)
    costs = model.costs[:, face.edges]
    scales = faces.budget_scales(costs, budgets)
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
    reduced: faces.FeasibleFace,
    *,
    expert: Evaluation | None = None,
) -> SolverResult:
    """Minimize KL on a verified face and check both independent certificates."""
    face_certificate = reduced.certificate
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
    scaled_error = float(np.max(violations / faces.budget_scales(model.costs, budgets)))
    dual_objective = -float(
        face.initial_distribution @ conic.flow_dual + budgets @ conic.prices
    )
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
        budgets - model.costs[:, face.edges] @ conic.mu,
        -deviations,
        equality=tight_mask,
        reward=0.0,
        temperature=1.0,
        dual_objective=dual_objective,
        gap=kl_value - dual_objective,
    )
    bellman = verify_kl_min_bellman_dual(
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
    expert = evaluate(model, model.reference_policy)
    tight = np.zeros(2, dtype=bool)
    if np.all(expert.cost_returns <= budget_arr):
        return _solve_radius(
            model, budget_arr, faces.FeasibleFace(support, tight, {}), expert=expert
        )

    clinical_face = faces.feasible_face(
        model,
        support,
        budget_arr,
        np.ones(support.n_edges, dtype=bool),
        tight,
    )
    if isinstance(clinical_face, faces.FaceFailure):
        if clinical_face.status == "infeasible":
            clinical_face.diagnostics["min_kl"] = float("inf")
        return SolverResult(
            status=clinical_face.status, diagnostics=clinical_face.diagnostics
        )
    return _solve_radius(model, budget_arr, clinical_face)


def solve_saturation_kl(model: Model, budgets: ArrayLike) -> SolverResult:
    """Minimize trajectory KL on the original clinical LP optimal face."""
    limits = _validate_radius_inputs(model, budgets)
    face = faces.optimal_face(model, limits)
    if isinstance(face, faces.FaceFailure):
        return SolverResult(status=face.status, diagnostics=face.diagnostics)
    return _solve_radius(model, limits, face)
