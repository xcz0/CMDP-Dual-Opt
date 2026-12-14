"""Verified clinical and reward-optimal faces of the finite-KL flow polytope."""

from dataclasses import dataclass
from typing import Any

import cvxpy as cp
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ..._types import BoolArray, FloatArray
from ...core import FiniteKLSupport, Model, finite_kl_subgraph, finite_kl_support
from ..lp import exact as lp_exact
from .common import (
    CLARABEL_RADIUS_OPTIONS,
    REFERENCE_TOL,
    cone_failure_status,
    within_reference_tol,
)


# Numerical tolerance for the dimensionless 0/1 relative-interior LP certificate.
FACE_INDICATOR_TOL = 1e-8


@dataclass(frozen=True)
class FaceFailure:
    """Keep numerical uncertainty separate from certified infeasibility."""

    status: str
    diagnostics: dict[str, Any]


@dataclass(kw_only=True)
class _SupportLpResult:
    raw_status: str
    objectives: tuple[float, float] | None = None


def budget_scales(costs: FloatArray, budgets: FloatArray) -> FloatArray:
    """Use one power of two per budget row, preserving binary coefficients."""
    scales = np.maximum(np.max(np.abs(costs), axis=1), np.abs(budgets))
    _, exponent = np.frexp(np.where(scales > 0, scales, 1.0))
    return np.ldexp(np.ones_like(scales), exponent - 1)


@dataclass
class FeasibleFace:
    """Retained graph, binding budgets, witnesses, and optional LP optimality report."""

    graph: FiniteKLSupport
    tight: BoolArray
    arrays: dict[str, np.ndarray]
    certificate: dict[str, Any] | None = None


def feasible_face(
    model: Model,
    support: FiniteKLSupport,
    budgets: FloatArray,
    allowed_edges: BoolArray,
    required_tight: BoolArray,
) -> FeasibleFace | FaceFailure:
    """Find all potentially positive edge masses and budget slacks on a face.

    Write the flow and scaled budget equations as A x = b, x >= 0.
    Homogenize x = (z + h) / t, with 0 <= z <= 1, h >= 0 and t >= 1.
    Maximizing sum(z) makes z_i = 1 for every potentially positive coordinate:
    average their feasible witnesses and increase t. The equality dual exposes
    the forced zeros. Both witnesses are checked before reducing the cone.
    """

    def failure(status: str) -> FaceFailure:
        return FaceFailure(status, dict(method="clinical_feasible_face", reason=status))

    costs = model.costs[:, support.edges]
    scales = budget_scales(costs, budgets)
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
        return failure("infeasible")
    a = matrix[:, allowed]
    b = np.r_[support.initial_distribution, budgets / scales]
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
        return failure("infeasible")
    if not solved.success:
        return failure("inaccurate")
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
        return failure("inaccurate")
    active = np.zeros_like(allowed)
    active[allowed] = positive
    edges = np.zeros_like(support.edges)
    edges[support.edges] = active[:-2]
    reachable, reached_edges = finite_kl_support(model, allowed=edges)
    # Every retained edge must be reachable, every reached state must have an action.
    if not np.array_equal(edges, reached_edges) or not np.array_equal(
        reachable, np.bincount(model.edge_states[edges], minlength=model.n_states) > 0
    ):
        return failure("inaccurate")
    witness = np.zeros(allowed.size)
    witness[allowed] = (z + h) / t
    return FeasibleFace(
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
    costs = model.costs[:, support.edges]
    scales = budget_scales(costs, budgets)
    clinical = sparse.csc_matrix(costs / scales[:, None])
    budgets = budgets / scales
    r_sup = model.reward[support.edges]
    mu = cp.Variable(support.n_edges, nonneg=True)
    flow_eq = cp.matmul(support.flow, mu) == support.initial_distribution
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
    dual_obj = float(support.initial_distribution @ flow_dual + budgets @ prices)
    reduced_costs = np.asarray(
        support.flow.T @ flow_dual + clinical.T @ prices - r_sup, dtype=float
    )
    errors = [
        -mu_val.min(),
        np.max(np.abs(support.flow @ mu_val - support.initial_distribution)),
        np.max(clinical @ mu_val - budgets),
        -prices.min(),
        -reduced_costs.min(),
        abs(dual_obj - primal_obj),
    ]
    return _SupportLpResult(
        raw_status=raw_status,
        objectives=(primal_obj, dual_obj) if within_reference_tol(errors) else None,
    )


def _face_geometry(
    reduced: FeasibleFace,
    support: FiniteKLSupport,
    clinical: FloatArray,
    allowed_edges: BoolArray,
    reconstructed_rc: FloatArray,
) -> dict[str, Any]:
    """Measure the rank of retained equations and check reduced costs on the face."""
    face, tight_mask = reduced.graph, reduced.tight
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
    return dict(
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


def optimal_face(model: Model, budget_arr: FloatArray) -> FeasibleFace | FaceFailure:
    """Intersect the clinical LP optimum with the reachable positive-prior graph."""
    scales = budget_scales(model.costs, budget_arr)
    clinical = model.costs / scales[:, None]
    limits = budget_arr / scales
    lp = lp_exact.solve_occupancy_lp(model, clinical, limits)
    diagnostics: dict[str, Any] = dict(method="lp_optimal_face")

    def failure(reason: str, status: str = "inaccurate") -> FaceFailure:
        diagnostics["reason"] = reason
        if status in ("infeasible", "no_finite_saturation"):
            diagnostics["saturation_kl"] = float("inf")
        return FaceFailure(status, diagnostics)

    if not lp.success:
        if lp.status == 2:
            return failure("clinical_lp_infeasible", "infeasible")
        diagnostics["lp_status"] = lp.message
        return failure("clinical_lp_unverified")

    variables = lp_exact.occupancy_variables(lp)
    mu_lp, value = variables.mass, variables.flow_dual
    prices, rc = variables.prices, variables.reduced_costs
    lp_reward = float(model.reward @ mu_lp)
    diagnostics["lp_reward"] = lp_reward
    residuals, reconstructed_rc = lp_exact.occupancy_residuals(
        model, clinical, limits, variables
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
        abs(model.flow).T @ abs(value)
        + abs(clinical).T @ abs(prices)
        + abs(model.reward)
    )
    roundoff = 32 * np.finfo(float).eps * rc_scale
    ambiguous = (rc != 0) & (rc <= roundoff)
    if ambiguous[support.edges].any() or np.any(rc < -roundoff) or np.any(prices < 0):
        return failure("ambiguous_lp_dual")
    allowed_edges = rc[support.edges] == 0
    reduced = feasible_face(model, support, budget_arr, allowed_edges, prices > 0)
    if (
        isinstance(reduced, FaceFailure)
        and reduced.status == "infeasible"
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
    if isinstance(reduced, FaceFailure):
        return failure("unverified_optimal_face")

    reduced.certificate = dict(
        lp_reward=lp_reward,
        support_lp_reward=support_reward,
        support_lp_dual_objective=support_bound,
        support_lp_gap=abs(support_bound - support_reward),
        lp_multipliers=prices / scales,
        **_face_geometry(reduced, support, clinical, allowed_edges, reconstructed_rc),
    )
    reduced.arrays.update(
        lp_flow_dual=value, lp_reduced_costs=rc, lp_budget_prices=prices / scales
    )
    return reduced
