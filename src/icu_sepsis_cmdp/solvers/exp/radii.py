"""Exact minimum feasible KL radius and LP optimal-face saturation radius solvers."""

from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ..._types import ArrayLike, BoolArray, FloatArray, IntArray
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
from .certificates import exp_violation
from .common import ConicSolution, REFERENCE_TOL, within_reference_tol
from .cone_exact import _CVXPY_STATUS_MAP

CLARABEL_RADIUS_OPTIONS: dict[str, Any] = {
    "direct_solve_method": "qdldl",
    "tol_gap_abs": 1e-10,
    "tol_gap_rel": 1e-10,
    "tol_feas": 1e-10,
}

# Numerical tolerance for the dimensionless 0/1 relative-interior LP certificate.
FACE_INDICATOR_TOL = 1e-8


@dataclass(frozen=True)
class _FaceSubgraph:
    """Compact subgraph for KL minimization, retaining original unnormalized prior."""

    states_global: IntArray
    edges_global: BoolArray
    state_indices: IntArray
    prior: FloatArray
    flow: sparse.csc_matrix
    transition: sparse.csr_matrix
    d0: FloatArray
    clinical: sparse.csc_matrix

    @property
    def n_states(self) -> int:
        return int(self.states_global.size)

    @property
    def n_edges(self) -> int:
        return int(self.prior.size)

    def expand_occupancy(self, mass: FloatArray) -> FloatArray:
        """Lift compact edge mass to full safe-edge indexing."""
        full = np.zeros(self.edges_global.size, dtype=float)
        full[self.edges_global] = mass
        return full


@dataclass(kw_only=True)
class _KlMinConeResult:
    raw_status: str
    problem: cp.Problem
    conic: ConicSolution | None = None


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


def _full_support_face(model: Model, support: FiniteKLSupport) -> _FaceSubgraph:
    return _FaceSubgraph(
        states_global=np.flatnonzero(support.reachable),
        edges_global=support.edges,
        state_indices=support.state_indices,
        prior=support.prior,
        flow=support.flow,
        transition=support.transition,
        d0=support.d0,
        clinical=sparse.csc_matrix(model.C[:, support.edges]),
    )


def _reduce_face(
    model: Model, support: FiniteKLSupport, active_edges: BoolArray
) -> _FaceSubgraph | None:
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

    state_map = np.cumsum(reachable) - 1
    state_indices = state_map[support.state_indices[reach_edges]]
    n_f = int(reachable.sum())
    if np.any(np.bincount(state_indices, minlength=n_f) == 0):
        return None

    support_states = np.flatnonzero(support.reachable)
    support_edges = np.flatnonzero(support.edges)
    edges_global = np.zeros(support.edges.size, dtype=bool)
    edges_global[support_edges[reach_edges]] = True
    return _FaceSubgraph(
        states_global=support_states[reachable],
        edges_global=edges_global,
        state_indices=state_indices,
        prior=support.prior[reach_edges],
        flow=support.flow[reachable][:, reach_edges],
        transition=support.transition[reach_edges][:, reachable],
        d0=support.d0[reachable],
        clinical=sparse.csc_matrix(model.C[:, edges_global]),
    )


def _budget_scales(costs: FloatArray, budgets: FloatArray) -> FloatArray:
    scales = np.maximum(np.max(np.abs(costs), axis=1), np.abs(budgets))
    # A power of two rescales the binary input without rounding coefficients.
    _, exponent = np.frexp(np.where(scales > 0, scales, 1.0))
    return np.ldexp(np.ones_like(scales), exponent - 1)


@dataclass
class _FeasibleFace:
    status: str
    graph: _FaceSubgraph | None = None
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
    try:
        problem.solve(solver=cp.CLARABEL, verbose=False, **CLARABEL_RADIUS_OPTIONS)
    except cp.SolverError:
        return _SupportLpResult(raw_status=cp.SOLVER_ERROR)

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
    face: _FaceSubgraph, budgets: FloatArray, tight_mask: BoolArray
) -> _KlMinConeResult:
    """Minimize sum(t) on a face subgraph with equality/inequality clinical budgets."""
    n, m = face.n_states, face.n_edges
    states, edge_ids = face.state_indices, np.arange(m)
    incidence = sparse.csc_matrix((np.ones(m), (states, edge_ids)), shape=(n, m))
    ref_matrix = sparse.csc_matrix((face.prior, (edge_ids, states)), shape=(m, n))

    mu, t, nu = cp.Variable(m), cp.Variable(m), cp.Variable(n)
    flow_eq = cp.matmul(face.flow, mu) == face.d0
    marginal_eq = cp.matmul(incidence, mu) - nu == 0
    constraints: list[cp.Constraint] = [flow_eq, marginal_eq]

    costs = face.clinical.toarray()
    scales = _budget_scales(costs, budgets)
    clinical = sparse.csc_matrix(costs / scales[:, None])
    budgets = budgets / scales
    eq_indices = np.flatnonzero(tight_mask)
    ub_indices = np.flatnonzero(~tight_mask)
    budget_eq = (
        cp.matmul(clinical[eq_indices], mu) == budgets[eq_indices]
        if eq_indices.size
        else None
    )
    budget_ub = (
        cp.matmul(clinical[ub_indices], mu) <= budgets[ub_indices]
        if ub_indices.size
        else None
    )
    if budget_eq is not None:
        constraints.append(budget_eq)
    if budget_ub is not None:
        constraints.append(budget_ub)

    exp_cone = cp.ExpCone(-t, mu, cp.matmul(ref_matrix, nu))
    constraints.append(exp_cone)

    problem = cp.Problem(cp.Minimize(cp.sum(t)), constraints)
    try:
        problem.solve(solver=cp.CLARABEL, verbose=False, **CLARABEL_RADIUS_OPTIONS)
    except cp.SolverError:
        return _KlMinConeResult(raw_status=cp.SOLVER_ERROR, problem=problem)

    raw_status = str(problem.status)
    cone_duals = exp_cone.dual_value
    if (
        mu.value is None
        or t.value is None
        or nu.value is None
        or flow_eq.dual_value is None
        or marginal_eq.dual_value is None
        or (budget_eq is not None and budget_eq.dual_value is None)
        or (budget_ub is not None and budget_ub.dual_value is None)
        or cone_duals is None
        or any(component is None for component in cone_duals)
    ):
        return _KlMinConeResult(raw_status=raw_status, problem=problem)

    prices = np.zeros(2, dtype=float)
    if budget_eq is not None and budget_eq.dual_value is not None:
        prices[eq_indices] = np.asarray(budget_eq.dual_value, dtype=float)
    if budget_ub is not None and budget_ub.dual_value is not None:
        prices[ub_indices] = np.asarray(budget_ub.dual_value, dtype=float)

    conic = ConicSolution(
        mu=np.asarray(mu.value, dtype=float),
        t=np.asarray(t.value, dtype=float),
        nu=np.asarray(nu.value, dtype=float),
        flow_dual=np.asarray(flow_eq.dual_value, dtype=float),
        marginal_dual=np.asarray(marginal_eq.dual_value, dtype=float),
        prices=prices / scales,
        cone_dual=np.column_stack(
            [np.asarray(component, dtype=float) for component in cone_duals]
        ),
    )
    return _KlMinConeResult(raw_status=raw_status, problem=problem, conic=conic)


def _kl_min_kkt_certificate(
    face: _FaceSubgraph,
    budgets: FloatArray,
    tight_mask: BoolArray,
    conic: ConicSolution,
    kl_value: float,
    policy_slack: FloatArray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute conic primal/dual KKT residuals for direct trajectory-KL minimization."""
    mu, t, nu = conic.mu, conic.t, conic.nu
    flow_dual = conic.flow_dual
    marginal_dual = conic.marginal_dual
    prices = conic.prices
    cone_dual = conic.cone_dual.reshape(face.n_edges, 3)
    u, v, w = cone_dual.T

    states = face.state_indices
    prior = face.prior
    reference = nu[states] * prior
    cone_slack = budgets - np.asarray(face.clinical @ mu, dtype=float)
    stationarity = np.r_[
        face.flow.T @ flow_dual + marginal_dual[states] + face.clinical.T @ prices - v,
        1.0 + u,
        -marginal_dual - np.bincount(states, prior * w, minlength=face.n_states),
    ]
    dual_objective = -float(face.d0 @ flow_dual + budgets @ prices)
    ineq_mask = ~tight_mask
    price_violation = (
        float(max(0.0, -float(prices[ineq_mask].min()))) if ineq_mask.any() else 0.0
    )
    cone_budget_violation = float(
        max(
            float(np.max(np.abs(cone_slack[tight_mask]))) if tight_mask.any() else 0.0,
            float(np.max(np.maximum(0.0, -cone_slack[ineq_mask])))
            if ineq_mask.any()
            else 0.0,
        )
    )
    cone_comp = np.where(ineq_mask, prices * cone_slack, 0.0)
    policy_comp = np.where(ineq_mask, prices * policy_slack, 0.0)

    report: dict[str, Any] = dict(
        flow_residual=float(np.max(np.abs(face.flow @ mu - face.d0))),
        marginal_residual=float(
            np.max(np.abs(np.bincount(states, mu, minlength=face.n_states) - nu))
        ),
        cone_budget_slack=cone_slack,
        cone_budget_violation=cone_budget_violation,
        cone_budget_complementarity=cone_comp,
        primal_cone_violation=exp_violation(-t, mu, reference),
        price_violation=price_violation,
        dual_cone_violation=exp_violation(-v, -u, np.e * w),
        stationarity_residual=float(np.max(np.abs(stationarity))),
        max_edge_complementarity=float(np.max(np.abs(-t * u + mu * v + reference * w))),
        policy_budget_slack=policy_slack,
        policy_budget_complementarity=policy_comp,
        dual_objective=dual_objective,
        duality_gap=kl_value - dual_objective,
    )
    arrays: dict[str, np.ndarray] = dict(
        reachable_states=face.states_global.copy(),
        support_edges=np.flatnonzero(face.edges_global),
        cone_mu=mu,
        cone_t=t,
        cone_nu=nu,
        cone_dual=cone_dual,
        cone_flow_dual=flow_dual,
        cone_marginal_dual=marginal_dual,
        budget_multipliers=prices,
    )
    return report, arrays


def _verify_kl_min_bellman_dual(
    model: Model,
    face: _FaceSubgraph,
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
        face.clinical.T @ bellman_prices, dtype=float
    )
    face_model = Model(
        n=face.n_states,
        states=face.state_indices,
        actions=model.actions[face.edges_global],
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
    full_value[face.states_global] = dual.value
    full_policy = model.expert.copy()
    in_face_state = np.zeros(model.n, dtype=bool)
    in_face_state[face.states_global] = True
    full_policy[in_face_state[model.states]] = 0.0
    full_policy[face.edges_global] = dual.policy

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


def _kl_min_certificates_ok(
    kkt: dict[str, Any], bellman_gap: float, bellman_residual: float
) -> bool:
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


def _certify_kl_min_solution(
    model: Model,
    face: _FaceSubgraph,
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

    kkt, arrays = _kl_min_kkt_certificate(
        face, budgets, tight_mask, conic, kl_value, policy_slack
    )
    bellman_report, bellman_value, bellman_policy = _verify_kl_min_bellman_dual(
        model, face, budgets, tight_mask, policy, evaluation, kl_value, conic.prices
    )
    diagnostics.update(kkt=kkt, bellman=bellman_report)
    if (
        bellman_value is None
        or bellman_policy is None
        or not _kl_min_certificates_ok(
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


def _cone_diagnostics(result: _KlMinConeResult, method: str) -> dict[str, Any]:
    problem = result.problem
    stats = problem.solver_stats
    diagnostics: dict[str, Any] = dict(
        method=method,
        solver_status=result.raw_status,
        iterations=None if stats is None else stats.num_iters,
        setup_time_s=problem.compilation_time,
        solve_time_s=None if stats is None else stats.solve_time,
    )
    if result.conic is not None and np.isfinite(result.conic.prices).all():
        diagnostics["cone_prices"] = result.conic.prices.copy()
    return diagnostics


def _analytic_zero_min_kl(
    model: Model,
    support: FiniteKLSupport,
    budgets: FloatArray,
    expert: Evaluation,
) -> SolverResult:
    """Return exact zero-KL primal-dual certificate when safe clinician is feasible."""
    face = _full_support_face(model, support)
    conic = ConicSolution(
        mu=expert.edge_occupancy[support.edges].copy(),
        t=np.zeros(face.n_edges, dtype=float),
        nu=expert.state_occupancy[support.reachable].copy(),
        flow_dual=np.zeros(face.n_states, dtype=float),
        marginal_dual=-np.ones(face.n_states, dtype=float),
        prices=np.zeros(2, dtype=float),
        cone_dual=np.column_stack(
            [
                -np.ones(face.n_edges, dtype=float),
                -np.ones(face.n_edges, dtype=float),
                np.ones(face.n_edges, dtype=float),
            ]
        ),
    )
    diagnostics: dict[str, Any] = dict(
        method="zero_kl_feasible", solver_status="analytic"
    )
    result = _certify_kl_min_solution(
        model, face, budgets, np.zeros(2, dtype=bool), conic, diagnostics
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
    solved = _solve_kl_min_cone(face, budget_arr, tight_mask)
    diagnostics = _cone_diagnostics(solved, method="clarabel_min_kl")
    if solved.raw_status != cp.OPTIMAL or solved.conic is None:
        status = _CVXPY_STATUS_MAP.get(solved.raw_status, "failed")
        return SolverResult(
            status="inaccurate" if status == "infeasible" else status,
            diagnostics=diagnostics,
        )

    result = _certify_kl_min_solution(
        model, face, budget_arr, tight_mask, solved.conic, diagnostics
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
    lp = linprog(
        -model.r,
        A_eq=model.B,
        b_eq=model.d0,
        A_ub=clinical,
        b_ub=limits,
        method="highs-ds",
        options=lp_exact.HIGHS_OPTIONS,
    )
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

    mu_lp = lp.x
    prices = -lp.ineqlin.marginals
    value = -lp.eqlin.marginals
    # Read bound multipliers from the simplex basis. Reconstructing them by
    # subtraction can turn an exactly basic zero into a small positive number.
    rc = lp.lower.marginals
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
        status = _CVXPY_STATUS_MAP.get(support_lp.raw_status, "failed")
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

    included_local = face.edges_global[support.edges]
    excluded_by_rc = ~allowed_edges
    support_rc = reconstructed_rc[support.edges]
    excluded_rc = support_rc[excluded_by_rc]
    equations = np.vstack(
        (
            face.flow.toarray(),
            face.clinical[tight_mask].toarray() / scales[tight_mask, None],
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

    solved = _solve_kl_min_cone(face, budget_arr, tight_mask)
    diagnostics = _cone_diagnostics(solved, method="clarabel_lp_face_min_kl")
    diagnostics["face_certificate"] = face_certificate
    if solved.raw_status != cp.OPTIMAL or solved.conic is None:
        status = _CVXPY_STATUS_MAP.get(solved.raw_status, "failed")
        return SolverResult(
            status="inaccurate" if status == "infeasible" else status,
            diagnostics=diagnostics,
        )

    result = _certify_kl_min_solution(
        model,
        face,
        budget_arr,
        tight_mask,
        solved.conic,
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
