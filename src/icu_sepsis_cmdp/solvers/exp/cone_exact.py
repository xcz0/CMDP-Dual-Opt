"""Reference Clarabel exponential-cone solver and Slater strict-feasibility witness."""

from typing import Any

import numpy as np
from clarabel.clarabel import (
    DefaultSettings,
    DefaultSolver,
    ExponentialConeT,
    NonnegativeConeT,
    ZeroConeT,
)
from scipy import sparse
from scipy.special import rel_entr

from ..._types import ArrayLike, FloatArray
from ...core.evaluation import Evaluation, evaluate, recover_policy
from ...core.kl import FiniteKLSupport, finite_kl_subgraph
from ...core.model import Model
from .certificates import kkt_certificate, verify_bellman_dual
from .common import (
    REFERENCE_TOL,
    ConeLayout,
    ExpResult,
    policy_metrics,
    trajectory_budgets,
    within_reference_tol,
    zero_radius,
)

_CLARABEL_STATUS_MAP: dict[str, str] = {
    "PrimalInfeasible": "infeasible",
    "DualInfeasible": "unbounded",
    "AlmostSolved": "inaccurate",
    "AlmostPrimalInfeasible": "inaccurate",
    "AlmostDualInfeasible": "inaccurate",
    "InsufficientProgress": "inaccurate",
    "MaxIterations": "iteration_limit",
    "MaxTime": "time_limit",
}


def _clarabel_settings() -> DefaultSettings:
    settings = DefaultSettings()
    settings.verbose = False
    settings.direct_solve_method = "qdldl"
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-9
    return settings


def _cone_problem(
    model: Model,
    support: FiniteKLSupport,
    budgets: FloatArray,
    kl_budget: float,
    *,
    margin_scales: FloatArray | None = None,
) -> DefaultSolver:
    """Build the Clarabel conic LP/EXP program on the finite-KL support."""
    # Variables are (mu, t, nu) on reachable support, in per-episode units.
    n, m = support.n_states, support.n_edges
    states = support.state_indices
    edge_ids = np.arange(m)
    incidence = sparse.csc_matrix((np.ones(m), (states, edge_ids)), shape=(n, m))
    flow = sparse.hstack((support.flow, sparse.csc_matrix((n, m + n))))
    marginal = sparse.hstack((incidence, sparse.csc_matrix((n, m)), -sparse.eye(n)))
    clinical = sparse.hstack(
        (sparse.csc_matrix(model.C[:, support.edges]), sparse.csc_matrix((2, m + n)))
    )
    kl_row = sparse.hstack(
        (sparse.csc_matrix((1, m)), np.ones((1, m)), sparse.csc_matrix((1, n)))
    )
    # Clarabel uses b - A x in K. Each consecutive triple is (-t, mu, pi0 * nu).
    columns = np.column_stack((m + edge_ids, edge_ids, 2 * m + states))
    values = np.column_stack((np.ones(m), -np.ones(m), -support.prior))
    exp_rows = sparse.csc_matrix(
        (values.ravel(), (np.arange(3 * m), columns.ravel())), shape=(3 * m, 2 * m + n)
    )
    A = sparse.vstack((flow, marginal, clinical, kl_row, exp_rows), format="csc")
    b = np.r_[support.d0, np.zeros(n), budgets, kl_budget, np.zeros(3 * m)]
    q = np.r_[-model.r[support.edges], np.zeros(m + n)]
    if margin_scales is not None:
        # Phase I maximizes a free common margin; equalities and cone rows stay fixed.
        margin_column = np.r_[np.zeros(2 * n), margin_scales, np.zeros(3 * m)]
        A = sparse.hstack((A, margin_column[:, None]), format="csc")
        q = np.r_[np.zeros_like(q), -1.0]

    cones = [ZeroConeT(2 * n), NonnegativeConeT(3)]
    cones.extend(ExponentialConeT() for _ in range(m))
    return DefaultSolver(
        sparse.csc_matrix((len(q), len(q))), q, A, b, cones, _clarabel_settings()
    )


def _evaluate_slater_mixture(
    model: Model,
    support: FiniteKLSupport,
    phase_x: ArrayLike,
    budgets: FloatArray,
    kl_budget: float,
    scales: FloatArray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    mu = np.zeros(len(support.edges))
    mu[support.edges] = np.maximum(np.asarray(phase_x[: support.n_edges]), 0.0)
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
    phase = _cone_problem(
        model, support, budget_arr, kl_budget, margin_scales=scales
    ).solve()
    report: dict[str, Any] = {
        "status": "unverified",
        "solver_status": str(phase.status),
    }
    if str(phase.status) not in ("Solved", "AlmostSolved"):
        return report, {}
    margin = float(phase.x[-1])
    report["phase_margin"] = margin
    if margin <= REFERENCE_TOL:
        return report, {}

    details, arrays = _evaluate_slater_mixture(
        model, support, phase.x, budget_arr, kl_budget, scales
    )
    report.update(details)
    return report, arrays


def _zero_radius_exp_result(model: Model, limits: FloatArray) -> ExpResult:
    analytic = zero_radius(model, limits)
    return ExpResult(
        analytic.policy,
        analytic.edge_occupancy,
        None,
        [],
        analytic.status,
        dict(analytic.diagnostics, method="zero_kl", kkt=None, bellman=None),
    )


def _clarabel_diagnostics(solution: Any) -> tuple[str, dict[str, Any]]:
    raw_status = str(solution.status)
    diagnostics: dict[str, Any] = dict(
        solver_status=raw_status,
        iterations=solution.iterations,
        solve_time_s=solution.solve_time,
    )
    if np.isfinite([solution.r_prim, solution.r_dual]).all():
        diagnostics.update(
            solver_primal_residual=solution.r_prim,
            solver_dual_residual=solution.r_dual,
        )
    if raw_status in ("Solved", "AlmostSolved"):
        diagnostics.update(
            primal_objective=-solution.obj_val,
            dual_objective=-solution.obj_val_dual,
            solver_gap=abs(solution.obj_val - solution.obj_val_dual),
        )
    return raw_status, diagnostics


def _recover_and_check_primal(
    model: Model,
    support: FiniteKLSupport,
    budgets: FloatArray,
    kl_budget: float,
    solution_x: ArrayLike,
    diagnostics: dict[str, Any],
) -> tuple[FloatArray, Evaluation, bool]:
    mu = np.zeros(len(support.edges))
    mu[support.edges] = np.asarray(solution_x[: support.n_edges], dtype=float)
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

    support = finite_kl_subgraph(model)
    layout = ConeLayout.from_support(support)
    solution = _cone_problem(model, support, budget_arr, kl_budget).solve()
    raw_status, diagnostics = _clarabel_diagnostics(solution)
    if raw_status != "Solved":
        status = _CLARABEL_STATUS_MAP.get(raw_status, "failed")
        return ExpResult(None, None, None, [], status, diagnostics)

    prices = layout.prices(solution.z)
    diagnostics["cone_prices"] = prices
    policy, evaluation, primal_ok = _recover_and_check_primal(
        model, support, budget_arr, kl_budget, solution.x, diagnostics
    )
    if not primal_ok:
        return ExpResult(None, None, None, [], "inaccurate", diagnostics)

    kkt, arrays = kkt_certificate(
        model,
        support,
        layout,
        limits,
        solution.x,
        solution.z,
        evaluation,
        -diagnostics["budget_deviations"],
    )
    bellman_report, bellman_value, bellman_policy = verify_bellman_dual(
        model, limits, policy, evaluation, prices
    )
    if bellman_value is None or bellman_policy is None:
        diagnostics.update(kkt=kkt, bellman=bellman_report)
        return ExpResult(None, None, None, [], "inaccurate", diagnostics)

    diagnostics.update(kkt=kkt, bellman=bellman_report)
    certificate_errors = [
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
        abs(bellman_report["duality_gap"]),
    ]
    if not within_reference_tol(certificate_errors):
        return ExpResult(None, None, None, [], "inaccurate", diagnostics)

    arrays.update(bellman_value=bellman_value, bellman_policy=bellman_policy)
    return ExpResult(
        policy,
        evaluation.edge_occupancy,
        prices,
        [],
        "optimal",
        diagnostics,
        certificate_arrays=arrays,
    )
