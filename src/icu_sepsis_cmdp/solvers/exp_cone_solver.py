"""Reference occupancy solver with clinical budgets and a trajectory KL bound."""

from clarabel.clarabel import (
    DefaultSettings,
    DefaultSolver,
    ExponentialConeT,
    NonnegativeConeT,
    ZeroConeT,
)
import numpy as np
from scipy import sparse

from ..mdp_ops import evaluate, recover_policy, trajectory_kl
from .common import SolverResult, budget_vector


REFERENCE_TOL = 1e-8


def _reachable_support(model):
    """Finite path KL permits only trajectories supported by the clinician."""
    reachable = model.d0 > 0
    transition = model.edge_transition.astype(bool).T
    while True:
        edges = reachable[model.states] & (model.expert > 0)
        expanded = reachable | (transition @ edges)
        if np.array_equal(reachable, expanded):
            return reachable, edges
        reachable = expanded


def _cone_problem(model, budgets, kl_budget, reachable, edges):
    # Variables are (mu, t, nu) on reachable support, in per-episode units.
    n, m = np.count_nonzero(reachable), np.count_nonzero(edges)
    states = (reachable.cumsum() - 1)[model.states[edges]]
    edge_ids = np.arange(m)
    incidence = sparse.csc_matrix((np.ones(m), (states, edge_ids)), shape=(n, m))
    flow = sparse.hstack((model.B[reachable][:, edges], sparse.csc_matrix((n, m + n))))
    marginal = sparse.hstack((incidence, sparse.csc_matrix((n, m)), -sparse.eye(n)))
    clinical = sparse.hstack(
        (sparse.csc_matrix(model.C[:, edges]), sparse.csc_matrix((2, m + n)))
    )
    kl_row = sparse.hstack(
        (sparse.csc_matrix((1, m)), np.ones((1, m)), sparse.csc_matrix((1, n)))
    )
    # Clarabel uses b - A x in K. Each consecutive triple is (-t, mu, pi0 * nu).
    columns = np.column_stack((m + edge_ids, edge_ids, 2 * m + states))
    values = np.column_stack((np.ones(m), -np.ones(m), -model.expert[edges]))
    exp_rows = sparse.csc_matrix(
        (values.ravel(), (np.arange(3 * m), columns.ravel())), shape=(3 * m, 2 * m + n)
    )
    A = sparse.vstack((flow, marginal, clinical, kl_row, exp_rows), format="csc")
    b = np.r_[model.d0[reachable], np.zeros(n), budgets, kl_budget, np.zeros(3 * m)]
    q = np.r_[-model.r[edges], np.zeros(m + n)]
    cones = [ZeroConeT(2 * n), NonnegativeConeT(3)]
    cones.extend(ExponentialConeT() for _ in range(m))
    settings = DefaultSettings()
    settings.verbose = False
    settings.direct_solve_method = "qdldl"
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-9
    return DefaultSolver(sparse.csc_matrix((len(q), len(q))), q, A, b, cones, settings)


def policy_metrics(model, evaluation, budgets, kl_budget):
    """Evaluate all three budgets in their original units for one policy."""
    kl = trajectory_kl(model, evaluation.edge_occupancy)
    deviations = np.r_[evaluation.cost_returns - budgets, kl - kl_budget]
    return dict(
        reward=evaluation.reward_return,
        clinical_costs=evaluation.cost_returns,
        trajectory_kl=kl,
        budget_deviations=deviations,
        budget_violation=float(np.maximum(0, deviations).max()),
        policy_flow_residual=float(
            np.max(np.abs(model.B @ evaluation.edge_occupancy - model.d0))
        ),
    )


def solve(model, budgets, *, kl_budget):
    """Maximize survival under SOFA, dose and path KL budgets (in this order)."""
    budgets = budget_vector(budgets)
    if model.gamma != 1:
        raise ValueError("trajectory KL requires gamma=1")
    if not np.isfinite(kl_budget) or kl_budget < 0:
        raise ValueError("kl_budget must be finite and nonnegative")
    diagnostics: dict
    if kl_budget == 0:
        evaluation = evaluate(model, model.expert)
        diagnostics = dict(
            method="zero_kl", **policy_metrics(model, evaluation, budgets, kl_budget)
        )
        if diagnostics["budget_violation"] > REFERENCE_TOL:
            return SolverResult(None, None, None, [], "infeasible", diagnostics)
        return SolverResult(
            model.expert.copy(),
            evaluation.edge_occupancy,
            None,
            [],
            "optimal",
            diagnostics,
        )

    reachable, edges = _reachable_support(model)
    n = int(reachable.sum())
    solution = _cone_problem(model, budgets, kl_budget, reachable, edges).solve()
    raw_status = str(solution.status)
    diagnostics = dict(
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
    if raw_status != "Solved":
        status = {
            "PrimalInfeasible": "infeasible",
            "DualInfeasible": "unbounded",
            "AlmostSolved": "inaccurate",
            "AlmostPrimalInfeasible": "inaccurate",
            "AlmostDualInfeasible": "inaccurate",
            "InsufficientProgress": "inaccurate",
            "MaxIterations": "iteration_limit",
            "MaxTime": "time_limit",
        }.get(raw_status, "failed")
        return SolverResult(None, None, None, [], status, diagnostics)

    mu = np.zeros(len(edges))
    mu[edges] = np.asarray(solution.x[: np.count_nonzero(edges)])
    negative_mass = max(0.0, -float(mu.min()))
    flow_residual = float(np.max(np.abs(model.B @ mu - model.d0)))
    policy = recover_policy(model, np.maximum(mu, 0))
    evaluation = evaluate(model, policy)
    diagnostics.update(policy_metrics(model, evaluation, budgets, kl_budget))
    diagnostics.update(
        flow_residual=flow_residual,
        negative_mass=negative_mass,
        duality_gap=diagnostics["dual_objective"] - evaluation.reward_return,
    )
    errors = [
        negative_mass,
        flow_residual,
        diagnostics["policy_flow_residual"],
        diagnostics["budget_violation"],
        diagnostics["solver_gap"],
        abs(diagnostics["duality_gap"]),
    ]
    if not np.isfinite(errors).all() or max(errors) > REFERENCE_TOL:
        return SolverResult(None, None, None, [], "inaccurate", diagnostics)
    prices = np.asarray(solution.z[2 * n : 2 * n + 3])
    return SolverResult(
        policy, evaluation.edge_occupancy, prices, [], "optimal", diagnostics
    )
