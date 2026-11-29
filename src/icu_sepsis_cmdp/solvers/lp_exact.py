"""Reference occupancy LP and optional independent Bellman-inequality dual LP."""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ..mdp_ops import recover_policy
from .common import SolverResult, budget_vector, trace_row


HIGHS_OPTIONS = {
    "primal_feasibility_tolerance": 1e-9,
    "dual_feasibility_tolerance": 1e-9,
}


def _kkt_diagnostics(model, budgets, mu, flow_dual, budget_multipliers, costs, reward):
    dual_objective = float(model.d0 @ flow_dual)
    dual_slack = model.B.T @ flow_dual - model.r
    cs_budget = 0.0
    violation = 0.0
    if budgets is not None:
        dual_objective += float(budgets @ budget_multipliers)
        dual_slack += model.C.T @ budget_multipliers
        cs_budget = np.max(np.abs(budget_multipliers * (budgets - costs)))
        violation = np.max(np.maximum(costs - budgets, 0))
    supports = np.bincount(model.states[mu > 1e-9], minlength=model.n)
    return dict(
        primal_objective=reward,
        dual_objective=dual_objective,
        duality_gap=dual_objective - reward,
        flow_residual=float(np.max(np.abs(model.B @ mu - model.d0))),
        budget_violation=float(violation),
        dual_violation=float(max(0.0, -dual_slack.min(), -budget_multipliers.min())),
        complementarity=float(max(cs_budget, np.max(np.abs(mu * dual_slack)))),
        extra_actions=int(np.maximum(0, supports - 1).sum()),
        randomized_states=int(np.count_nonzero(supports > 1)),
    )


def _solve_independent_dual(model, C, budgets):
    tick = perf_counter()
    constraints = -model.B.T
    objective = model.d0
    bounds = [(None, None)] * model.n
    if C is not None:
        constraints = sparse.hstack((constraints, -C.T), format="csr")
        objective = np.r_[objective, budgets]
        bounds += [(0, None)] * 2
    dual_setup_s = perf_counter() - tick
    tick = perf_counter()
    dual = linprog(
        objective,
        A_ub=constraints,
        b_ub=-model.r,
        bounds=bounds,
        method="highs",
        options=HIGHS_OPTIONS,
    )
    dual_s = perf_counter() - tick
    if not dual.success:
        raise RuntimeError(f"Independent dual failed: {dual.message}")
    return float(dual.fun), dual_setup_s, dual_s


def solve(model, budgets=None, *, verify_dual=True):
    """Solve the budgeted CMDP. Passing None maximizes reward without budgets."""
    start = perf_counter()
    if budgets is not None:
        budgets = budget_vector(budgets)
    C = sparse.csr_matrix(model.C) if budgets is not None else None
    setup_s = perf_counter() - start
    tick = perf_counter()
    primal = linprog(
        -model.r,
        A_eq=model.B,
        b_eq=model.d0,
        A_ub=C,
        b_ub=budgets,
        method="highs-ds",
        options=HIGHS_OPTIONS,
    )
    primal_s = perf_counter() - tick
    if not primal.success:
        status = {1: "iteration_limit", 2: "infeasible", 3: "unbounded"}.get(
            primal.status, "failed"
        )
        return SolverResult(None, None, None, [], status, {"message": primal.message})
    mu = np.maximum(primal.x, 0.0)
    flow_dual = -primal.eqlin.marginals
    budget_multipliers = (
        -primal.ineqlin.marginals if budgets is not None else np.zeros(2)
    )
    costs = model.C @ mu
    reward = float(model.r @ mu)
    diagnostics = _kkt_diagnostics(
        model, budgets, mu, flow_dual, budget_multipliers, costs, reward
    )
    diagnostics["primal_iterations"] = int(primal.nit)
    dual_setup_s = dual_s = 0.0
    if verify_dual:
        objective, dual_setup_s, dual_s = _solve_independent_dual(model, C, budgets)
        diagnostics.update(
            explicit_dual_objective=objective, explicit_duality_gap=objective - reward
        )
    row = trace_row(0, start, np.r_[reward, costs], budget_multipliers, budgets)
    policy = recover_policy(model, mu)
    elapsed = perf_counter() - start
    diagnostics.update(
        primal_setup_s=setup_s,
        primal_highs_s=primal_s,
        dual_setup_s=dual_setup_s,
        dual_highs_s=dual_s,
    )
    row.update(
        evaluations=0,
        init_s=setup_s,
        core_s=primal_s,
        diagnostic_s=elapsed - setup_s - primal_s,
        elapsed=elapsed,
    )
    return SolverResult(
        policy,
        mu,
        budget_multipliers,
        [row],
        "optimal",
        diagnostics,
        flow_dual=flow_dual,
    )
