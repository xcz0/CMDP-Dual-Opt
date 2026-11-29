"""Reference occupancy LP and optional independent Bellman-inequality dual LP."""
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ..mdp_ops import recover_policy
from .common import SolverResult, budget_vector, trace_row


def solve(model, budgets=None, *, verify_dual=True):
    """Solve the budgeted CMDP. Passing None maximizes reward without budgets."""
    start = perf_counter()
    if budgets is not None:
        budgets = budget_vector(budgets)
    C = sparse.csr_matrix(model.C) if budgets is not None else None
    options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    setup_s = perf_counter() - start
    tick = perf_counter()
    primal = linprog(-model.r, A_eq=model.B, b_eq=model.d0,
                     A_ub=C, b_ub=budgets, method="highs-ds", options=options)
    primal_s = perf_counter() - tick
    if not primal.success:
        status = {1: "iteration_limit", 2: "infeasible", 3: "unbounded"}.get(primal.status, "failed")
        return SolverResult(None, None, None, [], status, {"message": primal.message})
    mu = np.maximum(primal.x, 0.)
    V = -primal.eqlin.marginals
    prices = -primal.ineqlin.marginals if budgets is not None else np.zeros(2)
    costs = model.C @ mu
    reward = float(model.r @ mu)
    dual_objective = float(model.d0 @ V)
    dual_slack = model.B.T @ V - model.r
    cs_budget = 0.
    violation = 0.
    if budgets is not None:
        dual_objective += float(budgets @ prices)
        dual_slack += model.C.T @ prices
        cs_budget = np.max(np.abs(prices * (budgets - costs)))
        violation = np.max(np.maximum(costs - budgets, 0))
    supports = np.bincount(model.states[mu > 1e-9], minlength=model.n)
    diagnostics = dict(primal_iterations=int(primal.nit), primal_objective=reward,
                       dual_objective=dual_objective,
                       duality_gap=dual_objective - reward,
                       flow_residual=float(np.max(np.abs(model.B @ mu - model.d0))),
                       budget_violation=float(violation),
                       dual_violation=float(max(0., -dual_slack.min(), -prices.min())),
                       complementarity=float(max(cs_budget, np.max(np.abs(mu * dual_slack)))),
                       extra_actions=int(np.maximum(0, supports - 1).sum()),
                       randomized_states=int(np.count_nonzero(supports > 1)))
    dual_setup_s = dual_s = 0.
    if verify_dual:
        tick = perf_counter()
        constraints = -model.B.T
        objective = model.d0
        bounds = [(None, None)] * model.n
        if budgets is not None:
            constraints = sparse.hstack((constraints, -C.T), format="csr")
            objective = np.r_[objective, budgets]
            bounds += [(0, None)] * 2
        dual_setup_s = perf_counter() - tick
        tick = perf_counter()
        dual = linprog(objective, A_ub=constraints, b_ub=-model.r,
                       bounds=bounds, method="highs", options=options)
        dual_s = perf_counter() - tick
        if not dual.success:
            raise RuntimeError(f"Independent dual failed: {dual.message}")
        diagnostics["explicit_dual_objective"] = float(dual.fun)
        diagnostics["explicit_duality_gap"] = float(dual.fun - reward)
    row = trace_row(0, start, np.r_[reward, costs], prices, budgets)
    policy = recover_policy(model, mu)
    elapsed = perf_counter() - start
    diagnostics.update(primal_setup_s=setup_s, primal_highs_s=primal_s,
                       dual_setup_s=dual_setup_s, dual_highs_s=dual_s)
    row.update(evaluations=0, init_s=setup_s, core_s=primal_s,
               diagnostic_s=elapsed-setup_s-primal_s, elapsed=elapsed)
    return SolverResult(policy, mu, prices, [row], "optimal", diagnostics,
                        dual_values=V)
