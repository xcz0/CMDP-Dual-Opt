"""Declarative CVXPY occupancy LP and independent Bellman-inequality dual LP."""

from collections.abc import Mapping
from time import perf_counter
from typing import Any

import cvxpy as cp
import numpy as np
from scipy import sparse

from ..._types import ArrayLike, FloatArray
from ...core import Model, policy_structure, recover_policy
from ..base import (
    Checkpoint,
    iterate_metrics,
    PolicySolution,
    SolverResult,
    budget_vector,
)

HIGHS_OPTIONS: dict[str, float] = {
    "primal_feasibility_tolerance": 1e-9,
    "dual_feasibility_tolerance": 1e-9,
}

_CVXPY_LP_STATUS_MAP: dict[str, str] = {
    cp.INFEASIBLE: "infeasible",
    cp.INFEASIBLE_INACCURATE: "infeasible",
    cp.UNBOUNDED: "unbounded",
    cp.UNBOUNDED_INACCURATE: "unbounded",
    cp.USER_LIMIT: "iteration_limit",
    cp.OPTIMAL_INACCURATE: "inaccurate",
}


def _constraint_rows(
    model: Model,
    budgets: FloatArray | None,
    action_caps: Mapping[tuple[int, int], float],
) -> tuple[sparse.csr_matrix | None, FloatArray | None]:
    blocks: list[FloatArray] = []
    limits: list[float] = []
    if budgets is not None:
        blocks.append(model.C)
        limits.extend(budgets)
    if action_caps:
        cap_rows: list[FloatArray] = []
        for (state, action), probability in action_caps.items():
            state_edges = model.states == state
            edge = state_edges & (model.actions == action)
            if not edge.any() or not 0 <= probability <= 1:
                raise ValueError(f"Invalid action cap {(state, action, probability)}")
            cap_rows.append(edge.astype(float) - probability * state_edges)
            limits.append(0.0)
        blocks.append(np.vstack(cap_rows))
    if not blocks:
        return None, None
    matrix = blocks[0] if len(blocks) == 1 else np.vstack(blocks)
    return sparse.csr_matrix(matrix), np.asarray(limits, dtype=float)


def _kkt_diagnostics(
    model: Model,
    matrix: sparse.csr_matrix | None,
    limits: FloatArray | None,
    mu: FloatArray,
    flow_dual: FloatArray,
    prices: FloatArray,
    reward: float,
) -> dict[str, Any]:
    dual_objective = float(model.d0 @ flow_dual)
    dual_slack = model.B.T @ flow_dual - model.r
    cs_budget = 0.0
    violation = 0.0
    if matrix is not None and limits is not None:
        slack = limits - matrix @ mu
        dual_objective += float(limits @ prices)
        dual_slack += matrix.T @ prices
        cs_budget = float(np.max(np.abs(prices * slack)))
        violation = float(np.max(np.maximum(-slack, 0.0)))
    structure = policy_structure(model, mu)
    return dict(
        primal_objective=reward,
        dual_objective=dual_objective,
        duality_gap=dual_objective - reward,
        flow_residual=float(np.max(np.abs(model.B @ mu - model.d0))),
        budget_violation=violation,
        dual_violation=float(max(0.0, -dual_slack.min(), -prices.min(initial=0.0))),
        complementarity=float(max(cs_budget, np.max(np.abs(mu * dual_slack)))),
        extra_actions=structure["extra_actions"],
        randomized_states=structure["randomized_states"],
    )


def _solve_cvxpy_lp(problem: cp.Problem, *, method: str) -> tuple[str, float, float]:
    """Solve an LP via CVXPY's SciPy/HiGHS interface and split compile vs core time."""
    tick = perf_counter()
    try:
        problem.solve(
            solver=cp.SCIPY,
            scipy_options={"method": method, **HIGHS_OPTIONS},
        )
        raw_status = str(problem.status)
    except cp.SolverError:
        raw_status = cp.SOLVER_ERROR
    wall_s = perf_counter() - tick
    compile_s = float(problem.compilation_time or 0.0)
    stats = problem.solver_stats
    core_s = (
        float(stats.solve_time)
        if stats is not None and stats.solve_time is not None
        else max(0.0, wall_s - compile_s)
    )
    return raw_status, max(0.0, wall_s - core_s), core_s


def _solve_independent_dual(
    model: Model, C: sparse.csr_matrix | None, budgets: FloatArray | None
) -> tuple[float, float, float]:
    tick = perf_counter()
    flow_dual = cp.Variable(model.n)
    dual_lhs = cp.matmul(model.B.T, flow_dual)
    dual_obj = model.d0 @ flow_dual
    if C is not None and budgets is not None:
        prices = cp.Variable(len(budgets), nonneg=True)
        dual_lhs = dual_lhs + cp.matmul(C.T, prices)
        dual_obj = dual_obj + budgets @ prices
    problem = cp.Problem(cp.Minimize(dual_obj), [dual_lhs >= model.r])
    build_s = perf_counter() - tick
    status, compile_s, dual_s = _solve_cvxpy_lp(problem, method="highs")
    if status != cp.OPTIMAL or problem.value is None:
        raise RuntimeError(f"Independent dual failed: {status}")
    value = float(np.asarray(problem.value, dtype=float).item())
    return value, build_s + compile_s, dual_s


def solve(
    model: Model,
    budgets: ArrayLike | None = None,
    *,
    verify_dual: bool = True,
    action_caps: Mapping[tuple[int, int], float] | None = None,
) -> SolverResult:
    """Maximize reward with optional clinical budgets and visited-state action caps.

    action_caps maps (state, action) to a conditional probability upper bound.
    At zero visits its occupancy inequality is vacuous.
    """
    start = perf_counter()
    budget_arr = budget_vector(budgets) if budgets is not None else None
    caps = {} if action_caps is None else action_caps
    C, limits = _constraint_rows(model, budget_arr, caps)
    mu_var = cp.Variable(len(model.r), nonneg=True)
    flow_eq = cp.matmul(model.B, mu_var) == model.d0
    constraints: list[cp.Constraint] = [flow_eq]
    budget_ub = (
        cp.matmul(C, mu_var) <= limits
        if (C is not None and limits is not None)
        else None
    )
    if budget_ub is not None:
        constraints.append(budget_ub)
    problem = cp.Problem(cp.Maximize(model.r @ mu_var), constraints)
    build_s = perf_counter() - start
    raw_status, compile_s, primal_s = _solve_cvxpy_lp(problem, method="highs-ds")
    setup_s = build_s + compile_s
    if (
        raw_status != cp.OPTIMAL
        or mu_var.value is None
        or flow_eq.dual_value is None
        or (budget_ub is not None and budget_ub.dual_value is None)
    ):
        status = _CVXPY_LP_STATUS_MAP.get(raw_status, "failed")
        return SolverResult(status=status, diagnostics={"solver_status": raw_status})

    mu = np.maximum(np.asarray(mu_var.value, dtype=float), 0.0)
    flow_dual = np.asarray(flow_eq.dual_value, dtype=float)
    prices = (
        np.asarray(budget_ub.dual_value, dtype=float)
        if budget_ub is not None
        else np.empty(0, dtype=float)
    )
    budget_multipliers = prices[:2] if budget_arr is not None else np.zeros(2)
    costs = model.C @ mu
    reward = float(model.r @ mu)
    diagnostics = _kkt_diagnostics(model, C, limits, mu, flow_dual, prices, reward)
    stats = problem.solver_stats
    diagnostics["primal_iterations"] = (
        0 if stats is None or stats.num_iters is None else int(stats.num_iters)
    )
    dual_setup_s = dual_s = 0.0
    if verify_dual:
        objective, dual_setup_s, dual_s = _solve_independent_dual(model, C, limits)
        diagnostics.update(
            explicit_dual_objective=objective, explicit_duality_gap=objective - reward
        )

    policy = recover_policy(model, mu)
    elapsed = perf_counter() - start
    diagnostics.update(
        primal_setup_s=setup_s,
        primal_highs_s=primal_s,
        dual_setup_s=dual_setup_s,
        dual_highs_s=dual_s,
    )
    checkpoint = Checkpoint(
        iteration=0,
        updates=0,
        evaluations=0,
        prices=budget_multipliers,
        timing=dict(
            init_s=setup_s,
            core_s=primal_s,
            diagnostic_s=elapsed - setup_s - primal_s,
            elapsed_s=elapsed,
        ),
        variants={"last": iterate_metrics(np.r_[reward, costs])},
        solutions={"last": PolicySolution(policy, mu)},
    )
    return SolverResult.from_trace(
        "optimal", [checkpoint], diagnostics, flow_dual=flow_dual
    )
