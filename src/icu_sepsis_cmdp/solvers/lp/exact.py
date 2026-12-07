"""Reference occupancy LP and optional independent Bellman-inequality dual LP."""

from collections.abc import Mapping
from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ..._types import ArrayLike, FloatArray
from ...core import Model, policy_structure, recover_policy
from ..base import (
    Checkpoint,
    IterateMetrics,
    PolicySolution,
    SolverResult,
    Timing,
    budget_vector,
)

HIGHS_OPTIONS: dict[str, float] = {
    "primal_feasibility_tolerance": 1e-9,
    "dual_feasibility_tolerance": 1e-9,
}

_HIGHS_STATUS_MAP: dict[int, str] = {
    1: "iteration_limit",
    2: "infeasible",
    3: "unbounded",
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


def _solve_independent_dual(
    model: Model, C: sparse.csr_matrix | None, budgets: FloatArray | None
) -> tuple[float, float, float]:
    tick = perf_counter()
    constraints = -model.B.T
    objective = model.d0
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * model.n
    if C is not None and budgets is not None:
        constraints = sparse.hstack((constraints, -C.T), format="csr")
        objective = np.r_[objective, budgets]
        bounds += [(0.0, None)] * len(budgets)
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
    setup_s = perf_counter() - start
    tick = perf_counter()
    primal = linprog(
        -model.r,
        A_eq=model.B,
        b_eq=model.d0,
        A_ub=C,
        b_ub=limits,
        method="highs-ds",
        options=HIGHS_OPTIONS,
    )
    primal_s = perf_counter() - tick
    if not primal.success:
        status = _HIGHS_STATUS_MAP.get(primal.status, "failed")
        return SolverResult(status=status, diagnostics={"message": primal.message})

    mu = np.maximum(primal.x, 0.0)
    flow_dual = -np.asarray(primal.eqlin.marginals, dtype=float)
    prices = -np.asarray(primal.ineqlin.marginals, dtype=float)
    budget_multipliers = prices[:2] if budget_arr is not None else np.zeros(2)
    costs = model.C @ mu
    reward = float(model.r @ mu)
    diagnostics = _kkt_diagnostics(model, C, limits, mu, flow_dual, prices, reward)
    diagnostics["primal_iterations"] = int(primal.nit)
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
        timing=Timing(setup_s, primal_s, elapsed - setup_s - primal_s, elapsed),
        variants={"last": IterateMetrics(np.r_[reward, costs])},
        solutions={"last": PolicySolution(policy, mu)},
    )
    return SolverResult.from_trace(
        "optimal", [checkpoint], diagnostics, flow_dual=flow_dual
    )
