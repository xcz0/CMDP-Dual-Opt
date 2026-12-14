"""HiGHS occupancy LP and independent Bellman-inequality dual LP."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import OptimizeResult, linprog

from ..._types import ArrayLike, FloatArray
from ...core import Model, policy_structure, recover_policy
from ..base import (
    REFERENCE_TOL,
    Checkpoint,
    PolicySolution,
    SolverResult,
    budget_vector,
    iterate_metrics,
)

HIGHS_OPTIONS = {
    "primal_feasibility_tolerance": 1e-9,
    "dual_feasibility_tolerance": 1e-9,
}


def _constraint_rows(
    model: Model,
    budgets: ArrayLike | None,
    action_caps: Mapping[tuple[int, int], float],
) -> tuple[sparse.csr_matrix, FloatArray]:
    limits = budget_vector(budgets) if budgets is not None else np.empty(0)
    rows = list(model.costs) if budgets is not None else []
    for (state, action), probability in action_caps.items():
        state_edges = model.edge_states == state
        edge = state_edges & (model.edge_actions == action)
        if not edge.any() or not 0 <= probability <= 1:
            raise ValueError(f"Invalid action cap {(state, action, probability)}")
        rows.append(edge.astype(float) - probability * state_edges)
    matrix = sparse.csr_matrix(rows) if rows else sparse.csr_matrix((0, model.n_edges))
    return matrix, np.r_[limits, np.zeros(len(action_caps))]


def solve_occupancy_lp(
    model: Model, matrix: sparse.csr_matrix | FloatArray, limits: FloatArray
) -> OptimizeResult:
    """Maximize reward over nonnegative flows with matrix @ mu <= limits."""
    return linprog(
        -model.reward,
        A_eq=model.flow,
        b_eq=model.initial_distribution,
        A_ub=matrix,
        b_ub=limits,
        method="highs-ds",
        options=HIGHS_OPTIONS,
    )


@dataclass(frozen=True)
class OccupancyVariables:
    """HiGHS solution in maximization conventions, before any clipping."""

    mass: FloatArray
    flow_dual: FloatArray
    prices: FloatArray
    reduced_costs: FloatArray


def occupancy_variables(result: OptimizeResult) -> OccupancyVariables:
    """Return mass, flow values, inequality prices and simplex reduced costs."""
    # HiGHS differentiates min(-reward). Lower-bound marginals already have
    # the reduced-cost sign and retain exact zeros for basic variables.
    return OccupancyVariables(
        mass=result.x,
        flow_dual=-result.eqlin.marginals,
        prices=-result.ineqlin.marginals,
        reduced_costs=result.lower.marginals,
    )


def occupancy_residuals(
    model: Model,
    matrix: sparse.csr_matrix | FloatArray,
    limits: FloatArray,
    variables: OccupancyVariables,
) -> tuple[dict[str, float], FloatArray]:
    """Check primal/dual feasibility, complementarity and simplex reduced costs."""
    mu, value = variables.mass, variables.flow_dual
    prices, rc = variables.prices, variables.reduced_costs
    slack = limits - matrix @ mu
    dual_slack = model.flow.T @ value + matrix.T @ prices - model.reward
    residuals = dict(
        flow_residual=float(
            np.max(np.abs(model.flow @ mu - model.initial_distribution))
        ),
        budget_violation=float(-slack.min(initial=0.0)),
        dual_violation=float(
            -min(0.0, dual_slack.min(), prices.min(initial=0.0), rc.min())
        ),
        reduced_cost_residual=float(np.max(np.abs(dual_slack - rc))),
        complementarity=float(np.max(np.abs(np.r_[mu * dual_slack, prices * slack]))),
        duality_gap=float(
            model.initial_distribution @ value + limits @ prices - model.reward @ mu
        ),
    )
    return residuals, dual_slack


def _solve_independent_dual(
    model: Model, matrix: sparse.csr_matrix, limits: FloatArray
) -> tuple[float, float, float]:
    """Minimize d0 @ V + limits @ prices with free V and nonnegative prices."""
    start = perf_counter()
    objective = np.r_[model.initial_distribution, limits]
    lhs = -sparse.hstack([model.flow.T, matrix.T], format="csc")
    bounds = [(None, None)] * model.n_states + [(0, None)] * limits.size
    tick = perf_counter()
    result = linprog(
        objective,
        A_ub=lhs,
        b_ub=-model.reward,
        bounds=bounds,
        method="highs-ds",
        options=HIGHS_OPTIONS,
    )
    elapsed = perf_counter() - tick
    if not result.success:
        raise RuntimeError(f"Independent dual failed: {result.message}")
    return float(result.fun), tick - start, elapsed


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
    matrix, limits = _constraint_rows(model, budgets, action_caps or {})
    tick = perf_counter()
    result = solve_occupancy_lp(model, matrix, limits)
    primal_s = perf_counter() - tick
    setup_s = tick - start
    if not result.success:
        status = {
            1: "iteration_limit",
            2: "infeasible",
            3: "unbounded",
            4: "inaccurate",
        }[result.status]
        return SolverResult(
            status=status,
            diagnostics=dict(solver_status=status, message=result.message),
        )

    variables = occupancy_variables(result)
    mass, value, prices = variables.mass, variables.flow_dual, variables.prices
    mu = np.maximum(mass, 0.0)
    reward = float(model.reward @ mu)
    dual_objective = float(model.initial_distribution @ value + limits @ prices)
    residuals, _ = occupancy_residuals(
        model, matrix, limits, replace(variables, mass=mu)
    )
    residuals["negative_mass"] = float(-mass.min(initial=0.0))
    dual_setup_s = dual_s = 0.0
    diagnostics = dict(
        primal_objective=reward,
        dual_objective=dual_objective,
        primal_iterations=int(result.nit),
        primal_setup_s=setup_s,
        primal_highs_s=primal_s,
    )
    if verify_dual:
        objective, dual_setup_s, dual_s = _solve_independent_dual(model, matrix, limits)
        diagnostics["explicit_dual_objective"] = objective
        residuals["explicit_duality_gap"] = objective - reward
    diagnostics.update(dual_setup_s=dual_setup_s, dual_highs_s=dual_s, **residuals)
    if not np.all(np.abs(list(residuals.values())) <= REFERENCE_TOL):
        return SolverResult(status="inaccurate", diagnostics=diagnostics)

    structure = policy_structure(model, mu)
    diagnostics.update(
        extra_actions=structure["extra_actions"],
        randomized_states=structure["randomized_states"],
    )
    policy = recover_policy(model, mu)
    costs = model.costs @ mu
    elapsed = perf_counter() - start
    checkpoint = Checkpoint(
        iteration=0,
        updates=0,
        evaluations=0,
        prices=prices[:2] if budgets is not None else np.zeros(2),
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
        "optimal", [checkpoint], diagnostics, flow_dual=value
    )
