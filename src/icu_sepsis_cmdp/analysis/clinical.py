"""Clinical baselines and LP reference verification."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .._types import ArrayLike, FloatArray
from ..core import (
    Evaluation,
    Model,
    evaluate,
    fixed_price_dual,
    policy_structure,
    uniform_policy,
    visit_weighted_kl,
)
from ..solvers import (
    FEASIBILITY_TOL,
    PolicySolution,
    SolverResult,
)
from ..solvers import lp as lp_solvers
from .traces import window_summary


def clinical_baselines(
    model: Model, *, raw_metrics: FloatArray | None = None
) -> pd.DataFrame:
    """Evaluate raw/safe clinician, safe uniform, and unconstrained LP baselines."""
    unconstrained = lp_solvers.solve_exact(model, budgets=None, verify_dual=False)
    if unconstrained.status != "optimal" or "last" not in unconstrained.solutions:
        raise RuntimeError(f"Unconstrained LP failed: {unconstrained.diagnostics}")
    values = {}
    if raw_metrics is not None:
        values["Raw expert"] = raw_metrics
    values["Safe expert"] = evaluate(model, model.reference_policy).returns
    values["Safe uniform"] = evaluate(model, uniform_policy(model)).returns
    values["Reward optimum"] = evaluate(
        model, unconstrained.last_solution.policy
    ).returns
    return (
        pd.DataFrame.from_dict(
            values, orient="index", columns=["reward", "cost1", "cost2"]
        )
        .rename_axis("name")
        .reset_index()
    )


def solve_lp_budget_point(model: Model, budgets: ArrayLike) -> dict[str, Any]:
    """Solve one two-budget LP point for feasibility probes and Pareto scans."""
    budget_arr = np.asarray(budgets, dtype=float)
    result = lp_solvers.solve_exact(model, budget_arr, verify_dual=False)
    row: dict[str, Any] = dict(
        d1=float(budget_arr[0]), d2=float(budget_arr[1]), status=result.status
    )
    if result.status == "optimal":
        assert result.budget_multipliers is not None
        row.update(
            reward=float(model.reward @ result.last_solution.edge_occupancy),
            lambda1=float(result.budget_multipliers[0]),
            lambda2=float(result.budget_multipliers[1]),
        )
    elif result.status != "infeasible":
        raise RuntimeError(f"LP budget point failed: {result.diagnostics}")
    return row


def lp_policy_metrics(
    model: Model,
    policy: ArrayLike,
    evaluated: Evaluation,
    ref: PolicySolution,
    budgets: ArrayLike,
) -> dict[str, Any]:
    """Compare a candidate policy against an optimal LP reference solution."""
    budget_arr = np.asarray(budgets, dtype=float)
    structure = policy_structure(model, evaluated.edge_occupancy)
    kl = visit_weighted_kl(model, ref.edge_occupancy, ref.policy, policy)
    j, c1, c2 = evaluated.returns
    return dict(
        reward=float(j),
        cost1=float(c1),
        cost2=float(c2),
        violation1=float(c1 - budget_arr[0]),
        violation2=float(c2 - budget_arr[1]),
        abs_reward_error=float(abs(j - model.reward @ ref.edge_occupancy)),
        randomized_states=structure["randomized_states"],
        extra_actions=structure["extra_actions"],
        kl_lp_to_policy=kl,
        flow_residual=float(
            np.max(
                np.abs(
                    model.flow @ evaluated.edge_occupancy - model.initial_distribution
                )
            )
        ),
    )


def verify_lp_reference(
    model: Model, budgets: ArrayLike
) -> tuple[SolverResult, dict[str, Any], dict[str, Any]]:
    """Solve and certify the clinical LP with KKT, explicit dual, and Bellman checks."""
    budget_arr = np.asarray(budgets, dtype=float)
    ref = lp_solvers.solve_exact(model, budget_arr, verify_dual=True)
    if (
        ref.status != "optimal"
        or "last" not in ref.solutions
        or ref.budget_multipliers is None
    ):
        raise RuntimeError(f"Reference LP failed: {ref.status} {ref.diagnostics}")

    for key in (
        "flow_residual",
        "budget_violation",
        "dual_violation",
        "duality_gap",
        "complementarity",
        "explicit_duality_gap",
    ):
        if not abs(float(ref.diagnostics[key])) <= 1e-7:
            raise ValueError(f"Reference LP fails {key}: {ref.diagnostics[key]}")

    dual = fixed_price_dual(model, budget_arr, np.maximum(ref.budget_multipliers, 0.0))
    solution = ref.last_solution
    reward = float(model.reward @ solution.edge_occupancy)
    if abs(dual.objective - reward) > 1e-8:
        raise ValueError("LP and fixed-price policy iteration disagree")

    reference = dict(
        reward=reward,
        lambda1=float(ref.budget_multipliers[0]),
        lambda2=float(ref.budget_multipliers[1]),
        dual_value=dual.objective,
        bellman_residual=dual.bellman_residual,
    )
    lp_summary = lp_policy_metrics(
        model, solution.policy, evaluate(model, solution.policy), solution, budget_arr
    )
    lp_summary.update(
        method="LP",
        variant="last",
        status=ref.status,
        iteration=ref.diagnostics["primal_iterations"],
        evaluations=0,
        feasible=max(lp_summary["violation1"], lp_summary["violation2"])
        <= FEASIBILITY_TOL,
        duality_gap=dual.objective - lp_summary["reward"],
    )
    if (
        not lp_summary["feasible"]
        or lp_summary["extra_actions"] > 2
        or lp_summary["abs_reward_error"] > 1e-7
    ):
        raise ValueError("LP policy recovery or support check failed")
    return ref, reference, lp_summary


def evaluation_summary(
    trace: pd.DataFrame, reference_prices: ArrayLike, grid: Sequence[int]
) -> pd.DataFrame:
    """Compare endpoints on the same grid and best feasible points across variants."""
    last = trace.loc[trace.variant == "last"]
    counts = last.groupby("method", sort=False).evaluations
    if not counts.agg(list).map(lambda steps: steps == list(grid)).all():
        raise ValueError("Solver checkpoints disagree with the shared evaluation grid")
    final = last.drop_duplicates("method", keep="last").set_index("method")
    prices = final[["lambda1", "lambda2"]].to_numpy()
    summary = final[
        [
            "evaluations",
            "iteration",
            "reward",
            "lambda1",
            "lambda2",
            "violation1",
            "violation2",
            "feasible",
        ]
    ].assign(
        price_distance=np.linalg.norm(prices - np.asarray(reference_prices), axis=1)
    )
    tail = (
        window_summary(trace)
        .droplevel("problem")
        .rename(
            columns={
                "checkpoints": "tail_checkpoints",
                "sofa_peak_to_peak": "ptp1",
                "dose_peak_to_peak": "ptp2",
            }
        )
    )
    feasible = trace.loc[trace.feasible]
    best = feasible.loc[feasible.groupby("method").reward.idxmax()].set_index("method")
    certificate = best[["variant", "evaluations", "reward", "duality_gap"]].add_prefix(
        "best_"
    )
    return (
        summary.join(tail[["tail_checkpoints", "ptp1", "ptp2"]])
        .join(certificate)
        .reset_index()
    )
