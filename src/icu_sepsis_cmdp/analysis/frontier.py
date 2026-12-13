"""KL frontier and local action-cap analysis."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .._types import ArrayLike, FloatArray
from ..core import (
    Evaluation,
    Model,
    evaluate,
    policy_structure,
    trajectory_kl,
)
from ..solvers import SolverResult
from ..solvers import exp as exp_solvers
from ..solvers.exp import (
    REFERENCE_TOL,
    refine_prices,
    solve_min_kl,
    solve_saturation_kl,
)
from ..solvers import lp as lp_solvers


def frontier_policy_metrics(
    model: Model,
    evaluation: Evaluation,
    doctor_reward: float,
    lp_reward: float,
) -> dict[str, float]:
    """Compute survival, costs, path KL, and percentage-point gains/losses."""
    reward = evaluation.reward_return
    return dict(
        reward=reward,
        trajectory_kl=trajectory_kl(model, evaluation.edge_occupancy),
        cost1=float(evaluation.cost_returns[0]),
        cost2=float(evaluation.cost_returns[1]),
        gain_vs_doctor_pp=100.0 * (reward - doctor_reward),
        loss_vs_lp_pp=100.0 * (lp_reward - reward),
    )


def chord_knee(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Locate maximum normalized vertical distance above the chord on optimal KL points."""
    points: list[Mapping[str, Any]] = []
    for row in rows:
        if row["status"] == "optimal" and (
            not points
            or float(row["trajectory_kl"])
            > float(points[-1]["trajectory_kl"]) + REFERENCE_TOL
        ):
            points.append(row)
    if (
        len(points) < 3
        or float(points[-1]["reward"]) <= float(points[0]["reward"]) + REFERENCE_TOL
    ):
        return None

    x = np.asarray([float(p["trajectory_kl"]) for p in points], dtype=float)
    y = np.asarray([float(p["reward"]) for p in points], dtype=float)
    offset = (y - y[0]) / (y[-1] - y[0]) - (x - x[0]) / (x[-1] - x[0])
    i = 1 + int(np.argmax(offset[1:-1]))
    if offset[i] <= REFERENCE_TOL:
        return None
    left, center, right = points[i - 1], points[i], points[i + 1]
    return dict(
        kl_budget=float(center["kl_budget"]),
        trajectory_kl=float(x[i]),
        normalized_distance=float(offset[i] / np.sqrt(2.0)),
        neighbors=[float(left["kl_budget"]), float(right["kl_budget"])],
        slope_left_pp_per_nat=float(100.0 * (y[i] - y[i - 1]) / (x[i] - x[i - 1])),
        slope_right_pp_per_nat=float(100.0 * (y[i + 1] - y[i]) / (x[i + 1] - x[i])),
    )


def _solve_frontier_cone(
    model: Model, budgets: FloatArray, radius: float
) -> tuple[dict[str, Any], FloatArray | None]:
    """Return solver diagnostics and the accepted cone or refined policy."""
    result = exp_solvers.solve_exact(model, budgets, kl_budget=radius)
    row: dict[str, Any] = dict(
        kl_budget=radius,
        status=result.status,
        method="zero_kl" if radius == 0 else "clarabel",
        solver_status=result.diagnostics.get("solver_status"),
    )
    if result.status == "inaccurate" and "cone_prices" in result.diagnostics:
        row["cone_status"] = result.status
        row["cone_budget_violation"] = result.diagnostics["budget_violation"]
        row["method"] = "bellman_refinement"
        try:
            result = refine_prices(
                model,
                budgets,
                kl_budget=radius,
                initial_prices=result.diagnostics["cone_prices"],
            )
        except RuntimeError as error:
            row["refinement_error"] = str(error)
            return row, None
        row["status"] = result.status
    row["duality_gap"] = result.diagnostics.get("duality_gap")
    if result.status != "optimal" or "last" not in result.solutions:
        return row, None
    if result.budget_multipliers is not None:
        row["kl_price"] = float(result.budget_multipliers[2])
    return row, result.solutions["last"].policy


def solve_kl_frontier_point(
    model: Model,
    budgets: ArrayLike,
    radius: float,
    *,
    lp_policy: FloatArray,
    lp_eval: Evaluation,
    lp_kl: float,
    doctor_reward: float,
) -> tuple[dict[str, Any], FloatArray | None, Evaluation | None]:
    """Solve one trajectory-KL frontier point with LP shortcut and Bellman refinement."""
    budget_arr = np.asarray(budgets, dtype=float)
    if radius >= lp_kl:
        policy, ev = lp_policy, lp_eval
        row: dict[str, Any] = dict(
            kl_budget=radius, status="optimal", method="lp_certificate", kl_price=0.0
        )
    else:
        row, policy = _solve_frontier_cone(model, budget_arr, radius)
        if policy is None:
            return row, None, None
        ev = evaluate(model, policy)

    row.update(frontier_policy_metrics(model, ev, doctor_reward, lp_eval.reward_return))
    if (
        np.any(ev.cost_returns > budget_arr + REFERENCE_TOL)
        or row["trajectory_kl"] > radius + REFERENCE_TOL
        or ev.reward_return > lp_eval.reward_return + REFERENCE_TOL
    ):
        raise ValueError(f"Recovered policy failed frontier checks at {radius} nat")
    return row, policy, ev


def _solve_local_action_cap(
    model: Model,
    budgets: FloatArray,
    group: tuple[tuple[int, int], ...],
    target_edges: Mapping[tuple[int, int], int | None],
    cap_probabilities: Mapping[tuple[int, int], float],
    *,
    doctor_reward: float,
    lp_reward: float,
    exp_reward: float,
) -> dict[str, Any]:
    """Solve one capped LP and verify its budgets, dual objective and action caps."""
    # A target removed by tau_hard already has zero probability on every policy.
    caps = {
        pair: cap_probabilities[pair]
        for pair in group
        if target_edges[pair] is not None
    }
    result = lp_solvers.solve_exact(model, budgets, action_caps=caps)
    if result.status != "optimal" or "last" not in result.solutions:
        raise RuntimeError(f"Local LP {group}: {result.status}, {result.diagnostics}")
    policy = result.solutions["last"].policy
    ev = evaluate(model, policy)
    row: dict[str, Any] = dict(
        limited_states="+".join(str(s) for s, _ in group),
        status=result.status,
        **frontier_policy_metrics(model, ev, doctor_reward, lp_reward),
        gain_vs_exp_pp=100.0 * (ev.reward_return - exp_reward),
    )
    if (
        np.any(ev.cost_returns > budgets + REFERENCE_TOL)
        or abs(float(result.diagnostics["explicit_dual_objective"]) - ev.reward_return)
        > REFERENCE_TOL
    ):
        raise ValueError(f"Local LP failed budget or dual check at {group}")
    for pair, edge in target_edges.items():
        s, a = pair
        p = float(policy[edge]) if edge is not None else 0.0
        row[f"prob_{s}_{a}"] = p
        if pair in group:
            limit = float(caps.get(pair, 0.0))
            row[f"cap_{s}_{a}"] = limit
            if ev.state_occupancy[s] > 0 and p > limit + REFERENCE_TOL:
                raise ValueError(f"Recovered policy exceeds action cap at {pair}")
    return row


def solve_local_action_caps(
    model: Model,
    budgets: ArrayLike,
    targets: Sequence[tuple[int, int]],
    cap_probabilities: Mapping[tuple[int, int], float],
    *,
    doctor_reward: float,
    lp_reward: float,
    exp_reward: float,
) -> list[dict[str, Any]]:
    """Solve individual and joint local action-cap LPs and verify inclusion ordering."""
    if len(targets) != 2:
        raise ValueError("local action-cap comparison requires exactly two targets")
    budget_arr = np.asarray(budgets, dtype=float)
    edges = {
        (int(s), int(a)): i for i, (s, a) in enumerate(zip(model.states, model.actions))
    }
    target_edges = {pair: edges.get(pair) for pair in targets}
    first, second = targets
    rows = [
        _solve_local_action_cap(
            model,
            budget_arr,
            group,
            target_edges,
            cap_probabilities,
            doctor_reward=doctor_reward,
            lp_reward=lp_reward,
            exp_reward=exp_reward,
        )
        for group in ((first,), (second,), (first, second))
    ]

    single = [float(row["reward"]) for row in rows[:2]]
    joint = float(rows[-1]["reward"])
    if (
        max(single) > lp_reward + REFERENCE_TOL
        or joint > min(single) + REFERENCE_TOL
        or exp_reward > joint + REFERENCE_TOL
    ):
        raise ValueError("Survival violates inclusion of the capped LP feasible sets")
    return rows


def _summarize_radius_result(
    model: Model,
    result: SolverResult,
    *,
    doctor_reward: float,
    lp_reward: float,
) -> dict[str, Any]:
    """Build a JSON-ready summary block from a certified KL-radius solver result."""
    diag = result.diagnostics
    summary: dict[str, Any] = dict(
        status=result.status,
        method=diag.get("method"),
        solver_status=diag.get("solver_status"),
    )
    for key in (
        "reason",
        "iterations",
        "solve_time_s",
        "lp_reward",
        "support_lp_reward",
        "support_lp_dual_objective",
        "reward_gap_on_support",
        "support_lp_dual_gap",
        "lp_reward_error",
        "face_certificate",
    ):
        if key in diag and diag[key] is not None:
            summary[key] = diag[key]

    if result.status == "optimal" and "last" in result.solutions:
        solution = result.solutions["last"]
        ev = evaluate(model, solution.policy)
        summary.update(frontier_policy_metrics(model, ev, doctor_reward, lp_reward))
        summary["budget_multipliers"] = result.budget_multipliers
        for key in (
            "primal_objective",
            "dual_objective",
            "solver_gap",
            "duality_gap",
            "flow_residual",
            "policy_flow_residual",
            "budget_violation",
            "negative_mass",
            "kkt",
            "bellman",
        ):
            if key in diag:
                summary[key] = diag[key]
        summary["structure"] = policy_structure(model, solution.edge_occupancy)
    elif np.isposinf(float(diag.get("min_kl", np.nan))) or np.isposinf(
        float(diag.get("saturation_kl", np.nan))
    ):
        summary["trajectory_kl"] = "Infinity"
    return summary


def solve_kl_radii(
    model: Model,
    budgets: ArrayLike,
    *,
    doctor_reward: float,
    lp_reward: float,
    lp_kl: float,
) -> tuple[dict[str, Any], dict[str, Any], SolverResult, SolverResult]:
    """Solve exact minimum feasible KL and LP-face saturation radii and verify ordering."""
    min_res = solve_min_kl(model, budgets)
    sat_res = solve_saturation_kl(model, budgets)
    min_summary = _summarize_radius_result(
        model, min_res, doctor_reward=doctor_reward, lp_reward=lp_reward
    )
    sat_summary = _summarize_radius_result(
        model, sat_res, doctor_reward=doctor_reward, lp_reward=lp_reward
    )

    if min_res.status == "optimal" and sat_res.status == "optimal":
        min_kl = float(min_summary["trajectory_kl"])
        sat_kl = float(sat_summary["trajectory_kl"])
        if min_kl > sat_kl + REFERENCE_TOL:
            raise ValueError(
                f"Minimum feasible KL ({min_kl}) exceeds saturation KL ({sat_kl})"
            )
    if sat_res.status == "optimal" and np.isfinite(lp_kl):
        sat_kl = float(sat_summary["trajectory_kl"])
        if sat_kl > lp_kl + REFERENCE_TOL:
            raise ValueError(
                f"Minimum saturation KL ({sat_kl}) exceeds LP solution KL ({lp_kl})"
            )
    return min_summary, sat_summary, min_res, sat_res
