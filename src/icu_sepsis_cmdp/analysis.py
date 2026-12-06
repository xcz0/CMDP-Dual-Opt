"""Reusable CMDP baselines, reference verification, state profiles, and KL frontier analysis."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._types import ArrayLike, FloatArray
from .core import (
    OCCUPANCY_THRESHOLD,
    Evaluation,
    Model,
    action_levels,
    active_action_counts,
    evaluate,
    fixed_price_dual,
    policy_structure,
    trajectory_kl,
    uniform_policy,
    visit_weighted_kl,
)
from .solvers.base import SolverResult
from .solvers.exp import (
    REFERENCE_TOL,
    cone_exact as exp_cone_solver,
    refine_prices,
)
from .solvers.lp import exact as lp_exact
from .solvers.trace import FEASIBILITY_TOL


def clinical_baselines(model: Model) -> list[dict[str, Any]]:
    """Evaluate raw/safe clinician, safe uniform, and unconstrained LP baselines."""
    unconstrained = lp_exact.solve(model, budgets=None, verify_dual=False)
    if unconstrained.status != "optimal" or unconstrained.policy is None:
        raise RuntimeError(f"Unconstrained LP failed: {unconstrained.diagnostics}")
    pairs: list[tuple[str, FloatArray]] = []
    if model.raw_metrics is not None:
        pairs.append(("Raw expert", model.raw_metrics))
    pairs.extend(
        [
            ("Safe expert", evaluate(model, model.expert).returns),
            ("Safe uniform", evaluate(model, uniform_policy(model)).returns),
            ("Reward optimum", evaluate(model, unconstrained.policy).returns),
        ]
    )
    return [
        dict(name=name, reward=float(j[0]), cost1=float(j[1]), cost2=float(j[2]))
        for name, j in pairs
    ]


def solve_lp_budget_point(model: Model, budgets: ArrayLike) -> dict[str, Any]:
    """Solve one two-budget LP point for feasibility probes and Pareto scans."""
    budget_arr = np.asarray(budgets, dtype=float)
    result = lp_exact.solve(model, budget_arr, verify_dual=False)
    row: dict[str, Any] = dict(
        d1=float(budget_arr[0]), d2=float(budget_arr[1]), status=result.status
    )
    if result.status == "optimal":
        assert result.edge_occupancy is not None
        assert result.budget_multipliers is not None
        row.update(
            reward=float(model.r @ result.edge_occupancy),
            lambda1=float(result.budget_multipliers[0]),
            lambda2=float(result.budget_multipliers[1]),
        )
    elif result.status != "infeasible":
        raise RuntimeError(f"LP budget point failed: {result.diagnostics}")
    return row


def lp_policy_metrics(
    model: Model,
    policy: ArrayLike,
    ref: SolverResult,
    budgets: ArrayLike,
) -> dict[str, Any]:
    """Compare a candidate policy against an optimal LP reference solution."""
    if ref.edge_occupancy is None or ref.policy is None:
        raise ValueError("reference SolverResult must contain policy and occupancy")
    budget_arr = np.asarray(budgets, dtype=float)
    evaluated = evaluate(model, policy)
    structure = policy_structure(model, evaluated.edge_occupancy)
    kl = visit_weighted_kl(model, ref.edge_occupancy, ref.policy, policy)
    j, c1, c2 = evaluated.returns
    return dict(
        reward=float(j),
        cost1=float(c1),
        cost2=float(c2),
        violation1=float(c1 - budget_arr[0]),
        violation2=float(c2 - budget_arr[1]),
        abs_reward_error=float(abs(j - model.r @ ref.edge_occupancy)),
        randomized_states=structure["randomized_states"],
        extra_actions=structure["extra_actions"],
        kl_lp_to_policy=kl,
        flow_residual=float(
            np.max(np.abs(model.B @ evaluated.edge_occupancy - model.d0))
        ),
    )


def verify_lp_reference(
    model: Model, budgets: ArrayLike
) -> tuple[SolverResult, dict[str, Any], dict[str, Any]]:
    """Solve and certify the clinical LP with KKT, explicit dual, and Bellman checks."""
    budget_arr = np.asarray(budgets, dtype=float)
    ref = lp_exact.solve(model, budget_arr, verify_dual=True)
    if (
        ref.status != "optimal"
        or ref.policy is None
        or ref.edge_occupancy is None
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

    upper, _, residual = fixed_price_dual(
        model, budget_arr, np.maximum(ref.budget_multipliers, 0.0)
    )
    reward = float(model.r @ ref.edge_occupancy)
    if abs(upper - reward) > 1e-8:
        raise ValueError("LP and fixed-price policy iteration disagree")

    reference = dict(
        reward=reward,
        lambda1=float(ref.budget_multipliers[0]),
        lambda2=float(ref.budget_multipliers[1]),
        dual_value=upper,
        bellman_residual=residual,
    )
    lp_summary = lp_policy_metrics(model, ref.policy, ref, budget_arr)
    lp_summary.update(
        method="LP",
        variant="last",
        status=ref.status,
        iterations=ref.diagnostics["primal_iterations"],
        evaluations=0,
        feasible=max(lp_summary["violation1"], lp_summary["violation2"])
        <= FEASIBILITY_TOL,
        duality_gap=upper - lp_summary["reward"],
    )
    if (
        not lp_summary["feasible"]
        or lp_summary["extra_actions"] > 2
        or lp_summary["abs_reward_error"] > 1e-7
    ):
        raise ValueError("LP policy recovery or support check failed")
    return ref, reference, lp_summary


def mixing_state_profiles(
    model: Model,
    result: SolverResult,
    sofa: ArrayLike,
    mean_bp: ArrayLike,
    lactate: ArrayLike,
) -> list[dict[str, Any]]:
    """Extract physiological features, doses, and Q-values on active mixing edges."""
    if (
        result.policy is None
        or result.edge_occupancy is None
        or result.budget_multipliers is None
    ):
        raise ValueError("result must contain policy, occupancy, and multipliers")
    sofa_arr = np.asarray(sofa, dtype=float)
    mbp_arr = np.asarray(mean_bp, dtype=float)
    lactate_arr = np.asarray(lactate, dtype=float)
    for name, arr in (
        ("sofa", sofa_arr),
        ("mean_bp", mbp_arr),
        ("lactate", lactate_arr),
    ):
        if arr.shape != (model.n,):
            raise ValueError(f"{name} must have one entry per transient state")

    ev = evaluate(model, result.policy)
    active = result.edge_occupancy > OCCUPANCY_THRESHOLD
    counts = active_action_counts(model, result.edge_occupancy)
    rows: list[dict[str, Any]] = []
    for edge in np.flatnonzero(active & (counts[model.states] > 1)):
        s, a = int(model.states[edge]), int(model.actions[edge])
        iv, vp = action_levels(a)
        qr = float(ev.reward_q[edge])
        q1, q2 = (float(v) for v in ev.cost_q[:, edge])
        rows.append(
            dict(
                state=s,
                sofa=float(sofa_arr[s]),
                mean_bp_z=float(mbp_arr[s]),
                arterial_lactate_z=float(lactate_arr[s]),
                action=a,
                iv=int(iv),
                vp=int(vp),
                lp_prob=float(result.policy[edge]),
                expert_prob=float(model.expert[edge]),
                q_reward=qr,
                q_sofa=q1,
                q_dose=q2,
                q_adjusted=float(qr - result.budget_multipliers @ [q1, q2]),
            )
        )
    return rows


def state_action_profiles(
    model: Model,
    states: Sequence[int],
    policy: ArrayLike,
    evaluation: Evaluation,
    *,
    source: str,
    kl_budget: float | None = None,
) -> list[dict[str, Any]]:
    """Extract full safe-action probabilities and state visits on focus states."""
    policy_arr = np.asarray(policy, dtype=float)
    rows: list[dict[str, Any]] = []
    for s in states:
        for edge in np.flatnonzero(model.states == s):
            a = int(model.actions[edge])
            iv, vp = action_levels(a)
            rows.append(
                dict(
                    source=source,
                    kl_budget=kl_budget,
                    state=int(s),
                    action=a,
                    iv=int(iv),
                    vp=int(vp),
                    probability=float(policy_arr[edge]),
                    visits=float(evaluation.state_occupancy[s]),
                )
            )
    return rows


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
    row: dict[str, Any] = dict(kl_budget=radius)
    if radius >= lp_kl:
        policy, ev = lp_policy, lp_eval
        row.update(status="optimal", method="lp_certificate", kl_price=0.0)
    else:
        result = exp_cone_solver.solve(model, budget_arr, kl_budget=radius)
        row.update(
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
                    budget_arr,
                    kl_budget=radius,
                    initial_prices=result.diagnostics["cone_prices"],
                )
            except RuntimeError as error:
                row["refinement_error"] = str(error)
                return row, None, None
            row["status"] = result.status
        row["duality_gap"] = result.diagnostics.get("duality_gap")
        if result.status != "optimal" or result.policy is None:
            return row, None, None
        policy = result.policy
        ev = evaluate(model, policy)
        if result.budget_multipliers is not None:
            row["kl_price"] = float(result.budget_multipliers[2])

    row.update(frontier_policy_metrics(model, ev, doctor_reward, lp_eval.reward_return))
    if (
        np.any(ev.cost_returns > budget_arr + REFERENCE_TOL)
        or row["trajectory_kl"] > radius + REFERENCE_TOL
        or ev.reward_return > lp_eval.reward_return + REFERENCE_TOL
    ):
        raise ValueError(f"Recovered policy failed frontier checks at {radius} nat")
    return row, policy, ev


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
    rows: list[dict[str, Any]] = []
    groups: list[tuple[tuple[int, int], ...]] = [
        (targets[0],),
        (targets[1],),
        (targets[0], targets[1]),
    ]
    for group in groups:
        # A target removed by tau_hard already has zero probability on every policy.
        caps = {pair: cap_probabilities[pair] for pair in group if pair in edges}
        result = lp_exact.solve(model, budget_arr, action_caps=caps)
        if result.status != "optimal" or result.policy is None:
            raise RuntimeError(
                f"Local LP {group}: {result.status}, {result.diagnostics}"
            )
        ev = evaluate(model, result.policy)
        row: dict[str, Any] = dict(
            limited_states="+".join(str(s) for s, _ in group),
            status=result.status,
            **frontier_policy_metrics(model, ev, doctor_reward, lp_reward),
            gain_vs_exp_pp=100.0 * (ev.reward_return - exp_reward),
        )
        if (
            np.any(ev.cost_returns > budget_arr + REFERENCE_TOL)
            or abs(
                float(result.diagnostics["explicit_dual_objective"]) - ev.reward_return
            )
            > REFERENCE_TOL
        ):
            raise ValueError(f"Local LP failed budget or dual check at {group}")
        for pair in targets:
            s, a = pair
            p = float(result.policy[edges[pair]]) if pair in edges else 0.0
            row[f"prob_{s}_{a}"] = p
            if pair in group:
                limit = float(caps.get(pair, 0.0))
                row[f"cap_{s}_{a}"] = limit
                if ev.state_occupancy[s] > 0 and p > limit + REFERENCE_TOL:
                    raise ValueError(f"Recovered policy exceeds action cap at {pair}")
        rows.append(row)

    single = [float(row["reward"]) for row in rows[:2]]
    joint = float(rows[-1]["reward"])
    if (
        max(single) > lp_reward + REFERENCE_TOL
        or joint > min(single) + REFERENCE_TOL
        or exp_reward > joint + REFERENCE_TOL
    ):
        raise ValueError("Survival violates inclusion of the capped LP feasible sets")
    return rows
