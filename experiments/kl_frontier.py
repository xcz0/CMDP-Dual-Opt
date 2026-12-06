"""Scan the trajectory KL frontier and price two state-specific action limits."""

from pathlib import Path

import clarabel
import numpy as np

from icu_sepsis_cmdp.core import action_levels, evaluate, trajectory_kl
from icu_sepsis_cmdp.plotting import plot_kl_frontier
from icu_sepsis_cmdp.solvers.exp import (
    REFERENCE_TOL,
    cone_exact as exp_cone_solver,
    refine_prices,
)
from icu_sepsis_cmdp.solvers.lp import exact as lp_exact

if __package__:
    from .cli import config, parser, read_model
    from .files import write_csv, write_json
else:  # Direct script execution.
    from cli import config, parser, read_model
    from files import write_csv, write_json


RADII = (0, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 6, 8, 10, 12)
TARGETS = ((187, 20), (648, 1))


def metrics(model, evaluation, doctor_reward, lp_reward):
    reward = evaluation.reward_return
    return dict(
        reward=reward,
        trajectory_kl=trajectory_kl(model, evaluation.edge_occupancy),
        cost1=evaluation.cost_returns[0],
        cost2=evaluation.cost_returns[1],
        gain_vs_doctor_pp=100 * (reward - doctor_reward),
        loss_vs_lp_pp=100 * (lp_reward - reward),
    )


def state_profiles(model, states, policy, evaluation, source, radius=None):
    rows = []
    for s in states:
        for edge in np.flatnonzero(model.states == s):
            a = model.actions[edge]
            iv, vp = action_levels(a)
            rows.append(
                dict(
                    source=source,
                    kl_budget=radius,
                    state=s,
                    action=a,
                    iv=iv,
                    vp=vp,
                    probability=policy[edge],
                    visits=evaluation.state_occupancy[s],
                )
            )
    return rows


def knee(rows):
    """Maximum distance above the chord on normalized, distinct achieved KL points."""
    points = []
    for row in rows:
        if row["status"] == "optimal" and (
            not points
            or row["trajectory_kl"] > points[-1]["trajectory_kl"] + REFERENCE_TOL
        ):
            points.append(row)
    if len(points) < 3 or points[-1]["reward"] <= points[0]["reward"] + REFERENCE_TOL:
        return None
    x = np.array([p["trajectory_kl"] for p in points])
    y = np.array([p["reward"] for p in points])
    offset = (y - y[0]) / (y[-1] - y[0]) - (x - x[0]) / (x[-1] - x[0])
    i = 1 + np.argmax(offset[1:-1])
    if offset[i] <= REFERENCE_TOL:
        return None
    left, center, right = points[i - 1 : i + 2]
    return dict(
        kl_budget=center["kl_budget"],
        trajectory_kl=x[i],
        normalized_distance=offset[i] / np.sqrt(2),
        neighbors=[left["kl_budget"], right["kl_budget"]],
        slope_left_pp_per_nat=100 * (y[i] - y[i - 1]) / (x[i] - x[i - 1]),
        slope_right_pp_per_nat=100 * (y[i + 1] - y[i]) / (x[i + 1] - x[i]),
    )


def local_comparisons(
    model, budgets, profiles, targets, doctor_reward, lp_reward, exp_reward
):
    # A target removed by tau_hard already has zero probability on every policy.
    probability = {
        (r["state"], r["action"]): r["probability"]
        for r in profiles
        if r["source"] == "frontier" and r["kl_budget"] == 1
    }
    edges = {(s, a): i for i, (s, a) in enumerate(zip(model.states, model.actions))}
    rows = []
    for group in [(targets[0],), (targets[1],), targets]:
        caps = {pair: probability[pair] for pair in group if pair in edges}
        result = lp_exact.solve(model, budgets, action_caps=caps)
        if result.status != "optimal":
            raise RuntimeError(
                f"Local LP {group}: {result.status}, {result.diagnostics}"
            )
        ev = evaluate(model, result.policy)
        row = dict(
            limited_states="+".join(str(s) for s, _ in group),
            status=result.status,
            **metrics(model, ev, doctor_reward, lp_reward),
            gain_vs_exp_pp=100 * (ev.reward_return - exp_reward),
        )
        if (
            np.any(ev.cost_returns > budgets + REFERENCE_TOL)
            or abs(result.diagnostics["explicit_dual_objective"] - ev.reward_return)
            > REFERENCE_TOL
        ):
            raise ValueError(f"Local LP failed budget or dual check at {group}")
        for pair in targets:
            s, a = pair
            p = result.policy[edges[pair]] if pair in edges else 0.0
            row[f"prob_{s}_{a}"] = p
            if pair in group:
                limit = caps.get(pair, 0.0)
                row[f"cap_{s}_{a}"] = limit
                if ev.state_occupancy[s] > 0 and p > limit + REFERENCE_TOL:
                    raise ValueError(f"Recovered policy exceeds action cap at {pair}")
        rows.append(row)
    single = [row["reward"] for row in rows[:2]]
    joint = rows[-1]["reward"]
    if (
        max(single) > lp_reward + REFERENCE_TOL
        or joint > min(single) + REFERENCE_TOL
        or exp_reward > joint + REFERENCE_TOL
    ):
        raise ValueError("Survival violates inclusion of the capped LP feasible sets")
    return rows


def scan(model, radii=RADII, targets=TARGETS, *, budget_factor=0.9):
    states = [s for s, _ in targets]
    if (
        len(targets) != 2
        or len(set(states)) != 2
        or any(s < 0 or s >= model.n for s in states)
    ):
        raise ValueError(
            "The case study requires two distinct target states in the model"
        )
    doctor = evaluate(model, model.expert)
    budgets = budget_factor * doctor.cost_returns
    lp = lp_exact.solve(model, budgets)
    if lp.status != "optimal":
        raise RuntimeError(f"Clinical LP: {lp.status}, {lp.diagnostics}")
    lp_eval = evaluate(model, lp.policy)
    rewards = (doctor.reward_return, lp_eval.reward_return)
    lp_metrics = metrics(model, lp_eval, *rewards)
    lp_kl = lp_metrics["trajectory_kl"]
    grid = set(radii) | {0, 1}
    if any(not np.isfinite(r) or r < 0 for r in grid):
        raise ValueError("KL scan radii must be finite and nonnegative")
    if np.isfinite(lp_kl):
        grid.update((lp_kl, 1.1 * lp_kl))
    profiles = state_profiles(model, states, model.expert, doctor, "safe_doctor")
    profiles += state_profiles(model, states, lp.policy, lp_eval, "clinical_lp")

    def solve_point(radius):
        row = dict(kl_budget=radius)
        if radius >= lp_kl:
            policy, ev = lp.policy, lp_eval
            row.update(status="optimal", method="lp_certificate", kl_price=0.0)
        else:
            result = exp_cone_solver.solve(model, budgets, kl_budget=radius)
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
                        budgets,
                        kl_budget=radius,
                        initial_prices=result.diagnostics["cone_prices"],
                    )
                except RuntimeError as error:
                    row["refinement_error"] = str(error)
                    return row
                row["status"] = result.status
            row["duality_gap"] = result.diagnostics.get("duality_gap")
            if result.status != "optimal":
                return row
            policy = result.policy
            ev = evaluate(model, policy)
            if result.budget_multipliers is not None:
                row["kl_price"] = result.budget_multipliers[2]
        row.update(metrics(model, ev, *rewards))
        if (
            np.any(ev.cost_returns > budgets + REFERENCE_TOL)
            or row["trajectory_kl"] > radius + REFERENCE_TOL
            or ev.reward_return > lp_eval.reward_return + REFERENCE_TOL
        ):
            raise ValueError(f"Recovered policy failed frontier checks at {radius} nat")
        profiles.extend(state_profiles(model, states, policy, ev, "frontier", radius))
        return row

    rows = [solve_point(r) for r in sorted(grid)]
    coarse = knee(rows)
    if coarse is not None:
        for neighbor in coarse["neighbors"]:
            radius = 0.5 * (neighbor + coarse["kl_budget"])
            if radius not in grid:
                rows.append(solve_point(radius))
        rows.sort(key=lambda row: row["kl_budget"])
    previous = None
    for row in rows:
        if row["status"] != "optimal":
            if previous is not None and row["status"] == "infeasible":
                raise ValueError("KL relaxation became infeasible")
            continue
        if previous is not None:
            dr = row["reward"] - previous["reward"]
            if dr < -REFERENCE_TOL:
                raise ValueError("Optimal survival decreased on KL relaxation")
            row["gain_pp_per_budget_nat"] = (
                100 * dr / (row["kl_budget"] - previous["kl_budget"])
            )
        previous = row

    one_nat = next(row for row in rows if row["kl_budget"] == 1)
    local = []
    if one_nat["status"] == "optimal":
        local = local_comparisons(
            model, budgets, profiles, targets, *rewards, one_nat["reward"]
        )
    # An LP can use zero-prior edges when the safety threshold is zero.
    if np.isposinf(lp_kl):
        lp_metrics["trajectory_kl"] = None
    profiles.sort(
        key=lambda r: (
            r["kl_budget"] if r["kl_budget"] is not None else -1,
            r["source"],
            r["state"],
            r["action"],
        )
    )
    summary = dict(
        safe_pairs=len(model.states),
        clinical_budgets=budgets,
        targets=targets,
        safe_doctor=metrics(model, doctor, *rewards),
        clinical_lp=lp_metrics,
        knee_initial=coarse,
        knee_refined=knee(rows),
        one_nat_status=one_nat["status"],
    )
    return rows, profiles, local, summary


def main():
    cli = parser(__doc__)
    cli.set_defaults(out_dir=Path("results/kl_frontier"))
    cli.add_argument("--budget-factor", type=float, default=0.9)
    args = cli.parse_args()
    if args.gamma != 1:
        cli.error("trajectory KL requires --gamma 1")
    if not np.isfinite(args.budget_factor) or args.budget_factor < 0:
        cli.error("--budget-factor must be finite and nonnegative")
    rows, profiles, local, summary = scan(
        read_model(args), budget_factor=args.budget_factor
    )
    out = args.out_dir
    write_csv(out / "frontier.csv", rows)
    write_csv(out / "state_profiles.csv", profiles)
    write_csv(
        out / "local_caps.csv",
        local,
        columns=None if local else ["limited_states", "status"],
    )
    write_json(
        out / "summary.json",
        dict(
            config={**config(args), "clarabel": clarabel.__version__},
            budget_factor=args.budget_factor,
            initial_radii=RADII,
            **summary,
        ),
    )
    plot_kl_frontier(rows, profiles, summary, out)
    print(f"Trajectory KL frontier: {len(rows)} radii, {len(local)} local LPs ({out})")
    if any(row["status"] not in ("optimal", "infeasible") for row in rows):
        raise SystemExit("Unverified scan points are recorded in frontier.csv")


if __name__ == "__main__":
    main()
