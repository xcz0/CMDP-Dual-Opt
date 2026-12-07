"""Scan the trajectory KL frontier and price two state-specific action limits."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from icu_sepsis_cmdp.analysis import (
    chord_knee,
    frontier_policy_metrics,
    solve_kl_frontier_point,
    solve_local_action_caps,
)
from icu_sepsis_cmdp.analysis import state_action_profiles
from icu_sepsis_cmdp.core import Model, evaluate
from icu_sepsis_cmdp.plotting import plot_kl_frontier
from icu_sepsis_cmdp.solvers.exp import REFERENCE_TOL
from icu_sepsis_cmdp.solvers import lp as lp_solvers

from . import (
    CommandSpec,
    add_budget_factor,
    read_csv,
    read_json,
    read_model,
    require_undiscounted,
    run_config,
    run_standalone,
    to_dataframe,
    write_csv,
    write_json,
)

RADII: tuple[float, ...] = (
    0.0,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    4.0,
    6.0,
    8.0,
    10.0,
    12.0,
)
TARGETS: tuple[tuple[int, int], tuple[int, int]] = ((187, 20), (648, 1))


def scan(
    model: Model,
    radii: Sequence[float] = RADII,
    targets: Sequence[tuple[int, int]] = TARGETS,
    *,
    budget_factor: float = 0.9,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Run the two-pass trajectory-KL frontier scan and local action-cap LPs."""
    states = [s for s, _ in targets]
    if (
        len(targets) != 2
        or len(set(states)) != 2
        or any(s < 0 or s >= model.n for s in states)
    ):
        raise ValueError(
            "The case study requires two distinct target states in the model"
        )
    if not np.isfinite(budget_factor) or budget_factor < 0:
        raise ValueError("budget_factor must be finite and nonnegative")

    doctor = evaluate(model, model.expert)
    budgets = budget_factor * doctor.cost_returns
    lp = lp_solvers.solve_exact(model, budgets)
    if lp.status != "optimal" or "last" not in lp.solutions:
        raise RuntimeError(f"Clinical LP: {lp.status}, {lp.diagnostics}")

    lp_policy = lp.solutions["last"].policy
    lp_eval = evaluate(model, lp_policy)
    doctor_reward, lp_reward = doctor.reward_return, lp_eval.reward_return
    lp_metrics: dict[str, Any] = dict(
        frontier_policy_metrics(model, lp_eval, doctor_reward, lp_reward)
    )
    lp_kl = float(lp_metrics["trajectory_kl"])

    grid = {float(r) for r in radii} | {0.0, 1.0}
    if any(not np.isfinite(r) or r < 0 for r in grid):
        raise ValueError("KL scan radii must be finite and nonnegative")
    if np.isfinite(lp_kl):
        grid.update((lp_kl, 1.1 * lp_kl))

    profiles = state_action_profiles(
        model, states, model.expert, doctor, source="safe_doctor"
    )
    profiles += state_action_profiles(
        model, states, lp_policy, lp_eval, source="clinical_lp"
    )

    def evaluate_radius(radius: float) -> dict[str, Any]:
        row, policy, ev = solve_kl_frontier_point(
            model,
            budgets,
            radius,
            lp_policy=lp_policy,
            lp_eval=lp_eval,
            lp_kl=lp_kl,
            doctor_reward=doctor_reward,
        )
        if policy is not None and ev is not None:
            profiles.extend(
                state_action_profiles(
                    model, states, policy, ev, source="frontier", kl_budget=radius
                )
            )
        return row

    rows = [evaluate_radius(r) for r in sorted(grid)]
    coarse = chord_knee(rows)
    if coarse is not None:
        for neighbor in coarse["neighbors"]:
            radius = 0.5 * (float(neighbor) + float(coarse["kl_budget"]))
            if radius not in grid:
                rows.append(evaluate_radius(radius))
        rows.sort(key=lambda row: float(row["kl_budget"]))

    previous: dict[str, Any] | None = None
    for row in rows:
        if row["status"] != "optimal":
            if previous is not None and row["status"] == "infeasible":
                raise ValueError("KL relaxation became infeasible")
            continue
        if previous is not None:
            dr = float(row["reward"]) - float(previous["reward"])
            if dr < -REFERENCE_TOL:
                raise ValueError("Optimal survival decreased on KL relaxation")
            row["gain_pp_per_budget_nat"] = float(
                100.0 * dr / (float(row["kl_budget"]) - float(previous["kl_budget"]))
            )
        previous = row

    one_nat = next(row for row in rows if float(row["kl_budget"]) == 1.0)
    local: list[dict[str, Any]] = []
    if one_nat["status"] == "optimal":
        caps_at_one_nat = {
            (int(r["state"]), int(r["action"])): float(r["probability"])
            for r in profiles
            if r["source"] == "frontier" and r["kl_budget"] == 1.0
        }
        local = solve_local_action_caps(
            model,
            budgets,
            targets,
            caps_at_one_nat,
            doctor_reward=doctor_reward,
            lp_reward=lp_reward,
            exp_reward=float(one_nat["reward"]),
        )

    # An LP can use zero-prior edges when the safety threshold is zero.
    if np.isposinf(lp_kl):
        lp_metrics["trajectory_kl"] = None
    profiles.sort(
        key=lambda r: (
            float(r["kl_budget"]) if r["kl_budget"] is not None else -1.0,
            str(r["source"]),
            int(r["state"]),
            int(r["action"]),
        )
    )
    summary: dict[str, Any] = dict(
        safe_pairs=len(model.states),
        clinical_budgets=budgets,
        targets=targets,
        safe_doctor=frontier_policy_metrics(model, doctor, doctor_reward, lp_reward),
        clinical_lp=lp_metrics,
        knee_initial=coarse,
        knee_refined=chord_knee(rows),
        one_nat_status=one_nat["status"],
    )
    return rows, profiles, local, summary


def add_arguments(cli: argparse.ArgumentParser) -> None:
    add_budget_factor(cli)
    cli.add_argument(
        "--radii",
        type=float,
        nargs="+",
        default=None,
        help="Custom initial KL radii in nats per episode",
    )
    cli.add_argument(
        "--target",
        dest="targets",
        type=int,
        nargs=2,
        action="append",
        metavar=("STATE", "ACTION"),
        default=None,
        help="State-action pair to profile and cap (specify twice to override defaults)",
    )
    cli.add_argument("--plot-only", action="store_true")


def run(args: argparse.Namespace, cli: argparse.ArgumentParser) -> None:
    out = args.out_dir
    if args.plot_only:
        plot_kl_frontier(
            read_csv(out / "frontier.csv"),
            read_csv(out / "state_profiles.csv"),
            read_json(out / "summary.json"),
            out,
        )
        return

    require_undiscounted(args, cli)
    radii: Sequence[float] = RADII if args.radii is None else tuple(args.radii)
    targets: Sequence[tuple[int, int]] = (
        TARGETS
        if args.targets is None
        else tuple((int(s), int(a)) for s, a in args.targets)
    )
    if len(targets) != 2:
        cli.error("--target must be provided twice for two distinct focus states")

    rows, profiles, local, summary = scan(
        read_model(args).model,
        radii=radii,
        targets=targets,
        budget_factor=args.budget_factor,
    )
    frontier_df = to_dataframe(rows)
    profiles_df = to_dataframe(profiles)
    local_df = to_dataframe(
        local, columns=None if local else ["limited_states", "status"]
    )
    write_csv(out / "frontier.csv", frontier_df)
    write_csv(out / "state_profiles.csv", profiles_df)
    write_csv(out / "local_caps.csv", local_df)
    write_json(
        out / "summary.json",
        dict(
            config=run_config(args, with_clarabel=True),
            budget_factor=args.budget_factor,
            initial_radii=list(radii),
            **summary,
        ),
    )
    plot_kl_frontier(frontier_df, profiles_df, summary, out)
    print(f"Trajectory KL frontier: {len(rows)} radii, {len(local)} local LPs ({out})")
    if any(row["status"] not in ("optimal", "infeasible") for row in rows):
        raise SystemExit("Unverified scan points are recorded in frontier.csv")


SPEC = CommandSpec(
    name="frontier",
    help="Scan the trajectory KL frontier and price two state-specific action limits.",
    add_arguments=add_arguments,
    run=run,
    default_out_dir=Path("results/kl_frontier"),
)

if __name__ == "__main__":
    run_standalone(SPEC)
