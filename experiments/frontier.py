"""Scan the trajectory KL frontier and price two state-specific action limits."""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer

from icu_sepsis_cmdp.analysis import (
    check_kl_frontier,
    chord_knee,
    frontier_policy_metrics,
    solve_kl_frontier_point,
    solve_kl_radii,
    solve_local_action_caps,
    state_action_profiles,
)
from icu_sepsis_cmdp.core import ACTION_GRID_SIZE, Model, evaluate
from icu_sepsis_cmdp.plotting import plot_kl_frontier
from icu_sepsis_cmdp.solvers import SolverResult
from icu_sepsis_cmdp.solvers import lp as lp_solvers

from .common import (
    BudgetFactorOption,
    ModelOptions,
    PlotOnlyOption,
    nonnegative_float_list,
    read_json,
    read_model,
    require_undiscounted,
    run_config,
    write_json,
)

DEFAULT_OUT_DIR = Path("results/kl_frontier")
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


def _radii_certificate_arrays(
    model: Model, min_res: SolverResult, sat_res: SolverResult
) -> dict[str, Any]:
    """Pack primal solutions and conic certificate arrays for both boundary radii."""
    arrays: dict[str, Any] = dict(
        states=model.edge_states,
        actions=model.edge_actions,
        min_kl_status=min_res.status,
        sat_kl_status=sat_res.status,
    )
    for prefix, res in (("min_kl", min_res), ("sat_kl", sat_res)):
        if res.status == "optimal":
            sol = res.last_solution
            arrays[f"{prefix}_policy"] = sol.policy
            arrays[f"{prefix}_edge_occupancy"] = sol.edge_occupancy
        for key, value in res.certificate_arrays.items():
            arrays[f"{prefix}_{key}"] = value
    return arrays


def scan(
    model: Model,
    radii: Sequence[float] = RADII,
    targets: Sequence[tuple[int, int]] = TARGETS,
    *,
    budget_factor: float = 0.9,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Run exact KL boundary radii, two-pass frontier scan, and local action-cap LPs."""
    states = [s for s, _ in targets]
    if (
        len(targets) != 2
        or len(set(states)) != 2
        or any(s < 0 or s >= model.n_states for s in states)
    ):
        raise ValueError(
            "The case study requires two distinct target states in the model"
        )
    if not np.isfinite(budget_factor) or budget_factor < 0:
        raise ValueError("budget_factor must be finite and nonnegative")
    if any(not 0 <= action < ACTION_GRID_SIZE**2 for _, action in targets):
        raise ValueError("Target actions must be valid ICU-Sepsis action IDs")
    grid = {float(r) for r in radii} | {0.0, 1.0}
    if any(not np.isfinite(r) or r < 0 for r in grid):
        raise ValueError("KL scan radii must be finite and nonnegative")

    doctor = evaluate(model, model.reference_policy)
    budgets = budget_factor * doctor.cost_returns
    lp = lp_solvers.solve_exact(model, budgets)
    if lp.status != "optimal":
        raise RuntimeError(f"Clinical LP: {lp.status}, {lp.diagnostics}")

    lp_policy = lp.last_solution.policy
    lp_eval = evaluate(model, lp_policy)
    doctor_reward, lp_reward = doctor.reward_return, lp_eval.reward_return
    lp_metrics: dict[str, Any] = dict(
        frontier_policy_metrics(model, lp_eval, doctor_reward, lp_reward)
    )
    lp_kl = float(lp_metrics["trajectory_kl"])

    min_summary, sat_summary, min_res, sat_res = solve_kl_radii(
        model,
        budgets,
        doctor_reward=doctor_reward,
        lp_reward=lp_reward,
        lp_kl=lp_kl,
    )
    radii_arrays = _radii_certificate_arrays(model, min_res, sat_res)

    min_kl = min_res.diagnostics["min_kl"]
    sat_kl = sat_res.diagnostics["saturation_kl"]
    if sat_res.status == "optimal":
        plateau_policy = sat_res.last_solution.policy
        plateau_eval = evaluate(model, plateau_policy)
        grid.update((sat_kl, 1.1 * sat_kl))
    else:
        # No finite scan radius can take the LP shortcut.
        plateau_policy, plateau_eval = lp_policy, lp_eval

    profiles = [
        state_action_profiles(
            model, states, model.reference_policy, doctor, source="safe_doctor"
        ),
        state_action_profiles(model, states, lp_policy, lp_eval, source="clinical_lp"),
    ]

    def evaluate_radius(radius: float) -> dict[str, Any]:
        row, policy, ev = solve_kl_frontier_point(
            model,
            budgets,
            radius,
            lp_policy=plateau_policy,
            lp_eval=plateau_eval,
            lp_kl=sat_kl,
            doctor_reward=doctor_reward,
        )
        if policy is not None and ev is not None:
            profiles.append(
                state_action_profiles(
                    model, states, policy, ev, source="frontier", kl_budget=radius
                )
            )
        return row

    rows = pd.DataFrame([evaluate_radius(r) for r in sorted(grid)])
    coarse = chord_knee(rows)
    if coarse is not None:
        midpoints = {(n + coarse["kl_budget"]) / 2 for n in coarse["neighbors"]}
        extra = [evaluate_radius(r) for r in sorted(midpoints - grid)]
        rows = pd.concat([rows, pd.DataFrame(extra)], ignore_index=True).sort_values(
            "kl_budget"
        )
    check_kl_frontier(rows, min_kl, sat_kl, lp_reward)
    actions = pd.concat(profiles, ignore_index=True).sort_values(
        ["kl_budget", "source", "state", "action"], na_position="first"
    )
    one_nat = rows.set_index("kl_budget").loc[1.0]
    local = pd.DataFrame(columns=["limited_states", "status"])
    if one_nat.status == "optimal":
        caps = (
            actions.loc[actions.kl_budget == 1]
            .set_index(["state", "action"])
            .probability
        )
        local = pd.DataFrame(
            solve_local_action_caps(
                model,
                budgets,
                targets,
                caps.to_dict(),
                doctor_reward=doctor_reward,
                lp_reward=lp_reward,
                exp_reward=one_nat.reward,
            )
        )

    if np.isposinf(lp_kl):
        lp_metrics["trajectory_kl"] = None
    summary: dict[str, Any] = dict(
        safe_pairs=model.n_edges,
        clinical_budgets=budgets,
        targets=targets,
        safe_doctor=frontier_policy_metrics(model, doctor, doctor_reward, lp_reward),
        clinical_lp=lp_metrics,
        min_feasible_kl=min_summary,
        saturation_kl=sat_summary,
        knee_initial=coarse,
        knee_refined=chord_knee(rows),
        one_nat_status=one_nat["status"],
    )
    return rows, actions, local, summary, radii_arrays


def run(
    ctx: typer.Context,
    out_dir: Path = DEFAULT_OUT_DIR,
    budget_factor: BudgetFactorOption = 0.9,
    radii: Annotated[
        list[float] | None,
        typer.Option(
            callback=nonnegative_float_list,
            help="Initial KL radius in nats per episode. Repeat for multiple radii.",
        ),
    ] = None,
    target_a: Annotated[
        tuple[int, int],
        typer.Option(metavar="STATE ACTION", help="First focus state and action."),
    ] = TARGETS[0],
    target_b: Annotated[
        tuple[int, int],
        typer.Option(metavar="STATE ACTION", help="Second focus state and action."),
    ] = TARGETS[1],
    plot_only: PlotOnlyOption = False,
) -> None:
    """Scan the trajectory KL frontier and price two state-specific action limits."""
    opts: ModelOptions = ctx.obj
    if plot_only:
        plot_kl_frontier(
            pd.read_csv(out_dir / "frontier.csv"),
            pd.read_csv(out_dir / "state_profiles.csv"),
            read_json(out_dir / "summary.json"),
            out_dir,
        )
        return

    require_undiscounted(opts.gamma)
    resolved_radii: Sequence[float] = RADII if radii is None else tuple(radii)
    targets = (target_a, target_b)

    rows, profiles, local, summary, radii_arrays = scan(
        read_model(opts).model,
        radii=resolved_radii,
        targets=targets,
        budget_factor=budget_factor,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out_dir / "frontier.csv", index=False)
    profiles.to_csv(out_dir / "state_profiles.csv", index=False)
    local.to_csv(out_dir / "local_caps.csv", index=False)
    np.savez_compressed(out_dir / "kl_radii.npz", **radii_arrays)
    write_json(
        out_dir / "summary.json",
        dict(
            config=run_config(
                opts,
                out_dir=out_dir,
                budget_factor=budget_factor,
                radii=resolved_radii,
                targets=targets,
            ),
            **summary,
        ),
    )
    plot_kl_frontier(rows, profiles, summary, out_dir)
    print(
        f"Trajectory KL frontier: {len(rows)} radii, {len(local)} local LPs ({out_dir})"
    )
