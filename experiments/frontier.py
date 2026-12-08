"""Scan the trajectory KL frontier and price two state-specific action limits."""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from icu_sepsis_cmdp.analysis import (
    chord_knee,
    frontier_policy_metrics,
    solve_kl_frontier_point,
    solve_kl_radii,
    solve_local_action_caps,
    state_action_profiles,
)
from icu_sepsis_cmdp.core import Model, evaluate
from icu_sepsis_cmdp.plotting import plot_kl_frontier
from icu_sepsis_cmdp.solvers import lp as lp_solvers
from icu_sepsis_cmdp.solvers.exp import ExpResult, REFERENCE_TOL

from .common import (
    BudgetFactorOption,
    ModelOptions,
    PlotOnlyOption,
    nonnegative_float_list,
    read_csv,
    read_json,
    read_model,
    require_undiscounted,
    run_config,
    run_standalone,
    to_dataframe,
    write_csv,
    write_json,
    write_npz,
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


def _parse_target_pair(raw: str) -> tuple[int, int]:
    parts = raw.split()
    if len(parts) != 2:
        raise typer.BadParameter("--target requires STATE and ACTION integers")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as error:
        raise typer.BadParameter("STATE and ACTION must be integers") from error


def _validate_target_tokens(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    for item in values:
        _parse_target_pair(item)
    if len(values) != 2:
        raise typer.BadParameter(
            "--target must be provided twice for two distinct focus states"
        )
    return list(values)


def _radii_certificate_arrays(
    model: Model, min_res: ExpResult, sat_res: ExpResult
) -> dict[str, Any]:
    """Pack primal solutions and conic certificate arrays for both boundary radii."""
    arrays: dict[str, Any] = dict(
        states=model.states,
        actions=model.actions,
        min_kl_status=min_res.status,
        sat_kl_status=sat_res.status,
    )
    for prefix, res in (("min_kl", min_res), ("sat_kl", sat_res)):
        if res.status == "optimal" and "last" in res.solutions:
            sol = res.solutions["last"]
            arrays[f"{prefix}_policy"] = sol.policy
            arrays[f"{prefix}_edge_occupancy"] = sol.edge_occupancy
        for key, value in res.certificate_arrays.items():
            arrays[f"{prefix}_{key}"] = value
    return arrays


def _scan_with_certificates(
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
    dict[str, Any],
]:
    """Run exact KL boundary radii, two-pass frontier scan, and local action-cap LPs."""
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

    min_summary, sat_summary, min_res, sat_res = solve_kl_radii(
        model,
        budgets,
        doctor_reward=doctor_reward,
        lp_reward=lp_reward,
        lp_kl=lp_kl,
    )
    radii_arrays = _radii_certificate_arrays(model, min_res, sat_res)

    if sat_res.status == "optimal" and "last" in sat_res.solutions:
        plateau_policy = sat_res.solutions["last"].policy
        plateau_eval = evaluate(model, plateau_policy)
        plateau_kl = float(sat_summary["trajectory_kl"])
    else:
        plateau_policy, plateau_eval, plateau_kl = lp_policy, lp_eval, lp_kl

    grid = {float(r) for r in radii} | {0.0, 1.0}
    if any(not np.isfinite(r) or r < 0 for r in grid):
        raise ValueError("KL scan radii must be finite and nonnegative")
    if np.isfinite(plateau_kl):
        grid.update((plateau_kl, 1.1 * plateau_kl))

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
            lp_policy=plateau_policy,
            lp_eval=plateau_eval,
            lp_kl=plateau_kl,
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

    exact_min_kl = (
        float(min_summary["trajectory_kl"]) if min_res.status == "optimal" else None
    )
    exact_sat_kl = (
        float(sat_summary["trajectory_kl"]) if sat_res.status == "optimal" else None
    )
    previous: dict[str, Any] | None = None
    for row in rows:
        radius = float(row["kl_budget"])
        if row["status"] != "optimal":
            if previous is not None and row["status"] == "infeasible":
                raise ValueError("KL relaxation became infeasible")
            if (
                exact_min_kl is not None
                and row["status"] == "infeasible"
                and radius > exact_min_kl + REFERENCE_TOL
            ):
                raise ValueError(
                    f"Scan point {radius} reported infeasible above min_kl={exact_min_kl}"
                )
            continue
        if exact_min_kl is not None and (
            radius < exact_min_kl - REFERENCE_TOL
            or float(row["trajectory_kl"]) < exact_min_kl - REFERENCE_TOL
        ):
            raise ValueError(
                f"Optimal scan point at {radius} violates exact min_kl={exact_min_kl}"
            )
        if (
            exact_sat_kl is not None
            and radius >= exact_sat_kl - REFERENCE_TOL
            and abs(float(row["reward"]) - lp_reward) > REFERENCE_TOL
        ):
            raise ValueError(
                f"Scan point at {radius} did not saturate at exact sat_kl={exact_sat_kl}"
            )
        if previous is not None:
            dr = float(row["reward"]) - float(previous["reward"])
            if dr < -REFERENCE_TOL:
                raise ValueError("Optimal survival decreased on KL relaxation")
            row["gain_pp_per_budget_nat"] = float(
                100.0 * dr / (radius - float(previous["kl_budget"]))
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
        min_feasible_kl=min_summary,
        saturation_kl=sat_summary,
        knee_initial=coarse,
        knee_refined=chord_knee(rows),
        one_nat_status=one_nat["status"],
    )
    return rows, profiles, local, summary, radii_arrays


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
    rows, profiles, local, summary, _ = _scan_with_certificates(
        model, radii=radii, targets=targets, budget_factor=budget_factor
    )
    return rows, profiles, local, summary


def run(
    opts: ModelOptions,
    budget_factor: BudgetFactorOption = 0.9,
    radii: Annotated[
        list[float] | None,
        typer.Option(
            "--radii",
            callback=nonnegative_float_list,
            help="Custom initial KL radii in nats per episode.",
        ),
    ] = None,
    targets: Annotated[
        list[str] | None,
        typer.Option(
            "--target",
            callback=_validate_target_tokens,
            metavar="STATE ACTION",
            help="State-action pair to profile and cap (specify twice to override defaults).",
        ),
    ] = None,
    plot_only: PlotOnlyOption = False,
) -> None:
    """Scan the trajectory KL frontier and price two state-specific action limits."""
    out = opts.out_dir
    if plot_only:
        plot_kl_frontier(
            read_csv(out / "frontier.csv"),
            read_csv(out / "state_profiles.csv"),
            read_json(out / "summary.json"),
            out,
        )
        return

    require_undiscounted(opts.gamma)
    resolved_radii: Sequence[float] = RADII if radii is None else tuple(radii)
    resolved_targets: Sequence[tuple[int, int]] = (
        TARGETS
        if targets is None
        else tuple(_parse_target_pair(item) for item in targets)
    )

    rows, profiles, local, summary, radii_arrays = _scan_with_certificates(
        read_model(opts).model,
        radii=resolved_radii,
        targets=resolved_targets,
        budget_factor=budget_factor,
    )
    frontier_df = to_dataframe(rows)
    profiles_df = to_dataframe(profiles)
    local_df = to_dataframe(
        local, columns=None if local else ["limited_states", "status"]
    )
    write_csv(out / "frontier.csv", frontier_df)
    write_csv(out / "state_profiles.csv", profiles_df)
    write_csv(out / "local_caps.csv", local_df)
    write_npz(out / "kl_radii.npz", radii_arrays)
    write_json(
        out / "summary.json",
        dict(
            config=run_config(
                opts,
                with_clarabel=True,
                targets=list(resolved_targets) if targets is not None else None,
            ),
            budget_factor=budget_factor,
            initial_radii=list(resolved_radii),
            **summary,
        ),
    )
    plot_kl_frontier(frontier_df, profiles_df, summary, out)
    print(f"Trajectory KL frontier: {len(rows)} radii, {len(local)} local LPs ({out})")
    if (
        any(row["status"] not in ("optimal", "infeasible") for row in rows)
        or summary["min_feasible_kl"]["status"] not in ("optimal", "infeasible")
        or summary["saturation_kl"]["status"]
        not in ("optimal", "infeasible", "no_finite_saturation")
    ):
        raise SystemExit(
            "Unverified scan points or boundary radii are recorded in summary.json"
        )


if __name__ == "__main__":
    run_standalone(run, default_out_dir=DEFAULT_OUT_DIR)
