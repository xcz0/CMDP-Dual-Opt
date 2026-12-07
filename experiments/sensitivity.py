"""Profile LP mixing states and compare safety thresholds and exposure weights."""

import argparse
from typing import Any

import numpy as np

from icu_sepsis_cmdp.analysis import mixing_state_profiles
from icu_sepsis_cmdp.core import evaluate
from icu_sepsis_cmdp.data import LoadedSepsisModel, build_model
from icu_sepsis_cmdp.data import CLUSTER_LACTATE_COLUMN, CLUSTER_MBP_COLUMN, FEATURE_SOURCE, clinical_features, load_tables
from icu_sepsis_cmdp.solvers import SolverResult
from icu_sepsis_cmdp.solvers import lp as lp_solvers

from . import (
    CommandSpec,
    add_budget_factor,
    run_config,
    run_standalone,
    write_csv,
    write_json,
)

DEFAULT_THRESHOLDS = (0.01, 0.02, 0.05, 0.10)
DEFAULT_WEIGHTS = ((1.0, 0.0), (1.0, 0.5), (1.0, 1.0))


def _sensitivity_row(
    loaded: LoadedSepsisModel,
    doctor: np.ndarray,
    budgets: np.ndarray,
    result: SolverResult,
    scan: str,
    mode: str,
) -> dict[str, Any]:
    row: dict[str, Any] = dict(
        scan=scan,
        budget_mode=mode,
        tau_hard=loaded.audit["tau_hard"],
        w_vp=loaded.audit["w_vp"],
        w_iv=loaded.audit["w_iv"],
        safe_pairs=len(loaded.model.r),
        doctor_reward=float(doctor[0]),
        doctor_cost1=float(doctor[1]),
        doctor_cost2=float(doctor[2]),
        d1=float(budgets[0]),
        d2=float(budgets[1]),
        status=result.status,
    )
    if result.status == "optimal":
        assert "last" in result.solutions
        j, c1, c2 = evaluate(loaded.model, result.solutions["last"].policy).returns
        if max(c1 - budgets[0], c2 - budgets[1]) > 1e-8:
            raise ValueError("LP policy violates a sensitivity budget")
        row.update(
            reward=float(j),
            cost1=float(c1),
            cost2=float(c2),
            gain_pp=float(100.0 * (j - doctor[0])),
        )
    elif result.status != "infeasible":
        raise RuntimeError(f"Sensitivity LP failed: {result.diagnostics}")
    return row


def add_arguments(cli: argparse.ArgumentParser) -> None:
    add_budget_factor(cli)


def run(args: argparse.Namespace, _cli: argparse.ArgumentParser) -> None:
    tables = load_tables(args.data_dir)
    base_kwargs = dict(gamma=args.gamma, tau_sofa=args.tau_sofa)
    loaded = build_model(
        tables,
        tau_hard=args.tau_hard,
        w_vp=args.w_vp,
        w_iv=args.w_iv,
        **base_kwargs,
    )
    model = loaded.model
    doctor = evaluate(model, model.expert).returns
    main_budget = args.budget_factor * doctor[1:]
    ref = lp_solvers.solve_exact(model, main_budget)
    if ref.status != "optimal":
        raise RuntimeError(f"Cannot profile the reference policy: {ref.status}")

    sofa, mean_bp, lactate = clinical_features(args.data_dir, model.n)
    write_csv(
        args.out_dir / "state_profiles.csv",
        mixing_state_profiles(model, ref, sofa, mean_bp, lactate),
    )

    rows: list[dict[str, Any]] = []
    last_fixed = float("inf")
    for tau in sorted({*DEFAULT_THRESHOLDS, args.tau_hard}):
        variant = (
            loaded
            if tau == args.tau_hard
            else build_model(
                tables,
                tau_hard=tau,
                w_vp=args.w_vp,
                w_iv=args.w_iv,
                **base_kwargs,
            )
        )
        m = variant.model
        expert = evaluate(m, m.expert).returns
        solved: dict[tuple[float, float], SolverResult] = {}
        for mode, budgets in (
            ("fixed", main_budget),
            ("relative", args.budget_factor * expert[1:]),
        ):
            key = (float(budgets[0]), float(budgets[1]))
            if key not in solved:
                solved[key] = (
                    ref
                    if (m is model and np.array_equal(budgets, main_budget))
                    else lp_solvers.solve_exact(m, budgets, verify_dual=False)
                )
            row = _sensitivity_row(
                variant, expert, budgets, solved[key], "threshold", mode
            )
            rows.append(row)
            if mode == "fixed":
                value = float(row.get("reward", -np.inf))
                if value > last_fixed + 1e-8:
                    raise ValueError(
                        "Tightening safe support increased fixed-budget reward"
                    )
                last_fixed = value

    for vp, iv in sorted({*DEFAULT_WEIGHTS, (args.w_vp, args.w_iv)}):
        variant = (
            loaded
            if (vp, iv) == (args.w_vp, args.w_iv)
            else build_model(
                tables,
                tau_hard=args.tau_hard,
                w_vp=vp,
                w_iv=iv,
                **base_kwargs,
            )
        )
        m = variant.model
        expert = evaluate(m, m.expert).returns
        budgets = args.budget_factor * expert[1:]
        result = ref if m is model else lp_solvers.solve_exact(m, budgets, verify_dual=False)
        rows.append(
            _sensitivity_row(variant, expert, budgets, result, "weight", "relative")
        )

    write_csv(args.out_dir / "sensitivity.csv", rows)
    write_json(
        args.out_dir / "sensitivity_config.json",
        dict(
            config=run_config(args),
            feature_source=FEATURE_SOURCE,
            feature_columns_zero_based=dict(
                mean_bp=CLUSTER_MBP_COLUMN,
                lactate=CLUSTER_LACTATE_COLUMN,
            ),
        ),
    )


SPEC = CommandSpec(
    name="sensitivity",
    help="Profile LP mixing states and compare safety thresholds and exposure weights.",
    add_arguments=add_arguments,
    run=run,
)

if __name__ == "__main__":
    run_standalone(SPEC)
