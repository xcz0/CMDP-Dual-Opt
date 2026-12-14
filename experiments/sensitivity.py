"""Profile LP mixing states and compare safety thresholds and exposure weights."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer

from icu_sepsis_cmdp.analysis import mixing_state_profiles
from icu_sepsis_cmdp.core import Model, evaluate, evaluate_normalized
from icu_sepsis_cmdp.data import (
    CLUSTER_LACTATE_COLUMN,
    CLUSTER_MBP_COLUMN,
    FEATURE_SOURCE,
    build_model,
    cluster_features,
    load_tables,
)
from icu_sepsis_cmdp.solvers import lp as lp_solvers

from .common import (
    BudgetFactorOption,
    ModelOptions,
    run_config,
    write_json,
)

DEFAULT_THRESHOLDS = (0.01, 0.02, 0.05, 0.10)
DEFAULT_WEIGHTS = ((1.0, 0.0), (1.0, 0.5), (1.0, 1.0))


def run(
    ctx: typer.Context,
    out_dir: Path = Path("results"),
    budget_factor: BudgetFactorOption = 0.9,
) -> None:
    """Profile LP mixing states and compare safety thresholds and exposure weights."""
    opts: ModelOptions = ctx.obj
    tables = load_tables(opts.data_dir)

    def build_variant(tau_hard: float, w_vp: float, w_iv: float) -> Model:
        return build_model(
            tables,
            gamma=opts.gamma,
            tau_sofa=opts.tau_sofa,
            tau_hard=tau_hard,
            w_vp=w_vp,
            w_iv=w_iv,
        ).model

    base = dict(tau_hard=opts.tau_hard, w_vp=opts.w_vp, w_iv=opts.w_iv)
    model = build_variant(**base)
    doctor = evaluate_normalized(model, model.reference_policy).returns
    main_budget = budget_factor * doctor[1:]
    ref = lp_solvers.solve_exact(model, main_budget)
    if ref.status != "optimal":
        raise RuntimeError(f"Cannot profile the reference policy: {ref.status}")

    mean_bp, lactate = cluster_features(opts.data_dir, model.n_states)
    profiles = mixing_state_profiles(model, ref, tables.sofa, mean_bp, lactate)

    def compare(scan: str, params: dict[str, float]) -> list[dict[str, Any]]:
        variant = model if params == base else build_variant(**params)
        expert = (
            doctor
            if variant is model
            else evaluate_normalized(variant, variant.reference_policy).returns
        )
        relative = budget_factor * expert[1:]
        modes = (
            {"fixed": main_budget, "relative": relative}
            if scan == "threshold"
            else {"relative": relative}
        )
        solved = {tuple(main_budget): ref} if variant is model else {}
        rows = []
        for mode, budgets in modes.items():
            key = tuple(budgets)
            if key not in solved:
                solved[key] = lp_solvers.solve_exact(
                    variant, budgets, verify_dual=False
                )
            result = solved[key]
            row: dict[str, Any] = dict(
                scan=scan,
                budget_mode=mode,
                **params,
                safe_pairs=variant.n_edges,
                doctor_reward=expert[0],
                doctor_cost1=expert[1],
                doctor_cost2=expert[2],
                d1=budgets[0],
                d2=budgets[1],
                status=result.status,
            )
            if result.status == "optimal":
                ev = evaluate(variant, result.last_solution.policy)
                if np.any(ev.cost_returns - budgets > 1e-8):
                    raise ValueError("LP policy violates a sensitivity budget")
                row.update(
                    reward=ev.reward_return,
                    cost1=ev.cost_returns[0],
                    cost2=ev.cost_returns[1],
                )
            elif result.status != "infeasible":
                raise RuntimeError(f"Sensitivity LP failed: {result.diagnostics}")
            rows.append(row)
        return rows

    thresholds = sorted({*DEFAULT_THRESHOLDS, opts.tau_hard})
    weights = sorted({*DEFAULT_WEIGHTS, (opts.w_vp, opts.w_iv)})
    scans = [compare("threshold", base | dict(tau_hard=t)) for t in thresholds]
    scans += [compare("weight", base | dict(w_vp=vp, w_iv=iv)) for vp, iv in weights]
    table = pd.DataFrame(row for scan in scans for row in scan)
    table["gain_pp"] = 100 * (table.reward - table.doctor_reward)
    fixed = table.loc[table.budget_mode == "fixed", "reward"].fillna(-np.inf)
    if fixed.diff().gt(1e-8).any():
        raise ValueError("Tightening safe support increased fixed-budget reward")

    write_json(
        out_dir / "sensitivity_config.json",
        dict(
            config=run_config(
                opts,
                out_dir=out_dir,
                budget_factor=budget_factor,
                thresholds=thresholds,
                weights=weights,
            ),
            feature_source=FEATURE_SOURCE,
            feature_columns_zero_based=dict(
                mean_bp=CLUSTER_MBP_COLUMN,
                lactate=CLUSTER_LACTATE_COLUMN,
            ),
        ),
    )
    profiles.to_csv(out_dir / "state_profiles.csv", index=False)
    table.to_csv(out_dir / "sensitivity.csv", index=False)
