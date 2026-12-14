"""Profile LP mixing states and compare safety thresholds and exposure weights."""

from pathlib import Path
from typing import Any

import numpy as np
import typer

from icu_sepsis_cmdp.analysis import mixing_state_profiles
from icu_sepsis_cmdp.core import Model, evaluate
from icu_sepsis_cmdp.data import (
    CLUSTER_LACTATE_COLUMN,
    CLUSTER_MBP_COLUMN,
    FEATURE_SOURCE,
    build_model,
    cluster_features,
    load_tables,
)
from icu_sepsis_cmdp.solvers import SolverResult
from icu_sepsis_cmdp.solvers import lp as lp_solvers

from .common import (
    BudgetFactorOption,
    ModelOptions,
    run_config,
    write_csv,
    write_json,
)

DEFAULT_THRESHOLDS = (0.01, 0.02, 0.05, 0.10)
DEFAULT_WEIGHTS = ((1.0, 0.0), (1.0, 0.5), (1.0, 1.0))


def _sensitivity_row(
    model: Model,
    parameters: dict[str, float],
    doctor: np.ndarray,
    budgets: np.ndarray,
    result: SolverResult,
    scan: str,
    mode: str,
) -> dict[str, Any]:
    row: dict[str, Any] = dict(
        scan=scan,
        budget_mode=mode,
        **parameters,
        safe_pairs=model.n_edges,
        doctor_reward=float(doctor[0]),
        doctor_cost1=float(doctor[1]),
        doctor_cost2=float(doctor[2]),
        d1=float(budgets[0]),
        d2=float(budgets[1]),
        status=result.status,
    )
    if result.status == "optimal":
        assert "last" in result.solutions
        j, c1, c2 = evaluate(model, result.last_solution.policy).returns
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
    doctor = evaluate(model, model.reference_policy).returns
    main_budget = budget_factor * doctor[1:]
    ref = lp_solvers.solve_exact(model, main_budget)
    if ref.status != "optimal":
        raise RuntimeError(f"Cannot profile the reference policy: {ref.status}")

    mean_bp, lactate = cluster_features(opts.data_dir, model.n_states)
    write_csv(
        out_dir / "state_profiles.csv",
        mixing_state_profiles(model, ref, tables.sofa, mean_bp, lactate),
    )

    rows: list[dict[str, Any]] = []
    last_fixed = float("inf")
    for tau in sorted({*DEFAULT_THRESHOLDS, opts.tau_hard}):
        params = base | dict(tau_hard=tau)
        m = model if params == base else build_variant(**params)
        expert = evaluate(m, m.reference_policy).returns
        solved: dict[tuple[float, float], SolverResult] = {}
        for mode, budgets in (
            ("fixed", main_budget),
            ("relative", budget_factor * expert[1:]),
        ):
            key = (float(budgets[0]), float(budgets[1]))
            if key not in solved:
                solved[key] = (
                    ref
                    if (m is model and np.array_equal(budgets, main_budget))
                    else lp_solvers.solve_exact(m, budgets, verify_dual=False)
                )
            row = _sensitivity_row(
                m, params, expert, budgets, solved[key], "threshold", mode
            )
            rows.append(row)
            if mode == "fixed":
                value = float(row.get("reward", -np.inf))
                if value > last_fixed + 1e-8:
                    raise ValueError(
                        "Tightening safe support increased fixed-budget reward"
                    )
                last_fixed = value

    for vp, iv in sorted({*DEFAULT_WEIGHTS, (opts.w_vp, opts.w_iv)}):
        params = base | dict(w_vp=vp, w_iv=iv)
        m = model if params == base else build_variant(**params)
        expert = evaluate(m, m.reference_policy).returns
        budgets = budget_factor * expert[1:]
        result = (
            ref if m is model else lp_solvers.solve_exact(m, budgets, verify_dual=False)
        )
        rows.append(
            _sensitivity_row(m, params, expert, budgets, result, "weight", "relative")
        )

    write_csv(out_dir / "sensitivity.csv", rows)
    write_json(
        out_dir / "sensitivity_config.json",
        dict(
            config=run_config(opts, out_dir=out_dir, budget_factor=budget_factor),
            feature_source=FEATURE_SOURCE,
            feature_columns_zero_based=dict(
                mean_bp=CLUSTER_MBP_COLUMN,
                lactate=CLUSTER_LACTATE_COLUMN,
            ),
        ),
    )
