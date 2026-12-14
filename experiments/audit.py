"""Audit the tabular model, clinical baselines, and joint budget feasibility."""

from pathlib import Path

import typer

from icu_sepsis_cmdp.analysis import clinical_baselines, solve_lp_budget_point
from icu_sepsis_cmdp.core import evaluate

from .common import (
    BudgetFactorOption,
    ModelOptions,
    read_model,
    run_config,
    write_csv,
    write_json,
)

PROBE_FACTORS = (0.8, 0.85, 0.9, 0.95, 1.0)


def run(
    ctx: typer.Context,
    out_dir: Path = Path("results"),
    budget_factor: BudgetFactorOption = 0.9,
) -> None:
    """Audit the tabular model, clinical baselines, and joint budget feasibility."""
    opts: ModelOptions = ctx.obj
    loaded = read_model(opts, with_audit=True)
    model = loaded.model
    baselines = clinical_baselines(model, raw_metrics=loaded.raw_metrics)
    expert_costs = evaluate(model, model.reference_policy).cost_returns
    scan = [
        dict(factor=factor, **solve_lp_budget_point(model, factor * expert_costs))
        for factor in PROBE_FACTORS
    ]
    write_csv(out_dir / "baselines.csv", baselines)
    write_csv(out_dir / "budget_probe.csv", scan)
    write_json(
        out_dir / "audit.json",
        {
            "config": run_config(opts, out_dir=out_dir, budget_factor=budget_factor),
            "model": loaded.audit,
            "safe_pairs": model.n_edges,
            "main_budgets": budget_factor * expert_costs,
        },
    )
