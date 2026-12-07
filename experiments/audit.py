"""Audit the tabular model, clinical baselines, and joint budget feasibility."""

import argparse

from icu_sepsis_cmdp.analysis import clinical_baselines, solve_lp_budget_point
from icu_sepsis_cmdp.core import evaluate

from .common import (
    CommandSpec,
    add_budget_factor,
    read_model,
    run_config,
    run_standalone,
    write_csv,
    write_json,
)

PROBE_FACTORS = (0.8, 0.85, 0.9, 0.95, 1.0)


def add_arguments(cli: argparse.ArgumentParser) -> None:
    add_budget_factor(cli)


def run(args: argparse.Namespace, _cli: argparse.ArgumentParser) -> None:
    loaded = read_model(args)
    model = loaded.model
    baselines = clinical_baselines(model, raw_metrics=loaded.raw_metrics)
    expert_costs = evaluate(model, model.expert).cost_returns
    scan = [
        dict(factor=factor, **solve_lp_budget_point(model, factor * expert_costs))
        for factor in PROBE_FACTORS
    ]
    write_csv(args.out_dir / "baselines.csv", baselines)
    write_csv(args.out_dir / "budget_probe.csv", scan)
    write_json(
        args.out_dir / "audit.json",
        {
            "config": run_config(args),
            "model": loaded.audit,
            "safe_pairs": int(model.states.size),
            "main_budgets": args.budget_factor * expert_costs,
        },
    )


SPEC = CommandSpec(
    name="audit",
    help="Audit the tabular model, clinical baselines, and joint budget feasibility.",
    add_arguments=add_arguments,
    run=run,
)

if __name__ == "__main__":
    run_standalone(SPEC)
