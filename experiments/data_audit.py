"""Audit the tabular model, clinical baselines and joint budget feasibility."""

import numpy as np

from icu_sepsis_cmdp.experiment_io import (
    baseline_rows,
    budget_point,
    config,
    parser,
    read_model,
    write_csv,
    write_json,
)
from icu_sepsis_cmdp.mdp_ops import evaluate


def main():
    args = parser(__doc__).parse_args()
    model = read_model(args)
    baselines = baseline_rows(model)
    costs = evaluate(model, model.expert).cost_returns
    scan = []
    for factor in (0.8, 0.85, 0.9, 0.95, 1.0):
        d = factor * costs
        scan.append(dict(factor=factor, **budget_point(model, d)))
    write_csv(args.out_dir / "baselines.csv", baselines)
    write_csv(args.out_dir / "budget_probe.csv", scan)
    write_json(
        args.out_dir / "audit.json",
        {
            "config": config(args),
            "model": model.audit,
            "safe_pairs": int(model.states.size),
            "main_budgets": 0.9 * np.asarray(costs),
        },
    )


if __name__ == "__main__":
    main()
