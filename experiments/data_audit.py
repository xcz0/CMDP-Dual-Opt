"""Audit the tabular model, clinical baselines and joint budget feasibility."""

import numpy as np

from icu_sepsis_cmdp.core import evaluate

if __package__:
    from .baselines import baseline_rows, budget_point
    from .cli import config, parser, read_model
    from .files import write_csv, write_json
else:  # Direct script execution.
    from baselines import baseline_rows, budget_point
    from cli import config, parser, read_model
    from files import write_csv, write_json


def main():
    cli = parser(__doc__)
    cli.add_argument("--budget-factor", type=float, default=0.9)
    args = cli.parse_args()
    if not np.isfinite(args.budget_factor) or args.budget_factor < 0:
        cli.error("--budget-factor must be finite and nonnegative")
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
            "main_budgets": args.budget_factor * np.asarray(costs),
        },
    )


if __name__ == "__main__":
    main()
