"""Audit the tabular model, clinical baselines and joint budget feasibility."""

import numpy as np

from icu_sepsis_cmdp.experiment_io import baseline_rows, config, parser, read_model, write_csv, write_json
from icu_sepsis_cmdp.mdp_ops import evaluate
from icu_sepsis_cmdp.solvers import lp_exact


def main():
    args = parser(__doc__).parse_args()
    model = read_model(args)
    baselines = baseline_rows(model)
    costs = evaluate(model, model.expert).cost_returns
    scan = []
    for factor in (0.8, 0.85, 0.9, 0.95, 1.0):
        d = factor * costs
        result = lp_exact.solve(model, d, verify_dual=False)
        row = dict(factor=factor, d1=d[0], d2=d[1], status=result.status)
        if result.status == "optimal":
            row.update(reward=model.r @ result.edge_occupancy, lambda1=result.budget_multipliers[0],
                       lambda2=result.budget_multipliers[1])
        elif result.status != "infeasible":
            raise RuntimeError(result.diagnostics)
        scan.append(row)
    write_csv(args.out_dir / "baselines.csv", baselines)
    write_csv(args.out_dir / "budget_probe.csv", scan)
    write_json(args.out_dir / "audit.json", {
        "config": config(args), "model": model.audit,
        "safe_pairs": int(model.states.size), "main_budgets": 0.9 * np.asarray(costs),
    })


if __name__ == "__main__":
    main()
