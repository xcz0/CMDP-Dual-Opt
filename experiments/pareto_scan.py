"""Compute the constrained survival surface on a two-budget grid."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context

import numpy as np

from icu_sepsis_cmdp.experiment_io import (
    baseline_rows, config, parser, read_csv, read_model, write_csv, write_json,
)
from icu_sepsis_cmdp.plotting import plot_pareto
from icu_sepsis_cmdp.solvers import lp_exact


def solve_point(model, point):
    f1, f2, d1, d2 = point
    result = lp_exact.solve(model, [d1, d2], verify_dual=False)
    row = dict(factor1=f1, factor2=f2, d1=d1, d2=d2, status=result.status)
    if result.status == "optimal":
        row.update(reward=model.r @ result.edge_occupancy, lambda1=result.budget_multipliers[0],
                   lambda2=result.budget_multipliers[1])
    elif result.status != "infeasible":
        raise RuntimeError(result.diagnostics)
    return row


def solve_batch(model, points):
    return [solve_point(model, p) for p in points]


def check_monotonicity(rows):
    for row in rows:
        if row["status"] != "optimal":
            continue
        for relaxed in rows:
            if relaxed["d1"] >= row["d1"] and relaxed["d2"] >= row["d2"]:
                if relaxed["status"] != "optimal" or relaxed["reward"] + 1e-7 < row["reward"]:
                    raise ValueError(f"Budget relaxation failed monotonicity at {relaxed}")


def main():
    cli = parser(__doc__)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--plot-only", action="store_true")
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    path = args.out_dir / "pareto.csv"
    base_path = args.out_dir / "pareto_baselines.csv"
    if args.plot_only:
        plot_pareto(read_csv(path), read_csv(base_path), args.out_dir)
        return
    model = read_model(args)
    baselines = baseline_rows(model)
    expert = next(x for x in baselines if x["name"] == "Safe expert")
    factors = np.arange(6, 13) / 10
    points = [(f, g, f * expert["cost1"], g * expert["cost2"])
              for f, g in product(factors, repeat=2)]
    jobs = min(args.jobs, len(points))
    if jobs == 1:
        rows = solve_batch(model, points)
    else:
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(solve_batch, model, points[i::jobs]) for i in range(jobs)]
            rows = [row for future in futures for row in future.result()]
        rows.sort(key=lambda row: (row["d1"], row["d2"]))
    check_monotonicity(rows)
    write_csv(path, rows)
    write_csv(base_path, baselines)
    write_json(args.out_dir / "pareto_config.json", config(args))
    plot_pareto(rows, baselines, args.out_dir)


if __name__ == "__main__":
    main()
