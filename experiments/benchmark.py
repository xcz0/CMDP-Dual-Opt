"""Compare exact and iterative solvers under two expected cumulative cost budgets."""

import json
import os
import platform
from collections import deque
from time import perf_counter

import numpy as np

from icu_sepsis_cmdp.experiment_io import (
    config,
    parser,
    read_csv,
    read_model,
    write_csv,
    write_json,
)
from icu_sepsis_cmdp.mdp_ops import evaluate
from icu_sepsis_cmdp.plotting import plot_benchmark
from icu_sepsis_cmdp.solvers import admm_lp, npg_pd

from .benchmark_methods import admm_penalty_scan, benchmark_methods, plateau_controls
from .benchmark_runs import best_feasible_npg, output_row, run_reference, run_repeated


def main():
    cli = parser(__doc__)
    cli.add_argument(
        "--iterations", type=int, default=5000, help="Maximum natural-gradient updates"
    )
    cli.add_argument("--inner-steps", type=int, default=5)
    cli.add_argument("--admm-iterations", type=int, default=20_000)
    cli.add_argument(
        "--log-every", type=int, default=50, help="Checkpoint interval in outer steps"
    )
    cli.add_argument("--admm-log-every", type=int, default=50)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--budget-factor", type=float, default=0.9)
    cli.add_argument(
        "--admm-penalty-scan",
        action="store_true",
        help="Run the supplemental six-point ADMM penalty comparison only",
    )
    cli.add_argument("--plot-only", action="store_true")
    args = cli.parse_args()
    out = args.out_dir
    if args.plot_only:
        ref = json.loads((out / "benchmark.json").read_text())["reference"]
        plot_benchmark(read_csv(out / "trace.csv"), ref, out)
        return
    if (
        min(
            args.iterations,
            args.inner_steps,
            args.admm_iterations,
            args.repeats,
            args.log_every,
            args.admm_log_every,
        )
        < 1
    ):
        cli.error("iteration counts, repeats and log intervals must be positive")
    start = perf_counter()
    model = read_model(args)
    load_s = perf_counter() - start
    budgets = args.budget_factor * evaluate(model, model.expert).cost_returns
    if args.admm_penalty_scan:
        write_csv(
            out / "admm_penalty_probe.csv",
            admm_penalty_scan(model, budgets, args.admm_iterations),
        )
        return
    ref, reference, lp, lp_runs = run_reference(model, budgets, args.repeats)

    audit = dict(
        config=config(args),
        budgets=budgets,
        reference=reference,
        model_load_s=load_s,
        model_matrix_s=model.audit["model_matrix_s"],
        platform=platform.platform(),
        blas_threads=os.getenv("OPENBLAS_NUM_THREADS"),
        lp_diagnostics=ref.diagnostics,
        lp_runs=lp_runs,
        methods={},
    )
    rows, summary = [], [lp]
    npg_params = {}
    assert ref.policy is not None
    policies = dict(states=model.states, actions=model.actions, lp=ref.policy)
    pending_methods = deque(benchmark_methods(args))
    while pending_methods:
        name, solver, params = pending_methods.popleft()
        params["log_every"] = (
            args.admm_log_every if solver is admm_lp else args.log_every
        )
        trace, points, saved, stats = run_repeated(
            model, budgets, ref, name, solver, params, args.repeats
        )
        rows.extend(trace)
        summary.extend(points)
        policies.update({series.label: policy for series, policy in saved.items()})
        if solver is npg_pd:
            npg_params[name] = params
        audit["methods"][name] = stats
        if args.iterations == 5000:
            pending_methods.extend(plateau_controls(name, solver, params, points))
    best, audit["best_feasible_npg"] = best_feasible_npg(
        model, budgets, rows, npg_params
    )
    if best is not None:
        policies["best_feasible_npg"] = best
    rows = [output_row(row) for row in rows]
    write_csv(out / "trace.csv", rows)
    write_csv(out / "structure.csv", [output_row(row) for row in summary])
    write_json(out / "benchmark.json", audit)
    # Archive keys are fixed experiment labels and never bind NumPy’s allow_pickle option.
    np.savez_compressed(out / "policies.npz", **policies)  # pyright: ignore[reportArgumentType]
    plot_benchmark(rows, reference, out)


if __name__ == "__main__":
    main()
