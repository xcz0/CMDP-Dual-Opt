"""Compare exact and iterative solvers under two expected cumulative cost budgets."""

import json
from time import perf_counter

import numpy as np
from scipy.special import rel_entr

from icu_sepsis_cmdp.experiment_io import (
    config, parser, read_csv, read_model, write_csv, write_json,
)
from icu_sepsis_cmdp.mdp_ops import evaluate
from icu_sepsis_cmdp.plotting import plot_benchmark
from icu_sepsis_cmdp.solvers import admm_lp, alm_npg, lp_exact, npg_pd, pd_pg


def summary_row(model, name, policy, ref, budgets, status, elapsed, iterations, evaluations):
    evaluated = evaluate(model, policy)
    support = evaluated.mu > 1e-9
    counts = np.bincount(model.states[support], minlength=model.n)
    extra = np.maximum(0, counts - 1)
    visited = ref.mu > 0
    ref_weight = np.bincount(model.states, ref.mu)[model.states[visited]] / ref.mu.sum()
    kl = np.sum(ref_weight * rel_entr(ref.policy[visited], policy[visited]))
    j, c1, c2 = evaluated.J
    return dict(algorithm=name, status=status, iterations=iterations, evaluations=evaluations,
                elapsed_s=elapsed, reward=j, cost1=c1, cost2=c2, violation1=c1-budgets[0],
                violation2=c2-budgets[1], abs_reward_error=abs(j-model.r @ ref.mu),
                randomized_states=np.count_nonzero(extra), extra_actions=extra.sum(),
                kl_lp_to_policy=kl, flow_residual=np.max(abs(model.B @ evaluated.mu-model.d0)))


def main():
    cli = parser(__doc__)
    cli.add_argument("--iterations", type=int, default=600,
                     help="Updates for PD-PG and NPG-PD; ALM gets this many inner steps (rounded up)")
    cli.add_argument("--inner-steps", type=int, default=5)
    cli.add_argument("--admm-iterations", type=int, default=20_000)
    cli.add_argument("--log-every", type=int, default=10, help="Checkpoint interval in outer steps")
    cli.add_argument("--admm-log-every", type=int, default=50)
    cli.add_argument("--budget-factor", type=float, default=0.9)
    cli.add_argument("--plot-only", action="store_true")
    args = cli.parse_args()
    out = args.out_dir
    if args.plot_only:
        ref = json.loads((out / "benchmark.json").read_text())["reference"]
        plot_benchmark(read_csv(out / "trace.csv"), ref, out)
        return
    if min(args.iterations, args.inner_steps, args.admm_iterations, args.log_every,
           args.admm_log_every) < 1:
        cli.error("iteration counts and log intervals must be positive")
    model = read_model(args)
    budgets = args.budget_factor * evaluate(model, model.expert).J[1:]
    start = perf_counter()
    ref = lp_exact.solve(model, budgets, verify_dual=True)
    elapsed = perf_counter() - start
    if ref.status != "optimal":
        raise RuntimeError(f"Reference LP failed: {ref.status} {ref.diagnostics}")
    reference = dict(reward=model.r @ ref.mu, lambda1=ref.multipliers[0],
                     lambda2=ref.multipliers[1])
    checks = ("flow_residual", "budget_violation", "dual_violation", "duality_gap",
              "complementarity", "explicit_duality_gap")
    for field in checks:
        if not abs(ref.diagnostics[field]) <= 1e-7:
            raise ValueError(f"Reference LP fails {field}: {ref.diagnostics[field]}")
    summary = [summary_row(model, "LP", ref.policy, ref, budgets, ref.status, elapsed,
                           ref.diagnostics["primal_iterations"], 0)]
    if summary[0]["extra_actions"] > 2 or summary[0]["abs_reward_error"] > 1e-7:
        raise ValueError(f"LP policy recovery or support check failed: {summary[0]}")
    outer_steps = (args.iterations + args.inner_steps - 1) // args.inner_steps
    methods = [
        ("PD-PG", pd_pg, dict(max_iter=args.iterations, eta=1., dual_step=.02)),
        ("NPG-PD", npg_pd, dict(max_iter=args.iterations, eta=.5, dual_step=.02)),
        ("ALM-NPG", alm_npg, dict(max_iter=outer_steps, eta=.5, rho=.2,
                                  inner_steps=args.inner_steps)),
        ("ADMM", admm_lp, dict(max_iter=args.admm_iterations, rho=1., tol=1e-9)),
    ]
    audit = dict(config=config(args), budgets=budgets, reference=reference,
                 lp_diagnostics=ref.diagnostics, methods={})
    rows = []
    policies = dict(states=model.states, actions=model.actions, lp=ref.policy)
    for name, solver, params in methods:
        params["log_every"] = args.admm_log_every if name == "ADMM" else args.log_every
        start = perf_counter()
        result = solver.solve(model, budgets, **params)
        elapsed = perf_counter() - start
        last = result.trace[-1]
        print(f"{name}: {result.status} in {elapsed:.2f}s", flush=True)
        for record in result.trace:
            row = dict(record, algorithm=name)
            row["elapsed_s"] = row.pop("elapsed")
            rows.append(row)
            if name == "NPG-PD" and "avg_reward" in record:
                rows.append(dict(row, algorithm="NPG-PD mean", reward=row["avg_reward"],
                                 cost1=row["avg_cost1"], cost2=row["avg_cost2"],
                                 violation1=row["avg_cost1"]-budgets[0],
                                 violation2=row["avg_cost2"]-budgets[1]))
        candidates = [(name, result.policy)]
        if name == "NPG-PD":
            candidates.append(("NPG-PD mean", result.average_policy))
        for label, policy in candidates:
            summary.append(summary_row(model, label, policy, ref, budgets, result.status,
                                       elapsed, last["iteration"], last["evaluations"]))
            policies[label] = policy
        audit["methods"][name] = dict(params=params, status=result.status,
                                      diagnostics=result.diagnostics)
    write_csv(out / "trace.csv", rows)
    write_csv(out / "structure.csv", summary)
    write_json(out / "benchmark.json", audit)
    np.savez_compressed(out / "policies.npz", **policies)
    plot_benchmark(rows, reference, out)


if __name__ == "__main__":
    main()
