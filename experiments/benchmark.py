"""Compare exact and iterative solvers under two expected cumulative cost budgets."""

import json
import os
import platform
from collections import deque
from statistics import median
from time import perf_counter

import numpy as np
from scipy.special import rel_entr

from icu_sepsis_cmdp.experiment_io import (
    config, parser, read_csv, read_model, write_csv, write_json,
)
from icu_sepsis_cmdp.mdp_ops import evaluate, fixed_price_dual
from icu_sepsis_cmdp.plotting import plot_benchmark
from icu_sepsis_cmdp.solvers import admm_lp, alm_npg, lp_exact, npg_pd, pd_pg


def summary_row(model, name, policy, ref, budgets, status, elapsed, iterations, evaluations):
    evaluated = evaluate(model, policy)
    support = evaluated.edge_occupancy > 1e-9
    counts = np.bincount(model.states[support], minlength=model.n)
    extra = np.maximum(0, counts - 1)
    visited = ref.edge_occupancy > 0
    ref_weight = np.bincount(model.states, ref.edge_occupancy)[model.states[visited]] / ref.edge_occupancy.sum()
    kl = np.sum(ref_weight * rel_entr(ref.policy[visited], policy[visited]))
    j, c1, c2 = evaluated.returns
    return dict(algorithm=name, status=status, iterations=iterations, evaluations=evaluations,
                elapsed_s=elapsed, reward=j, cost1=c1, cost2=c2, violation1=c1-budgets[0],
                violation2=c2-budgets[1], abs_reward_error=abs(j-model.r @ ref.edge_occupancy),
                randomized_states=np.count_nonzero(extra), extra_actions=extra.sum(),
                kl_lp_to_policy=kl, flow_residual=np.max(abs(model.B @ evaluated.edge_occupancy-model.d0)))


TIMES = ("init_s", "core_s", "diagnostic_s", "elapsed_s")
VARIANTS = {"last": "", "avg": " mean", "tail": " tail"}
METRICS = ("reward", "cost1", "cost2")
FEAS_TOL = 1e-8


def _checkpoint_rows(record, name, budgets, optimum, dual_value, prices, bellman_residual):
    """Expand a solver record into one trace row per reported policy variant."""
    common = {key: value for key, value in record.items() if not key.startswith(("avg_", "tail_"))}
    rows = {}
    for variant, suffix in VARIANTS.items():
        prefix = "" if variant == "last" else f"{variant}_"
        if prefix + "reward" not in record:
            continue
        reward, cost1, cost2 = (record[prefix + metric] for metric in METRICS)
        violation1, violation2 = cost1 - budgets[0], cost2 - budgets[1]
        rows[variant] = dict(
            common, algorithm=name + suffix, reward=reward, cost1=cost1, cost2=cost2,
            violation1=violation1, violation2=violation2,
            feasible=bool(max(violation1, violation2) <= FEAS_TOL),
            dual_value=dual_value, duality_gap=dual_value - reward,
            dual_suboptimality=dual_value - optimum, dual_lambda1=prices[0],
            dual_lambda2=prices[1], bellman_residual=bellman_residual,
        )
    return rows


def _checked_summary(model, policy, ref, budgets, status, row):
    """Re-evaluate the saved policy against the metrics recorded by the solver."""
    summary = summary_row(model, row["algorithm"], policy, ref, budgets, status,
                          0.0, row["iteration"], row["evaluations"])
    actual = [summary[key] for key in METRICS]
    expected = [row[key] for key in METRICS]
    if not np.allclose(actual, expected, atol=1e-9, rtol=0):
        raise ValueError(f"Occupancy recovery disagrees at {row['algorithm']} step {row['iteration']}")
    summary.update(updates=row["updates"], duality_gap=row["dual_value"] - summary["reward"],
                   feasible=row["feasible"])
    return summary


def run_method(model, budgets, ref, name, solver, params):
    start = perf_counter()
    result = solver.solve(model, budgets, **params)
    optimum = float(model.r @ ref.edge_occupancy)
    rows, summaries, policies = [], {}, {}
    edges = None
    benchmark_diagnostic_s = 0.0
    for record in result.trace:
        tick = perf_counter()
        prices = np.maximum([record["lambda1"], record["lambda2"]], 0.0)
        upper, edges, residual = fixed_price_dual(model, budgets, prices, edges)
        if upper < optimum - 1e-9:
            raise ValueError(f"Dual value below reference at {name}: {upper}")

        iteration = record["iteration"]
        final = iteration == result.trace[-1]["iteration"]
        saved = result.checkpoints.get(iteration, {})
        if final and not saved:
            saved = {"last": result.policy}
        checkpoint = _checkpoint_rows(record, name, budgets, optimum, upper, prices, residual)
        for variant, row in checkpoint.items():
            if variant in saved:
                label = row["algorithm"]
                summaries[label, iteration] = _checked_summary(
                    model, saved[variant], ref, budgets, result.status, row
                )
                if final:
                    policies[label] = saved[variant]

        benchmark_diagnostic_s += perf_counter() - tick
        for row in checkpoint.values():
            row["elapsed_s"] = row.pop("elapsed") + benchmark_diagnostic_s
            row["diagnostic_s"] += benchmark_diagnostic_s
            summary = summaries.get((row["algorithm"], iteration))
            if summary is not None:
                summary.update({key: row[key] for key in TIMES})
            rows.append(row)

    timing = {key: rows[-1][key] for key in TIMES}
    timing["elapsed_s"] = perf_counter() - start
    diagnostics = dict(result.diagnostics, **timing, status=result.status)
    return rows, list(summaries.values()), policies, diagnostics


def _median_times(records):
    return {key: median(record[key] for record in records) for key in TIMES}


def run_repeated(model, budgets, ref, name, solver, params, repeats):
    traces, summaries, timings = [], [], []
    for repeat in range(1, repeats + 1):
        trace, summary, policies, diagnostics = run_method(model, budgets, ref, name, solver, params)
        traces.append(trace)
        summaries.append(summary)
        timings.append(diagnostics)
        print(f"{name} {repeat}/{repeats}: {diagnostics['status']}, "
              f"{diagnostics['core_s']:.2f}s core", flush=True)

    for runs in (traces, summaries):
        for corresponding_rows in zip(*runs, strict=True):
            corresponding_rows[-1].update(_median_times(corresponding_rows))
    audit = dict(params=params, runs=timings, diagnostics=dict(diagnostics, **_median_times(timings)))
    return trace, summary, policies, audit


def run_reference(model, budgets, repeats):
    """Time primal HiGHS separately from all independent reference checks."""
    runs = []
    for _ in range(repeats):
        start = perf_counter()
        ref = lp_exact.solve(model, budgets, verify_dual=True)
        if ref.status != "optimal":
            raise RuntimeError(f"Reference LP failed: {ref.status} {ref.diagnostics}")
        for key in ("flow_residual", "budget_violation", "dual_violation", "duality_gap",
                    "complementarity", "explicit_duality_gap"):
            if not abs(ref.diagnostics[key]) <= 1e-7:
                raise ValueError(f"Reference LP fails {key}: {ref.diagnostics[key]}")
        upper, _, residual = fixed_price_dual(model, budgets, np.maximum(ref.budget_multipliers, 0))
        reference = dict(reward=model.r @ ref.edge_occupancy, lambda1=ref.budget_multipliers[0],
                         lambda2=ref.budget_multipliers[1], dual_value=upper, bellman_residual=residual)
        if abs(upper-reference["reward"]) > 1e-8:
            raise ValueError("LP and fixed-price policy iteration disagree")
        lp = summary_row(model, "LP", ref.policy, ref, budgets, ref.status, 0.,
                         ref.diagnostics["primal_iterations"], 0)
        lp.update(feasible=max(lp["violation1"], lp["violation2"]) <= FEAS_TOL,
                  duality_gap=upper-lp["reward"])
        if not lp["feasible"] or lp["extra_actions"] > 2 or lp["abs_reward_error"] > 1e-7:
            raise ValueError("LP policy recovery or support check failed")
        elapsed = perf_counter() - start
        init_s, core_s = ref.diagnostics["primal_setup_s"], ref.diagnostics["primal_highs_s"]
        runs.append(dict(ref.diagnostics, elapsed_s=elapsed, init_s=init_s, core_s=core_s,
                         diagnostic_s=elapsed-init_s-core_s))
    for key in runs[0]:
        if key.endswith("_s"):
            ref.diagnostics[key] = median(run[key] for run in runs)
    lp.update({key: ref.diagnostics[key] for key in TIMES})
    return ref, reference, lp, runs


def _split_variant_label(label):
    for variant, suffix in VARIANTS.items():
        if suffix and label.endswith(suffix):
            return label.removesuffix(suffix), variant
    return label, "last"


def best_feasible_npg(model, budgets, rows, methods):
    """Recover the highest-reward feasible NPG checkpoint for the policy archive."""
    candidates = (r for r in rows if r["algorithm"].startswith("NPG-PD")
                  and max(float(r["violation1"]), float(r["violation2"])) <= FEAS_TOL)
    best = max(candidates, key=lambda r: float(r["reward"]), default=None)
    if best is None:
        return None, None
    name = best["algorithm"]
    method, variant = _split_variant_label(name)
    step = int(best["iteration"])
    # Replaying the winner is outside all reported solver timings.
    params = dict(methods[method]["params"], max_iter=max(step, 1), log_every=max(step, 1),
                  checkpoints=(step,))
    result = npg_pd.solve(model, budgets, **params)
    policy = result.checkpoints[step][variant]
    j = evaluate(model, policy).returns
    if (max(j[1:] - budgets) > FEAS_TOL or
            not np.allclose(j, [float(best[k]) for k in METRICS],
                            rtol=0, atol=1e-9)):
        raise ValueError("Reconstructed best feasible NPG policy disagrees with its checkpoint")
    return policy, dict(algorithm=name, updates=step, reward=j[0], cost1=j[1], cost2=j[2],
                        duality_gap=float(best["duality_gap"]))


def admm_penalty_scan(model, budgets, limit):
    rows = []
    for alpha, rho in ((1., 4.), (1., .25), (1.6, 4.), (1.6, .25), (1., 2.), (1., .5)):
        result = admm_lp.solve(model, budgets, max_iter=limit, log_every=limit,
                               alpha=alpha, rho=rho, tol=1e-9)
        last = result.trace[-1]
        rows.append(dict(alpha=alpha, rho=rho, iterations=last["iteration"], status=result.status,
                         **{k: last[k] for k in ("primal_residual", "dual_residual",
                                                 "violation1", "violation2")}))
    return rows


def benchmark_methods(args):
    methods = [("PD-PG", pd_pg, dict(max_iter=min(600, args.iterations), eta=1., dual_step=.02))]
    milestones = sorted({k for k in (600, 3000, args.iterations) if k <= args.iterations})
    for normalize in (False, True):
        label = " normalized" if normalize else ""
        methods.append(("NPG-PD"+label, npg_pd, dict(max_iter=args.iterations, eta=.5,
                        dual_step=.02, normalize=normalize, checkpoints=milestones)))
        inner = args.inner_steps
        methods.append(("ALM-NPG"+label, alm_npg, dict(max_iter=(args.iterations+inner-1)//inner,
                        eta=.5, rho=.2, inner_steps=inner, normalize=normalize,
                        checkpoints=sorted({(k+inner-1)//inner for k in milestones}))))
    for label, alpha, adaptive in (("ADMM", 1., False), ("ADMM relaxed", 1.6, False),
                                    ("ADMM adaptive", 1.6, True)):
        methods.append((label, admm_lp, dict(max_iter=args.admm_iterations, rho=1., tol=1e-9,
                                             alpha=alpha, adaptive=adaptive)))
    methods.append(("ADMM rho=4", admm_lp, dict(max_iter=args.admm_iterations, rho=4.,
                                               tol=1e-9, alpha=1., adaptive=False)))
    return methods


def plateau_controls(name, solver, params, points):
    """Vary one step size only if the base run stalls above 0.1 percentage point."""
    if name not in ("NPG-PD normalized", "ALM-NPG normalized"):
        return []
    last = {row["updates"]: row for row in points if row["algorithm"] == name}
    if 3000 not in last or 5000 not in last:
        return []
    progress = abs(last[5000]["reward"] - last[3000]["reward"])
    if last[5000]["abs_reward_error"] <= .001 or progress >= .001:
        return []
    controls = []
    for key in ("eta", "dual_step" if solver is npg_pd else "rho"):
        for factor in (.5, 2.):
            controls.append((f"{name} {key} x{factor}", solver, {**params, key: params[key]*factor}))
    return controls


def main():
    cli = parser(__doc__)
    cli.add_argument("--iterations", type=int, default=5000, help="Maximum natural-gradient updates")
    cli.add_argument("--inner-steps", type=int, default=5)
    cli.add_argument("--admm-iterations", type=int, default=20_000)
    cli.add_argument("--log-every", type=int, default=50, help="Checkpoint interval in outer steps")
    cli.add_argument("--admm-log-every", type=int, default=50)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--budget-factor", type=float, default=0.9)
    cli.add_argument("--admm-penalty-scan", action="store_true",
                     help="Run the supplemental six-point ADMM penalty comparison only")
    cli.add_argument("--plot-only", action="store_true")
    args = cli.parse_args()
    out = args.out_dir
    if args.plot_only:
        ref = json.loads((out / "benchmark.json").read_text())["reference"]
        plot_benchmark(read_csv(out / "trace.csv"), ref, out)
        return
    if min(args.iterations, args.inner_steps, args.admm_iterations, args.repeats,
           args.log_every, args.admm_log_every) < 1:
        cli.error("iteration counts, repeats and log intervals must be positive")
    start = perf_counter()
    model = read_model(args)
    load_s = perf_counter() - start
    budgets = args.budget_factor * evaluate(model, model.expert).cost_returns
    if args.admm_penalty_scan:
        write_csv(out / "admm_penalty_probe.csv", admm_penalty_scan(model, budgets, args.admm_iterations))
        return
    ref, reference, lp, lp_runs = run_reference(model, budgets, args.repeats)

    audit = dict(config=config(args), budgets=budgets, reference=reference, model_load_s=load_s,
                 model_matrix_s=model.audit["model_matrix_s"], platform=platform.platform(),
                 blas_threads=os.getenv("OPENBLAS_NUM_THREADS"),
                 lp_diagnostics=ref.diagnostics, lp_runs=lp_runs, methods={})
    rows, summary = [], [lp]
    policies = dict(states=model.states, actions=model.actions, lp=ref.policy)
    pending_methods = deque(benchmark_methods(args))
    while pending_methods:
        name, solver, params = pending_methods.popleft()
        params["log_every"] = args.admm_log_every if solver is admm_lp else args.log_every
        trace, points, saved, stats = run_repeated(model, budgets, ref, name, solver, params, args.repeats)
        rows.extend(trace)
        summary.extend(points)
        policies.update(saved)
        audit["methods"][name] = stats
        if args.iterations == 5000:
            pending_methods.extend(plateau_controls(name, solver, params, points))
    best, audit["best_feasible_npg"] = best_feasible_npg(model, budgets, rows, audit["methods"])
    if best is not None:
        policies["best_feasible_npg"] = best
    write_csv(out / "trace.csv", rows)
    write_csv(out / "structure.csv", summary)
    write_json(out / "benchmark.json", audit)
    np.savez_compressed(out / "policies.npz", **policies)
    plot_benchmark(rows, reference, out)


if __name__ == "__main__":
    main()
