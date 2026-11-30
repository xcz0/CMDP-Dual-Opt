"""Compare last iterates of policy-space NPG-PD and occupancy ADMM under LP and EXP."""

from pathlib import Path

import numpy as np

from icu_sepsis_cmdp.experiment_io import (
    config,
    parser,
    read_model,
    write_csv,
    write_json,
)
from icu_sepsis_cmdp.mdp_ops import (
    evaluate,
    fixed_price_dual,
    trajectory_kl,
    trajectory_kl_dual,
)
from icu_sepsis_cmdp.plotting import plot_exp_benchmark
from icu_sepsis_cmdp.solvers import (
    admm_exp,
    admm_lp,
    exp_cone_solver,
    lp_exact,
    npg_pd,
    npg_pd_exp,
)

FEAS_TOL = 1e-8


def checkpoint_rows(model, limits, optimum, problem, method, result):
    warm = None
    for record in result.trace:
        prices = np.array([record["lambda1"], record["lambda2"]])
        if problem == "EXP":
            prices = np.r_[prices, record["tau"]]
            dual = trajectory_kl_dual(model, limits, np.maximum(prices, 0))
            upper, residual = dual.objective, dual.bellman_residual
        else:
            upper, warm, residual = fixed_price_dual(
                model, limits, np.maximum(prices, 0), warm
            )
        if upper < optimum - FEAS_TOL:
            raise ValueError(f"{problem} {method}: Bellman bound below reference")
        for variant, prefix in (("last", ""), ("avg", "avg_"), ("tail", "tail_")):
            if prefix + "reward" not in record:
                continue
            reward = record[prefix + "reward"]
            costs = [record[prefix + k] for k in ("cost1", "cost2")]
            if problem == "EXP":
                costs.append(record[prefix + "trajectory_kl"])
            deviations = costs - limits
            row = dict(
                problem=problem,
                method=method,
                variant=variant,
                iteration=record["iteration"],
                reward=reward,
                reward_error=reward - optimum,
                cost1=costs[0],
                cost2=costs[1],
                violation1=deviations[0],
                violation2=deviations[1],
                lambda1=prices[0],
                lambda2=prices[1],
                feasible=bool(deviations.max() <= FEAS_TOL),
                dual_value=upper,
                duality_gap=upper - reward,
                bellman_residual=residual,
            )
            if problem == "EXP":
                row.update(
                    trajectory_kl=costs[2], violation_kl=deviations[2], tau=prices[2]
                )
            for key in ("primal_residual", "dual_residual"):
                if key in record:
                    row[key] = record[key]
            yield row


def summarize(model, result, rows, problem, arrays, key):
    variants = {
        "last": result.policy,
        "avg": result.average_policy,
        "tail": result.tail_policy,
    }
    endpoints = {}
    for variant, policy in variants.items():
        if policy is None:
            continue
        arrays[key + "_" + variant] = policy
        ev = evaluate(model, policy)
        row = next(r for r in reversed(rows) if r["variant"] == variant)
        np.testing.assert_allclose(
            ev.returns,
            [row[k] for k in ("reward", "cost1", "cost2")],
            atol=1e-9,
            rtol=0,
        )
        if problem == "EXP":
            np.testing.assert_allclose(
                trajectory_kl(model, ev.edge_occupancy),
                row["trajectory_kl"],
                atol=1e-9,
                rtol=0,
            )
        endpoints[variant] = row
    last = [r for r in rows if r["variant"] == "last"]
    tail = last[-max(1, int(np.ceil(len(last) * 0.1))) :]
    fields = ["violation1", "violation2"] + (
        ["violation_kl"] if problem == "EXP" else []
    )
    deviations = np.array([[r[k] for k in fields] for r in tail])
    return dict(
        status=result.status,
        endpoints=endpoints,
        diagnostics=result.diagnostics,
        final_window=dict(
            first_iteration=tail[0]["iteration"],
            checkpoints=len(tail),
            max_excess=np.maximum(0, deviations.max(axis=0)),
            peak_to_peak=np.ptp(deviations, axis=0),
        ),
    )


def main():
    cli = parser(__doc__)
    cli.set_defaults(out_dir=Path("results/module3"))
    cli.add_argument("--budget-factor", type=float, default=0.9)
    cli.add_argument("--kl-budget", type=float, default=1.0)
    cli.add_argument("--iterations", type=int, default=5000)
    cli.add_argument("--admm-iterations", type=int, default=20_000)
    cli.add_argument("--log-every", type=int, default=50)
    args = cli.parse_args()
    if (
        args.gamma != 1
        or not np.isfinite([args.budget_factor, args.kl_budget]).all()
        or min(args.budget_factor, args.kl_budget) < 0
    ):
        cli.error("requires gamma=1 and finite nonnegative budgets")
    if min(args.iterations, args.admm_iterations, args.log_every) < 1:
        cli.error("iteration counts and log interval must be positive")
    model = read_model(args)
    budgets = args.budget_factor * evaluate(model, model.expert).cost_returns
    limits = np.r_[budgets, args.kl_budget]
    refs = {
        "LP": lp_exact.solve(model, budgets),
        "EXP": exp_cone_solver.solve(model, budgets, kl_budget=args.kl_budget),
    }
    rows, methods, references = [], {}, {}
    arrays = dict(states=model.states, actions=model.actions)
    for problem, ref in refs.items():
        references[problem] = dict(status=ref.status, prices=ref.budget_multipliers)
        if ref.policy is None:
            continue
        optimum = evaluate(model, ref.policy).reward_return
        references[problem]["reward"] = optimum
        arrays[problem + "_reference"] = ref.policy
        exp = problem == "EXP"
        extra = dict(kl_budget=args.kl_budget) if exp else {}
        options = dict(max_iter=args.iterations, eta=0.5, dual_step=0.02)
        if exp:
            options["kl_step"] = 0.02
        solvers = (
            ("NPG-PD", npg_pd_exp if exp else npg_pd, options),
            (
                "ADMM",
                admm_exp if exp else admm_lp,
                dict(max_iter=args.admm_iterations, rho=1.0, alpha=1.0, tol=1e-9),
            ),
        )
        for method, solver, params in solvers:
            key = problem + "_" + method
            params = dict(params, log_every=args.log_every, **extra)
            result = solver.solve(model, budgets, **params)
            if exp and args.kl_budget == 0:
                methods[key] = dict(
                    status=result.status, params=params, analytic=result.diagnostics
                )
                arrays[key + "_last"] = result.policy
                continue
            points = list(
                checkpoint_rows(
                    model, limits if exp else budgets, optimum, problem, method, result
                )
            )
            methods[key] = summarize(model, result, points, problem, arrays, key)
            methods[key]["params"] = params
            rows.extend(points)
            print(
                f"{key} {result.status}, {points[-1]['iteration']} updates", flush=True
            )
    report = dict(
        config=config(args),
        safe_pairs=len(model.r),
        budgets=limits,
        feasibility_tolerance=FEAS_TOL,
        references=references,
        methods=methods,
    )
    write_json(args.out_dir / "benchmark.json", report)
    write_csv(args.out_dir / "trace.csv", rows)
    np.savez_compressed(args.out_dir / "policies.npz", **arrays)
    plot_exp_benchmark(rows, references, args.out_dir)
    if any(ref.status not in ("optimal", "infeasible") for ref in refs.values()):
        raise SystemExit("Reference solver failed; see benchmark.json")


if __name__ == "__main__":
    main()
