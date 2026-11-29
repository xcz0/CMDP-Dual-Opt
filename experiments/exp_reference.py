"""Compare the safe clinician, clinical LP and trajectory-KL EXP at one budget point."""

import clarabel
import numpy as np

from icu_sepsis_cmdp.experiment_io import config, parser, read_model, write_json
from icu_sepsis_cmdp.mdp_ops import evaluate
from icu_sepsis_cmdp.solvers import exp_cone_solver, lp_exact


def main():
    cli = parser(__doc__)
    cli.add_argument("--budget-factor", type=float, default=0.9)
    cli.add_argument("--kl-budget", type=float, default=1.0, help="nats per episode")
    args = cli.parse_args()
    if args.gamma != 1:
        cli.error("trajectory KL requires --gamma 1")
    if not np.isfinite(args.kl_budget) or args.kl_budget < 0:
        cli.error("--kl-budget must be finite and nonnegative")
    if not np.isfinite(args.budget_factor) or args.budget_factor < 0:
        cli.error("--budget-factor must be finite and nonnegative")
    model = read_model(args)
    expert = evaluate(model, model.expert)
    budgets = args.budget_factor * expert.cost_returns
    lp = lp_exact.solve(model, budgets)
    exp = exp_cone_solver.solve(model, budgets, kl_budget=args.kl_budget)
    lp_row = {"status": lp.status}
    if lp.policy is not None:
        lp_row.update(
            exp_cone_solver.policy_metrics(
                model, evaluate(model, lp.policy), budgets, args.kl_budget
            )
        )
        # At tau_hard=0 the clinical LP can visit a zero-prior action.
        if np.isposinf(lp_row["trajectory_kl"]):
            lp_row.update(
                trajectory_kl="Infinity",
                budget_violation="Infinity",
                budget_deviations=[*lp_row["budget_deviations"][:2], "Infinity"],
            )
    report = {
        "config": {**config(args), "clarabel": clarabel.__version__},
        "safe_pairs": len(model.states),
        "clinical_budgets": budgets,
        "kl_budget": args.kl_budget,
        "safe_expert": exp_cone_solver.policy_metrics(
            model, expert, budgets, args.kl_budget
        ),
        "lp": lp_row,
        "exp": {
            "status": exp.status,
            "budget_multipliers": exp.budget_multipliers,
            **exp.diagnostics,
        },
    }
    output = args.out_dir / "exp_reference.json"
    write_json(output, report)
    arrays = dict(states=model.states, actions=model.actions, status=exp.status)
    if exp.status == "optimal":
        arrays.update(policy=exp.policy, edge_occupancy=exp.edge_occupancy)
    np.savez_compressed(args.out_dir / "exp_reference.npz", **arrays)
    print(f"EXP {exp.status} ({output})")
    if exp.status not in ("infeasible", "optimal") or lp.status not in (
        "infeasible",
        "optimal",
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
