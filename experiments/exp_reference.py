"""Compare the safe clinician, clinical LP and trajectory-KL EXP at one budget point."""

import clarabel
import numpy as np

from icu_sepsis_cmdp.core import OCCUPANCY_THRESHOLD, active_action_counts, evaluate
from icu_sepsis_cmdp.solvers.exp import cone_exact as exp_cone_solver
from icu_sepsis_cmdp.solvers.exp.common import policy_metrics
from icu_sepsis_cmdp.solvers.lp import exact as lp_exact

if __package__:
    from .cli import config, parser, read_model
    from .files import write_json
else:  # Direct script execution.
    from cli import config, parser, read_model
    from files import write_json


def policy_structure(model, occupancy):
    counts = active_action_counts(model, occupancy)
    return dict(
        occupancy_threshold=OCCUPANCY_THRESHOLD,
        randomized_states=int(np.count_nonzero(counts > 1)),
        extra_actions=int(np.maximum(counts - 1, 0).sum()),
    )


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
            policy_metrics(model, evaluate(model, lp.policy), budgets, args.kl_budget)
        )
        # At tau_hard=0 the clinical LP can visit a zero-prior action.
        if np.isposinf(lp_row["trajectory_kl"]):
            lp_row.update(
                trajectory_kl="Infinity",
                budget_violation="Infinity",
                budget_deviations=[*lp_row["budget_deviations"][:2], "Infinity"],
            )
    if lp.edge_occupancy is not None:
        lp_row["structure"] = policy_structure(model, lp.edge_occupancy)
    slater, witness_arrays = exp_cone_solver.slater_witness(
        model, budgets, kl_budget=args.kl_budget
    )
    exp_row = dict(
        status=exp.status, budget_multipliers=exp.budget_multipliers, **exp.diagnostics
    )
    if exp.edge_occupancy is not None:
        exp_row["structure"] = policy_structure(model, exp.edge_occupancy)
    report = {
        "config": {**config(args), "clarabel": clarabel.__version__},
        "safe_pairs": len(model.states),
        "clinical_budgets": budgets,
        "kl_budget": args.kl_budget,
        "safe_expert": policy_metrics(model, expert, budgets, args.kl_budget),
        "lp": lp_row,
        "exp": exp_row,
        "slater": slater,
    }
    output = args.out_dir / "exp_reference.json"
    write_json(output, report)
    arrays = dict(states=model.states, actions=model.actions, status=exp.status)
    if exp.status == "optimal":
        arrays.update(policy=exp.policy, edge_occupancy=exp.edge_occupancy)
    arrays.update(exp.certificate_arrays)
    arrays.update(witness_arrays)
    np.savez_compressed(args.out_dir / "exp_reference.npz", **arrays)
    print(f"EXP {exp.status} ({output})")
    if exp.status not in ("infeasible", "optimal") or lp.status not in (
        "infeasible",
        "optimal",
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
