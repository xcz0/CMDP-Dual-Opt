"""Compare the safe clinician, clinical LP, and trajectory-KL EXP at one budget point."""

import argparse
from typing import Any

import numpy as np

from icu_sepsis_cmdp import evaluate, policy_structure
from icu_sepsis_cmdp.solvers.exp import (
    cone_exact as exp_cone_solver,
    policy_metrics,
    slater_witness,
)
from icu_sepsis_cmdp.solvers.lp import exact as lp_exact

from .common import (
    CommandSpec,
    add_budget_factor,
    nonnegative_float,
    read_model,
    require_undiscounted,
    run_config,
    run_standalone,
    write_json,
    write_npz,
)


def add_arguments(cli: argparse.ArgumentParser) -> None:
    add_budget_factor(cli)
    cli.add_argument(
        "--kl-budget", type=nonnegative_float, default=1.0, help="nats per episode"
    )


def run(args: argparse.Namespace, cli: argparse.ArgumentParser) -> None:
    require_undiscounted(args, cli)
    model = read_model(args)
    expert = evaluate(model, model.expert)
    budgets = args.budget_factor * expert.cost_returns
    lp = lp_exact.solve(model, budgets)
    exp = exp_cone_solver.solve(model, budgets, kl_budget=args.kl_budget)

    lp_row: dict[str, Any] = {"status": lp.status}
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

    slater, witness_arrays = slater_witness(model, budgets, kl_budget=args.kl_budget)
    exp_row: dict[str, Any] = dict(
        status=exp.status, budget_multipliers=exp.budget_multipliers, **exp.diagnostics
    )
    if exp.edge_occupancy is not None:
        exp_row["structure"] = policy_structure(model, exp.edge_occupancy)

    report = {
        "config": run_config(args, with_clarabel=True),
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

    arrays: dict[str, Any] = dict(
        states=model.states, actions=model.actions, status=exp.status
    )
    if exp.status == "optimal":
        arrays.update(policy=exp.policy, edge_occupancy=exp.edge_occupancy)
    arrays.update(exp.certificate_arrays)
    arrays.update(witness_arrays)
    write_npz(args.out_dir / "exp_reference.npz", arrays)

    print(f"EXP {exp.status} ({output})")
    if exp.status not in ("infeasible", "optimal") or lp.status not in (
        "infeasible",
        "optimal",
    ):
        raise SystemExit(1)


SPEC = CommandSpec(
    name="reference",
    help="Compare safe clinician, clinical LP, and trajectory-KL EXP with certificates.",
    add_arguments=add_arguments,
    run=run,
)

if __name__ == "__main__":
    run_standalone(SPEC)
