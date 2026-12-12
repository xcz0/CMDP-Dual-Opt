"""Compare the safe clinician, clinical LP, and trajectory-KL EXP at one budget point."""

from pathlib import Path
from typing import Any

import numpy as np
import typer

from icu_sepsis_cmdp.core import evaluate, policy_structure
from icu_sepsis_cmdp.solvers import exp as exp_solvers
from icu_sepsis_cmdp.solvers import lp as lp_solvers
from icu_sepsis_cmdp.solvers.exp import policy_metrics, slater_witness

from .common import (
    BudgetFactorOption,
    KlBudgetOption,
    ModelOptions,
    read_model,
    require_undiscounted,
    run_config,
    write_json,
    write_npz,
)


def run(
    ctx: typer.Context,
    out_dir: Path = Path("results"),
    budget_factor: BudgetFactorOption = 0.9,
    kl_budget: KlBudgetOption = 1.0,
) -> None:
    """Compare safe clinician, clinical LP, and trajectory-KL EXP with certificates."""
    opts: ModelOptions = ctx.obj
    require_undiscounted(opts.gamma)
    model = read_model(opts).model
    expert = evaluate(model, model.expert)
    budgets = budget_factor * expert.cost_returns
    lp = lp_solvers.solve_exact(model, budgets)
    exp = exp_solvers.solve_exact(model, budgets, kl_budget=kl_budget)

    lp_row: dict[str, Any] = {"status": lp.status}
    if lp_solution := lp.solutions.get("last"):
        lp_row.update(
            policy_metrics(
                model, evaluate(model, lp_solution.policy), budgets, kl_budget
            )
        )
        # At tau_hard=0 the clinical LP can visit a zero-prior action.
        if np.isposinf(lp_row["trajectory_kl"]):
            lp_row.update(
                trajectory_kl="Infinity",
                budget_violation="Infinity",
                budget_deviations=[*lp_row["budget_deviations"][:2], "Infinity"],
            )
        lp_row["structure"] = policy_structure(model, lp_solution.edge_occupancy)

    slater, witness_arrays = slater_witness(model, budgets, kl_budget=kl_budget)
    exp_row: dict[str, Any] = dict(
        status=exp.status, budget_multipliers=exp.budget_multipliers, **exp.diagnostics
    )
    if "last" in exp.solutions:
        exp_row["structure"] = policy_structure(
            model, exp.solutions["last"].edge_occupancy
        )

    report = {
        "config": run_config(
            opts,
            out_dir=out_dir,
            with_clarabel=True,
            budget_factor=budget_factor,
            kl_budget=kl_budget,
        ),
        "safe_pairs": len(model.states),
        "clinical_budgets": budgets,
        "kl_budget": kl_budget,
        "safe_expert": policy_metrics(model, expert, budgets, kl_budget),
        "lp": lp_row,
        "exp": exp_row,
        "slater": slater,
    }
    output = out_dir / "exp_reference.json"
    write_json(output, report)

    arrays: dict[str, Any] = dict(
        states=model.states, actions=model.actions, status=exp.status
    )
    if exp.status == "optimal":
        arrays.update(
            policy=exp.solutions["last"].policy,
            edge_occupancy=exp.solutions["last"].edge_occupancy,
        )
    arrays.update(exp.certificate_arrays)
    arrays.update(witness_arrays)
    write_npz(out_dir / "exp_reference.npz", arrays)

    print(f"EXP {exp.status} ({output})")
    if exp.status not in ("infeasible", "optimal") or lp.status not in (
        "infeasible",
        "optimal",
    ):
        raise typer.Exit(code=1)
