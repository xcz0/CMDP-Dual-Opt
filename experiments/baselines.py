"""Clinical baselines and LP budget points for the audit and Pareto scan."""

import numpy as np

from icu_sepsis_cmdp.core import evaluate
from icu_sepsis_cmdp.solvers.lp import exact as lp_exact


def baseline_rows(model):
    uniform = 1 / np.bincount(model.states)[model.states]
    unconstrained = lp_exact.solve(model, budgets=None, verify_dual=False)
    if unconstrained.status != "optimal":
        raise RuntimeError(f"Unconstrained LP failed: {unconstrained.diagnostics}")
    baselines = [
        ("Raw expert", model.raw_metrics),
        ("Safe expert", evaluate(model, model.expert).returns),
        ("Safe uniform", evaluate(model, uniform).returns),
        ("Reward optimum", evaluate(model, unconstrained.policy).returns),
    ]
    return [
        dict(name=name, reward=j[0], cost1=j[1], cost2=j[2]) for name, j in baselines
    ]


def budget_point(model, budgets):
    """LP outcome shared by the audit and the Pareto grid."""
    result = lp_exact.solve(model, budgets, verify_dual=False)
    row = dict(d1=budgets[0], d2=budgets[1], status=result.status)
    if result.status == "optimal":
        assert result.budget_multipliers is not None
        row.update(
            reward=model.r @ result.edge_occupancy,
            lambda1=result.budget_multipliers[0],
            lambda2=result.budget_multipliers[1],
        )
    elif result.status != "infeasible":
        raise RuntimeError(result.diagnostics)
    return row
