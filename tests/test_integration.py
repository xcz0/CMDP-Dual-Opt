"""End-to-end checks on synthetic ICU-Sepsis tables."""

import numpy as np
from numpy.testing import assert_allclose

from icu_sepsis_cmdp.core import evaluate, trajectory_kl
from icu_sepsis_cmdp.data import load_model
from icu_sepsis_cmdp.solvers import exp as exp_solvers
from icu_sepsis_cmdp.solvers import lp as lp_solvers


def test_loaded_model_clinical_and_trajectory_optima(make_loader_dir):
    root, transitions = make_loader_dir()
    transitions[0, 15, [2, 3]] = [0.5, 0.5]  # Equal death and survival probability.
    np.savetxt(
        root / "transitionFunction.csv", transitions.reshape(-1, 5), delimiter=","
    )
    model = load_model(root).model
    budgets = np.array([0.7, 0.75])
    radius = 0.05
    lp = lp_solvers.solve_exact(model, budgets)
    exp = exp_solvers.solve_exact(model, budgets, kl_budget=radius)

    # For p = policy(3 | 0), reward = 0.7 + 0.3p and dose = 0.5 + 0.3p.
    for result, reward, dose in ((lp, 0.95, 0.75), (exp, 0.88082299, 0.68082299)):
        assert result.status == "optimal", result.diagnostics
        ev = evaluate(model, result.solutions["last"].policy)
        assert_allclose(ev.returns, [reward, 0.6, dose], atol=1e-8, rtol=0)
        assert np.all(ev.cost_returns <= budgets + 1e-8)
        assert_allclose(
            ev.edge_occupancy, result.solutions["last"].edge_occupancy, atol=1e-8
        )
        assert_allclose(model.B @ ev.edge_occupancy, model.d0, atol=1e-8)
        kl = trajectory_kl(model, ev.edge_occupancy)
        if result is exp:
            assert_allclose(kl, radius, atol=1e-8, rtol=0)
        else:
            assert kl > radius
