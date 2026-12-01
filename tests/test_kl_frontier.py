"""Trajectory KL frontier regression tests with two reachable states and four safe actions."""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from icu_sepsis_cmdp.mdp_ops import evaluate
from icu_sepsis_cmdp.solvers import exp_cone_solver, lp_exact
from test_cmdp import make_model


def two_state_model():
    return make_model(
        [0, 0, 1, 1],
        [0, 3, 0, 3],
        np.zeros((4, 2)),
        [0.1, 0.9, 0.2, 0.7],
        [[1, 0, 0, 0], [0, 0, 1, 0]],
        [0.25, 0.75],
        [0.8, 0.2, 0.8, 0.2],
    )


def test_local_caps_condition_on_visits_and_preserve_dual():
    model = two_state_model()
    budgets = 0.9 * evaluate(model, model.expert).cost_returns
    caps = {(0, 3): 0.3, (1, 3): 0.6}
    result = lp_exact.solve(model, budgets, action_caps=caps)
    assert result.status == "optimal"
    assert_allclose(result.policy, [0.7, 0.3, 0.4, 0.6])
    assert_allclose(result.edge_occupancy, result.policy * model.d0[model.states])
    expected = 0.25 * (0.1 + 0.8 * 0.3) + 0.75 * (0.2 + 0.5 * 0.6)
    assert_allclose(result.diagnostics["explicit_dual_objective"], expected)
    assert_allclose(result.diagnostics["duality_gap"], 0, atol=1e-12)
    assert result.budget_multipliers.shape == (2,)
    for invalid in [{(0, 3): -0.1}, {(0, 15): 0.5}]:
        with pytest.raises(ValueError, match="Invalid action cap"):
            lp_exact.solve(model, budgets, action_caps=invalid)


def test_bellman_refinement_matches_known_active_kl_policy():
    model = make_model(
        [0, 0], [0, 1], [[0], [0]], [0.0, 1.0], [[0, 0], [0, 0]], [1.0], [0.5, 0.5]
    )
    radius = 0.75 * np.log(1.5) + 0.25 * np.log(0.5)
    result = exp_cone_solver.refine_prices(
        model, [1, 1], kl_budget=radius, initial_prices=[0, 0, 0.8]
    )
    assert result.status == "optimal", result.diagnostics
    assert_allclose(result.policy, [0.25, 0.75], atol=1e-8)
    assert abs(result.diagnostics["duality_gap"]) <= 1e-8
