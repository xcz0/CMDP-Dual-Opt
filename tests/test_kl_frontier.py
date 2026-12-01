"""Trajectory KL frontier regression tests with two reachable states and four safe actions."""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from experiments.kl_frontier import knee, scan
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


def test_frontier_refines_grid_and_separates_local_limits():
    rows, profiles, local, summary = scan(
        two_state_model(), [0, 0.001, 0.1, 0.5, 1], targets=((0, 3), (1, 3))
    )
    by_budget = {r["kl_budget"]: r for r in rows}
    assert by_budget[0]["status"] == by_budget[0.001]["status"] == "infeasible"
    assert "reward" not in by_budget[0]
    assert_allclose(summary["clinical_lp"]["trajectory_kl"], np.log(5))
    assert rows[-1]["method"] == "lp_certificate"
    assert rows[-1]["gain_pp_per_budget_nat"] == 0
    assert summary["knee_refined"] is not None
    original = summary["knee_initial"]
    for other in original["neighbors"]:
        assert 0.5 * (other + original["kl_budget"]) in by_budget
    assert all(row["status"] == "optimal" for row in rows if row["kl_budget"] >= 0.1)
    for row in rows:
        if row["status"] == "optimal":
            for state in [0, 1]:
                actions = [
                    p
                    for p in profiles
                    if p["state"] == state
                    and p["kl_budget"] == row["kl_budget"]
                    and p["source"] == "frontier"
                ]
                assert len(actions) == 2
                assert_allclose(sum(p["probability"] for p in actions), 1)
    assert len(local) == 3
    # With exactly two binary states these two binding upper bounds specify the EXP optimum.
    assert_allclose(local[-1]["reward"], by_budget[1]["reward"], atol=1e-8)
    assert all(row["reward"] > local[-1]["reward"] for row in local[:2])
    assert knee([rows[-1], rows[-1]]) is None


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
