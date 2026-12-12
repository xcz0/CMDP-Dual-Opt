"""Three-price optimization, active constraints, and policy recovery at zero price."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from icu_sepsis_cmdp.core import evaluate, trajectory_kl, trajectory_kl_dual
from icu_sepsis_cmdp.solvers import exp
from icu_sepsis_cmdp.solvers.exp.dual_second_order import _hessian
from tests.strategies import make_model


def test_analytic_hessian_matches_changes_in_multistep_budget_slack(sequential_model):
    x = np.array([0.11, 0.07, 0.25])
    limits = [1.0, 1.0, 0.2]

    def grad(prices):
        return trajectory_kl_dual(sequential_model, limits, prices).budget_slack

    h = 1e-6
    fd = np.column_stack(
        [(grad(x + h * e) - grad(x - h * e)) / (2 * h) for e in np.eye(3)]
    )
    dual = trajectory_kl_dual(sequential_model, limits, x)
    assert_allclose(_hessian(sequential_model, x, dual), fd, atol=2e-8)


@pytest.mark.parametrize("method", ["lbfgsb", "newton"])
def test_three_binding_constraints(method):
    target = np.array([0.1, 0.2, 0.3, 0.4])
    prices = np.array([0.3, 0.2, 0.4])
    costs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    expert = np.full(4, 0.25)
    reward = 0.4 + prices[:2] @ costs + prices[2] * np.log(target / expert)
    model = make_model(
        [0] * 4, list(range(4)), np.zeros((4, 1)), reward, costs, [1.0], expert
    )
    limits = costs @ target
    radius = trajectory_kl(model, target)
    ref = exp.solve_exact(model, limits, kl_budget=radius)
    result = exp.solve_dual_second_order(model, limits, kl_budget=radius, method=method)
    assert result.status == ref.status == "optimal"
    assert_allclose(result.solutions["last"].policy, target, atol=8e-8)
    assert_allclose(result.budget_multipliers, prices, atol=5e-7)
    assert abs(result.diagnostics["reward"] - ref.diagnostics["reward"]) < 2e-8
    assert result.trace[-1].evaluations == result.diagnostics["dual_evaluations"]
    assert result.trace[-1].solutions["last"] is result.solutions["last"]


@pytest.mark.parametrize("method", ["lbfgsb", "newton"])
@pytest.mark.parametrize("radius", [1e-4, 0.69, 1.0])
def test_slack_clinical_budgets_and_binary_kl_limits(binary_model, method, radius):
    ref = exp.solve_exact(binary_model, [1, 1], kl_budget=radius)
    result = exp.solve_dual_second_order(
        binary_model, [1, 1], kl_budget=radius, method=method
    )
    assert result.status == ref.status == "optimal"
    assert_allclose(
        result.solutions["last"].policy, ref.solutions["last"].policy, atol=2e-8
    )
    assert_allclose(result.budget_multipliers[:2], 0)
    assert result.diagnostics["budget_violation"] <= 1e-8
    assert abs(result.diagnostics["duality_gap"]) <= 1e-8


@pytest.mark.parametrize("method", ["lbfgsb", "newton"])
def test_zero_temperature_recovers_clinically_feasible_mixture(one_step_model, method):
    result = exp.solve_dual_second_order(
        one_step_model, [0.2, 0.15], kl_budget=1.0, method=method
    )
    ref = exp.solve_exact(one_step_model, [0.2, 0.15], kl_budget=1.0)
    assert result.status == ref.status == "optimal"
    assert result.budget_multipliers[2] <= 1e-8
    assert_allclose(
        result.solutions["last"].policy, ref.solutions["last"].policy, atol=2e-8
    )
    assert_allclose(result.solutions["last"].policy[:3], [0.65, 0.2, 0.15], atol=2e-8)


@pytest.mark.parametrize("method", ["lbfgsb", "newton"])
def test_zero_radius_and_restricted_prior(one_step_model, method):
    model = replace(one_step_model, expert=np.array([0.6, 0.4, 0.0, 0.25, 0.75]))
    for budgets, status in (([1.0, 1.0], "optimal"), ([0.0, 0.0], "infeasible")):
        result = exp.solve_dual_second_order(model, budgets, kl_budget=0, method=method)
        assert result.status == status
    result = exp.solve_dual_second_order(
        model, [1.0, 1.0], kl_budget=0.05, method=method
    )
    assert result.status == "optimal"
    sol = result.solutions["last"]
    assert_allclose(sol.policy[2:], model.expert[2:])
    assert_allclose(sol.edge_occupancy, evaluate(model, sol.policy).edge_occupancy)


def test_early_stop_reports_unaccepted_candidate(binary_model):
    result = exp.solve_dual_second_order(
        binary_model, [1, 1], kl_budget=0.001, max_iter=1
    )
    assert result.status == "iteration_limit"
    assert result.diagnostics["budget_violation"] > 1e-8


@pytest.mark.parametrize("method", ["newton", "lbfgsb"])
def test_tied_reward_face_minimum_kl_recovery(binary_model, method):
    # Every policy has optimal reward, but the clinician violates the clinical
    # limit and the deterministic LP vertex violates the KL radius.
    model = replace(binary_model, r=np.zeros(2), C=np.array([[0.0, 1.0], [0.0, 0.0]]))
    result = exp.solve_dual_second_order(
        model, [0.4, 1.0], kl_budget=0.03, method=method
    )
    assert result.status == "optimal", result.diagnostics
    assert result.diagnostics["budget_violation"] <= 1e-8
    assert abs(result.diagnostics["duality_gap"]) <= 1e-8
