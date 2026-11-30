"""Analytic checks for path KL, exponential cones and the reference command."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest

from icu_sepsis_cmdp.mdp_ops import evaluate, trajectory_kl, trajectory_kl_dual
from icu_sepsis_cmdp.solvers import exp_cone_solver, lp_exact
from test_cmdp import make_model, one_step_model, sequential_model, write_loader_fixture


def test_path_kl_weights_by_candidate_visits():
    model = sequential_model()
    policy = np.array([0.8, 0.2, 0.4, 0.6])
    visits = (0.8 * 0.8 + 0.2 * 0.1) / (1 - 0.4 * 0.3)
    local = policy * np.log(policy / model.expert)
    expected = local[:2].sum() + visits * local[2:].sum()
    assert_allclose(
        trajectory_kl(model, evaluate(model, policy).edge_occupancy), expected
    )
    assert trajectory_kl(model, evaluate(model, model.expert).edge_occupancy) < 1e-14


def test_binary_kl_boundary_and_multiplier():
    model = make_model(
        [0, 0], [1, 2], [[0], [0]], [0.0, 1.0], [[0, 0], [0, 0]], [1.0], [0.5, 0.5]
    )
    # Reward equals p. Choose the radius whose upper feasible endpoint is p=0.75.
    radius = 0.75 * np.log(1.5) + 0.25 * np.log(0.5)
    result = exp_cone_solver.solve(model, [1, 1], kl_budget=radius)
    assert result.status == "optimal", result.diagnostics
    assert_allclose(result.policy, [0.25, 0.75], atol=1e-8)
    assert_allclose(result.diagnostics["reward"], 0.75, atol=1e-8)
    assert_allclose(result.diagnostics["trajectory_kl"], radius, atol=1e-8)
    assert_allclose(result.budget_multipliers, [0, 0, 1 / np.log(3)], atol=1e-4)

    dual = trajectory_kl_dual(model, [1, 1, radius], [0, 0, 1 / np.log(3)])
    assert_allclose(dual.policy, result.policy, atol=1e-8)
    assert_allclose(dual.objective, 0.75, atol=1e-12)
    kkt = result.diagnostics["kkt"]
    for field in (
        "stationarity_residual",
        "max_edge_complementarity",
        "primal_cone_violation",
        "dual_cone_violation",
        "duality_gap",
    ):
        assert abs(kkt[field]) < 1e-8
    assert_allclose(kkt["policy_budget_complementarity"], 0, atol=1e-8)


def test_clinical_lp_limit_and_unreachable_state():
    model = one_step_model()
    budgets = np.array([0.2, 0.15])
    lp = lp_exact.solve(model, budgets)
    radius = trajectory_kl(model, lp.edge_occupancy) + 1
    exp = exp_cone_solver.solve(model, budgets, kl_budget=radius)
    assert exp.status == "optimal", exp.diagnostics
    assert_allclose(
        exp.diagnostics["reward"], model.r @ lp.edge_occupancy, atol=1e-7, rtol=0
    )
    assert_allclose(exp.budget_multipliers[:2], lp.budget_multipliers, atol=1e-6)
    assert exp.budget_multipliers[2] < 1e-8
    assert not exp.diagnostics["bellman"]["kl_price_above_tolerance"]
    assert exp.diagnostics["kkt"]["policy_budget_slack"][2] > 0.9
    assert_allclose(exp.policy[3:], model.expert[3:])
    assert_allclose(exp.edge_occupancy[3:], 0)


def test_finite_kl_preserves_zero_prior_actions():
    model = replace(one_step_model(), expert=np.array([0.6, 0.4, 0.0, 0.25, 0.75]))
    assert np.isinf(trajectory_kl(model, np.array([0.0, 0.0, 1.0, 0.0, 0.0])))
    exp = exp_cone_solver.solve(model, [1, 1], kl_budget=2)
    assert exp.status == "optimal", exp.diagnostics
    assert exp.edge_occupancy[2] == exp.policy[2] == 0
    assert_allclose(exp.diagnostics["reward"], 0.7, atol=1e-8)


def test_zero_and_infeasible_positive_radius():
    model = one_step_model()
    safe = exp_cone_solver.solve(model, [0.3, 0.3], kl_budget=0)
    assert safe.status == "optimal"
    assert_allclose(safe.policy, model.expert)
    assert safe.budget_multipliers is None
    assert safe.diagnostics["kkt"] is None and safe.diagnostics["bellman"] is None
    assert not safe.certificate_arrays
    for radius in [0, 0.01]:
        exp = exp_cone_solver.solve(model, [0.1, 0.1], kl_budget=radius)
        assert exp.status == "infeasible", exp.diagnostics
        assert exp.policy is None and exp.edge_occupancy is None


@pytest.mark.parametrize("radius", [-1, np.inf, np.nan])
def test_invalid_budget(radius):
    with pytest.raises(ValueError, match="kl_budget"):
        exp_cone_solver.solve(one_step_model(), [1, 1], kl_budget=radius)


def test_discounted_model_rejected():
    model = replace(one_step_model(), gamma=0.9)
    with pytest.raises(ValueError, match="gamma=1"):
        trajectory_kl(model, np.zeros_like(model.r))
    with pytest.raises(ValueError, match="gamma=1"):
        exp_cone_solver.solve(model, [1, 1], kl_budget=1)


def test_command_archives_current_run(tmp_path):
    write_loader_fixture(tmp_path)
    out = tmp_path / "out"
    script = Path(__file__).resolve().parents[1] / "experiments" / "exp_reference.py"
    args = [
        sys.executable,
        str(script),
        "--data-dir",
        str(tmp_path),
        "--out-dir",
        str(out),
    ]
    for factor, status in [(1.1, "optimal"), (0.9, "infeasible")]:
        subprocess.run([*args, "--budget-factor", str(factor)], check=True)
        report = json.loads((out / "exp_reference.json").read_text())
        assert report["safe_pairs"] == 3
        assert report["exp"]["status"] == status
        assert report["kl_budget"] == 1
        with np.load(out / "exp_reference.npz") as arrays:
            assert arrays["status"] == status
            assert ("edge_occupancy" in arrays) == (status == "optimal")

            assert ("cone_dual" in arrays) == (status == "optimal")
            if status == "optimal":
                assert report["slater"]["status"] == "verified"
                ids = arrays["support_edges"]
                assert_allclose(
                    arrays["cone_mu"], arrays["edge_occupancy"][ids], atol=1e-8
                )
                assert_allclose(
                    arrays["cone_dual"][:, 0],
                    -arrays["budget_multipliers"][2],
                    atol=1e-8,
                )
                assert_allclose(arrays["bellman_policy"].sum(), 2)
            else:
                assert "slater_occupancy" not in arrays


def test_soft_bellman_gradient_on_multistep_model():
    model = sequential_model()
    budgets = np.array([0.7, 0.8, 1.0])
    prices = np.array([0.3, 0.2, 0.4])
    result = trajectory_kl_dual(model, budgets, prices)
    evaluation = evaluate(model, result.policy)
    slack = (
        budgets
        - np.r_[
            evaluation.cost_returns, trajectory_kl(model, evaluation.edge_occupancy)
        ]
    )
    assert_allclose(result.budget_slack, slack)
    assert_allclose(
        result.objective, evaluation.reward_return + prices @ slack, atol=1e-12, rtol=0
    )
    q = model.r - prices[:2] @ model.C + model.edge_transition @ result.value
    assert_allclose(
        result.policy,
        model.expert * np.exp((q - result.value[model.states]) / prices[2]),
        atol=1e-12,
    )
    for i, step in enumerate(1e-5 * np.eye(3)):
        plus = trajectory_kl_dual(model, budgets, prices + step)
        minus = trajectory_kl_dual(model, budgets, prices - step)
        assert_allclose((plus.objective - minus.objective) / 2e-5, slack[i], atol=1e-8)


@pytest.mark.parametrize("tau", [0, 1e-16, 0.2])
def test_dual_on_reduced_support(tau):
    model = replace(one_step_model(), expert=np.array([0.6, 0.4, 0, 0.25, 0.75]))
    dual = trajectory_kl_dual(model, [1, 1, 1], [0, 0, tau])
    assert dual.bellman_residual < 1e-12
    assert dual.policy[2] == 0
    assert_allclose(dual.policy[3:], model.expert[3:])
    if tau < 1e-10:
        assert_allclose(dual.policy[:3], [0, 1, 0])
        assert_allclose(dual.objective, 0.7, atol=1e-14)
    else:
        assert np.all(dual.policy[:2] > 0)


def test_strict_witness_when_clinician_exceeds_budgets():
    model = one_step_model()
    budgets = [0.2, 0.15]
    report, arrays = exp_cone_solver.slater_witness(model, budgets, kl_budget=0.5)
    assert report["status"] == "verified", report
    assert np.all(evaluate(model, model.expert).cost_returns > budgets)
    mu, t, ids = (arrays[k] for k in ("slater_occupancy", "slater_t", "support_edges"))
    assert_allclose(model.B @ mu, model.d0, atol=1e-12)
    assert np.all(mu[ids] > 0)
    assert_allclose(mu[3:], 0)
    assert_allclose(
        report["budget_slack"],
        np.r_[budgets - model.C @ mu, 0.5 - trajectory_kl(model, mu)],
    )
    assert np.all(report["budget_slack"] > 0)
    assert np.all(t > mu[ids] * np.log(mu[ids] / (mu[ids].sum() * model.expert[ids])))
    assert t.sum() < 0.5


def test_slater_at_feasible_boundary():
    model = one_step_model()
    # Dose can be zero at a feasible policy, but never strictly negative.
    report, arrays = exp_cone_solver.slater_witness(model, [1, 0], kl_budget=2)
    assert report["status"] == "unverified"
    assert report["phase_margin"] <= 1e-8
    assert not arrays
    report, arrays = exp_cone_solver.slater_witness(model, [1, 1], kl_budget=0)
    assert report["reason"] == "zero_kl_radius"
    assert not arrays
