"""Property-based and analytic tests for trajectory-KL exponential-cone solvers."""

from dataclasses import replace
from unittest.mock import patch

import cvxpy as cp
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from numpy.testing import assert_allclose

from icu_sepsis_cmdp.core import evaluate, finite_kl_support, trajectory_kl
from icu_sepsis_cmdp.solvers import exp as exp_solvers
from icu_sepsis_cmdp.solvers.exp import REFERENCE_TOL, refine_prices, slater_witness
from icu_sepsis_cmdp.solvers import lp as lp_solvers
from tests.strategies import (
    absorbing_models,
    feasible_exp_instances,
    feasible_lp_instances,
    finite_floats,
)

# Binary KL from [0.25, 0.75] to the uniform prior.
BINARY_KL_RADIUS = 0.75 * np.log(1.5) + 0.25 * np.log(0.5)


def test_exp_solver_and_price_refinement_at_binary_boundary(binary_model):
    radius = BINARY_KL_RADIUS
    result = exp_solvers.solve_exact(binary_model, [1, 1], kl_budget=radius)
    assert result.status == "optimal", result.diagnostics
    assert_allclose(result.solutions["last"].policy, [0.25, 0.75], atol=1e-8)
    assert_allclose(result.diagnostics["reward"], 0.75, atol=1e-8)
    assert_allclose(result.diagnostics["trajectory_kl"], radius, atol=1e-8)
    assert_allclose(result.budget_multipliers, [0, 0, 1 / np.log(3)], atol=1e-4)
    assert result.diagnostics["solver_status"] == "optimal"
    assert result.certificate_arrays["cone_dual"].shape == (2, 3)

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

    refined = refine_prices(
        binary_model, [1, 1], kl_budget=radius, initial_prices=[0, 0, 0.8]
    )
    assert refined.status == "optimal", refined.diagnostics
    assert_allclose(refined.solutions["last"].policy, [0.25, 0.75], atol=1e-8)
    assert abs(refined.diagnostics["duality_gap"]) <= 1e-8


def test_clarabel_errors_propagate(binary_model, monkeypatch):
    def fail(*args, **kwargs):
        raise cp.SolverError("Clarabel failed")

    monkeypatch.setattr(cp.Problem, "solve", fail)
    for solve in (exp_solvers.solve_exact, slater_witness):
        with pytest.raises(cp.SolverError, match="Clarabel failed"):
            solve(binary_model, [1, 1], kl_budget=0.1)


@pytest.mark.parametrize("status", [cp.OPTIMAL_INACCURATE, cp.INFEASIBLE_INACCURATE])
def test_uncertain_cone_status_is_not_certified(binary_model, monkeypatch, status):
    solve = cp.Problem.solve

    def uncertain(problem, **kwargs):
        solve(problem, **kwargs)
        problem._status = status

    monkeypatch.setattr(cp.Problem, "solve", uncertain)
    result = exp_solvers.solve_exact(binary_model, [1, 1], kl_budget=0.1)
    assert result.status == "inaccurate"
    assert result.diagnostics["solver_status"] == status
    assert not result.solutions and not result.certificate_arrays
    if status == cp.OPTIMAL_INACCURATE:
        assert "cone_prices" in result.diagnostics
        assert "budget_violation" in result.diagnostics
    else:
        assert "cone_prices" not in result.diagnostics


def test_missing_cone_dual_allows_only_slater_witness(binary_model, monkeypatch):
    save_dual_value = cp.ExpCone.save_dual_value

    def save_partial_dual(cone, value):
        save_dual_value(cone, value)
        cone.dual_variables[0].save_value(None)

    monkeypatch.setattr(cp.ExpCone, "save_dual_value", save_partial_dual)
    report, arrays = slater_witness(binary_model, [1, 1], kl_budget=0.1)
    assert report["status"] == "verified", report
    assert report["phase_margin"] > REFERENCE_TOL
    assert_allclose(binary_model.B @ arrays["slater_occupancy"], binary_model.d0)

    result = exp_solvers.solve_exact(binary_model, [1, 1], kl_budget=0.1)
    assert result.diagnostics["solver_status"] == "optimal"
    assert result.status == "failed"
    assert not result.solutions
    assert not result.certificate_arrays


def test_exp_solver_reports_failed_cone_certificate(binary_model, monkeypatch):
    violation = 2 * REFERENCE_TOL
    monkeypatch.setattr(
        "icu_sepsis_cmdp.solvers.exp.certificates.exp_violation",
        lambda x, y, z: violation,
    )
    result = exp_solvers.solve_exact(binary_model, [1, 1], kl_budget=0.1)

    assert result.status == "inaccurate"
    assert "last" not in result.solutions
    assert result.certificate_arrays == {}
    assert result.diagnostics["solver_status"] == "optimal"
    assert result.diagnostics["kkt"]["primal_cone_violation"] == violation
    assert abs(result.diagnostics["bellman"]["duality_gap"]) <= REFERENCE_TOL


@settings(max_examples=20)
@given(feasible_exp_instances(allow_zero_prior=False, allow_unreachable=False))
def test_exp_solver_strong_duality_monotonicity_and_lp_limit(instance):
    model, budgets, kl_budget, witness = instance
    exp = exp_solvers.solve_exact(model, budgets, kl_budget=kl_budget)
    lp = lp_solvers.solve_exact(model, budgets)
    assert exp.status == "optimal", exp.diagnostics
    assert lp.status == "optimal", lp.diagnostics
    assert "last" in exp.solutions
    assert exp.budget_multipliers is not None

    assert abs(exp.diagnostics["duality_gap"]) <= 1e-8
    assert abs(exp.diagnostics["kkt"]["duality_gap"]) <= 1e-8
    assert abs(exp.diagnostics["bellman"]["duality_gap"]) <= 1e-8
    assert exp.diagnostics["budget_violation"] <= 1e-8

    exp_reward = exp.diagnostics["reward"]
    lp_reward = float(model.r @ lp.solutions["last"].edge_occupancy)
    witness_reward = evaluate(model, witness).reward_return
    assert exp_reward >= witness_reward - 1e-7
    assert exp_reward <= lp_reward + 1e-7

    relaxed = exp_solvers.solve_exact(model, budgets, kl_budget=kl_budget + 0.5)
    assert relaxed.status == "optimal", relaxed.diagnostics
    assert relaxed.diagnostics["reward"] >= exp_reward - 1e-7

    lp_kl = trajectory_kl(model, lp.solutions["last"].edge_occupancy)
    unconstrained_kl = exp_solvers.solve_exact(model, budgets, kl_budget=lp_kl + 1.0)
    assert unconstrained_kl.status == "optimal", unconstrained_kl.diagnostics
    assert_allclose(unconstrained_kl.diagnostics["reward"], lp_reward, atol=1e-6)
    assert unconstrained_kl.budget_multipliers[2] < 1e-6


@settings(max_examples=20)
@given(feasible_exp_instances(allow_zero_prior=True, allow_unreachable=True))
def test_exp_solver_preserves_zero_prior_and_unreachable_states(instance):
    model, budgets, kl_budget, _ = instance
    exp = exp_solvers.solve_exact(model, budgets, kl_budget=kl_budget)
    assert exp.status == "optimal", exp.diagnostics
    assert "last" in exp.solutions

    reachable, edges = finite_kl_support(model)
    zero_prior = model.expert == 0
    assert_allclose(exp.solutions["last"].edge_occupancy[zero_prior], 0.0, atol=1e-12)
    assert_allclose(
        exp.solutions["last"].policy[reachable[model.states] & zero_prior],
        0.0,
        atol=1e-12,
    )
    assert_allclose(
        exp.solutions["last"].policy[~edges], model.expert[~edges], atol=1e-12
    )
    assert_allclose(
        exp.solutions["last"].edge_occupancy[~reachable[model.states]], 0.0, atol=1e-12
    )


@settings(max_examples=15)
@given(feasible_exp_instances(allow_zero_prior=True, allow_unreachable=True))
def test_slater_witness_verified_on_strictly_feasible_instances(instance):
    model, budgets, kl_budget, _ = instance
    report, arrays = slater_witness(model, budgets, kl_budget=kl_budget)
    assert report["status"] == "verified", report

    mu = arrays["slater_occupancy"]
    t = arrays["slater_t"]
    ids = arrays["support_edges"]
    assert_allclose(model.B @ mu, model.d0, atol=1e-10)
    assert np.all(mu[ids] > 0.0)
    assert_allclose(mu[np.setdiff1d(np.arange(len(mu)), ids)], 0.0, atol=1e-12)
    assert np.all(report["budget_slack"] > 0.0)
    assert report["min_epigraph_slack"] > 0.0
    assert t.sum() < kl_budget


def test_slater_witness_boundary_and_zero_radius(one_step_model):
    verified_report, verified_arrays = slater_witness(
        one_step_model, [0.2, 0.15], kl_budget=0.5
    )
    assert verified_report["status"] == "verified", verified_report
    assert np.all(verified_report["budget_slack"] > 0)
    assert verified_arrays["slater_t"].sum() < 0.5

    boundary_report, boundary_arrays = slater_witness(
        one_step_model, [1, 0], kl_budget=2
    )
    assert boundary_report["status"] == "unverified"
    assert boundary_report["phase_margin"] <= 1e-8
    assert not boundary_arrays

    zero_report, zero_arrays = slater_witness(one_step_model, [1, 1], kl_budget=0)
    assert zero_report["reason"] == "zero_kl_radius"
    assert not zero_arrays


@settings(max_examples=12)
@given(absorbing_models(max_states=3, min_actions=2))
def test_refine_prices_recovers_active_kl_solution(model):
    # Choose a full-support policy different from the expert in every state.
    policy = 0.5 * model.expert
    _, first_edges = np.unique(model.states, return_index=True)
    policy[first_edges] += 0.5

    # r + P V = V(s) + tau log(pi / expert) makes pi the soft-Bellman optimum.
    tau = 0.1
    value = np.full(model.n, 0.5)
    reward = model.B.T @ value + tau * np.log(policy / model.expert)
    model = replace(model, r=reward, C=np.zeros_like(model.C))
    expected = evaluate(model, policy)
    kl_budget = trajectory_kl(model, expected.edge_occupancy)
    refined = refine_prices(
        model,
        [1.0, 1.0],
        kl_budget=kl_budget,
        initial_prices=[0.0, 0.0, 1.15 * tau],
    )
    assert refined.status == "optimal", refined.diagnostics
    assert abs(refined.diagnostics["duality_gap"]) <= 1e-8
    assert refined.diagnostics["budget_violation"] <= 1e-8
    assert_allclose(refined.budget_multipliers, [0, 0, tau], atol=1e-7)
    assert_allclose(refined.diagnostics["reward"], expected.reward_return, atol=1e-7)
    assert_allclose(refined.solutions["last"].policy, policy, atol=1e-4)


def test_exp_zero_radius_infeasible_and_invalid_inputs(one_step_model):
    safe = exp_solvers.solve_exact(one_step_model, [0.3, 0.3], kl_budget=0)
    assert safe.status == "optimal"
    assert_allclose(safe.solutions["last"].policy, one_step_model.expert)
    assert safe.budget_multipliers is None
    assert safe.diagnostics["kkt"] is None and safe.diagnostics["bellman"] is None
    assert not safe.certificate_arrays

    for radius in (0.0, 0.01):
        infeasible = exp_solvers.solve_exact(
            one_step_model, [0.1, 0.1], kl_budget=radius
        )
        assert infeasible.status == "infeasible", infeasible.diagnostics
        assert "last" not in infeasible.solutions

    for bad_radius in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="kl_budget"):
            exp_solvers.solve_exact(one_step_model, [1, 1], kl_budget=bad_radius)

    with pytest.raises(ValueError, match="gamma=1"):
        exp_solvers.solve_exact(replace(one_step_model, gamma=0.9), [1, 1], kl_budget=1)


@settings(max_examples=20)
@given(feasible_lp_instances(max_states=3))
def test_npg_pd_exp_zero_price_matches_lp_npg(instance):
    model, budgets, _ = instance
    options = dict(max_iter=5, log_every=1, checkpoints=range(6))
    lp = lp_solvers.solve_npg_pd(model, budgets, **options)
    exp = exp_solvers.solve_npg_pd(model, budgets, kl_budget=1e4, **options)

    for k, row in enumerate(exp.trace):
        assert row.prices[2] == 0.0
        for variant in ("last", "avg", "tail"):
            assert_allclose(
                exp.trace[k].solutions[variant].policy,
                lp.trace[k].solutions[variant].policy,
                atol=1e-13,
            )
            mu = evaluate(model, exp.trace[k].solutions[variant].policy).edge_occupancy
            assert_allclose(
                row.variants[variant]["trajectory_kl"],
                trajectory_kl(model, mu),
                atol=1e-13,
            )


@given(st.data())
def test_npg_pd_exp_future_kl_mirror_update(data):
    model = data.draw(absorbing_models(max_states=3, allow_zero_prior=False, gamma=1.0))
    eta = data.draw(finite_floats(0.2, 1.5))
    kl_step = data.draw(finite_floats(0.5, 3.0))

    result = exp_solvers.solve_npg_pd(
        model,
        [10.0, 10.0],
        kl_budget=1e-6,
        max_iter=2,
        log_every=1,
        checkpoints=[1],
        eta=eta,
        kl_step=kl_step,
    )
    policy_1 = result.trace[1].solutions["last"].policy
    tau_1 = result.trace[1].prices[2]
    ev = evaluate(model, policy_1, with_kl=True)
    assert ev.kl_value is not None

    q = ev.reward_q - tau_1 * (model.edge_transition @ ev.kl_value)
    logits = (np.log(policy_1) + eta * tau_1 * np.log(model.expert) + eta * q) / (
        1.0 + eta * tau_1
    )
    expected = np.empty_like(logits)
    for s in range(model.n):
        mask = model.states == s
        w = np.exp(logits[mask] - logits[mask].max())
        expected[mask] = w / w.sum()
    assert_allclose(result.solutions["last"].policy, expected, atol=1e-12)


@pytest.mark.parametrize(
    ("solver", "options"),
    [(lp_solvers.solve_admm, {}), (exp_solvers.solve_admm, {"kl_budget": 0.75})],
)
@pytest.mark.parametrize(
    ("tol", "expected_status", "steps"),
    [
        (1e-6, "iteration_limit", [1, 3, 6, 7]),
        (0.2, "converged", [1, 3, 4]),
        (10.0, "converged", [1]),
    ],
)
def test_admm_final_checkpoint_matches_returned_policy(
    one_step_model, solver, options, tol, expected_status, steps
):
    run = solver(
        one_step_model, [0.2, 0.3], max_iter=7, tol=tol, log_every=3, **options
    )
    assert run.status == expected_status
    assert [point.iteration for point in run.trace] == steps
    assert run.diagnostics["policy_evaluations"] == len(steps)
    for count, point in enumerate(run.trace, 1):
        assert point.evaluations == count
        assert point.updates == point.iteration
        assert bool(point.solutions) == (count == len(steps))
    last = run.trace[-1]
    for key in ("primal_residual", "dual_residual"):
        assert run.diagnostics[key] == last.variants["last"][key]
    max_residual = max(
        last.variants["last"]["primal_residual"], last.variants["last"]["dual_residual"]
    )
    assert (max_residual <= tol) == (expected_status == "converged")
    solution = run.solutions["last"]
    ev = evaluate(one_step_model, solution.policy)
    assert_allclose(last.solutions["last"].policy, solution.policy)
    assert_allclose(last.solutions["last"].edge_occupancy, ev.edge_occupancy)
    assert_allclose(
        [last.variants["last"][k] for k in ("reward", "cost1", "cost2")], ev.returns
    )
    assert_allclose(solution.edge_occupancy, ev.edge_occupancy)
    if solver is exp_solvers.solve_admm:
        kl = trajectory_kl(one_step_model, ev.edge_occupancy)
        assert last.variants["last"]["trajectory_kl"] == pytest.approx(kl)
    else:
        assert "trajectory_kl" not in last.variants["last"]


def test_admm_caches_factors_and_projects_all_reachable_edges(one_step_model):
    from icu_sepsis_cmdp.solvers.exp import admm as cone
    from icu_sepsis_cmdp.solvers.lp import admm as linear

    with patch.object(linear, "cho_factor", wraps=linear.cho_factor) as factor:
        lp_solvers.solve_admm(one_step_model, [0.2, 0.3], max_iter=5)
        factor.assert_called_once()
    with (
        patch.object(cone, "splu", wraps=cone.splu) as factor,
        patch.object(cone, "project_exp_cone", wraps=cone.project_exp_cone) as project,
    ):
        exp_solvers.solve_admm(one_step_model, [0.2, 0.3], kl_budget=0.75, max_iter=5)
        factor.assert_called_once()
        assert [call.args[0].shape for call in project.call_args_list] == [(3, 3)] * 5


def test_admm_exp_rejects_nonfinite_slack_residual(one_step_model, monkeypatch):
    from icu_sepsis_cmdp.solvers.exp.admm import _AffineProjection

    project = _AffineProjection.project

    def corrupt_slack(self, w, slack):
        x, projected_slack, prices = project(self, w, slack)
        projected_slack[2] = np.nan
        return x, projected_slack, prices

    monkeypatch.setattr(_AffineProjection, "project", corrupt_slack)
    with pytest.raises(ArithmeticError, match="nonfinite ADMM residual"):
        exp_solvers.solve_admm(one_step_model, [0.2, 0.3], kl_budget=0.75, tol=10.0)


@pytest.mark.parametrize("solver", [exp_solvers.solve_npg_pd, exp_solvers.solve_admm])
def test_exp_iterative_solvers_active_kl_boundary(binary_model, solver):
    radius = BINARY_KL_RADIUS
    options = (
        dict(kl_step=0.2) if solver is exp_solvers.solve_npg_pd else dict(tol=1e-11)
    )
    run = solver(
        binary_model, [1, 1], kl_budget=radius, max_iter=1500, log_every=100, **options
    )
    assert_allclose(run.solutions["last"].policy, [0.25, 0.75], atol=1e-7)
    assert_allclose(run.budget_multipliers, [0, 0, 1 / np.log(3)], atol=1e-7)
    assert_allclose(
        binary_model.B @ run.solutions["last"].edge_occupancy,
        binary_model.d0,
        atol=1e-10,
    )
    assert_allclose(
        trajectory_kl(binary_model, run.solutions["last"].edge_occupancy),
        radius,
        atol=1e-8,
    )


@pytest.mark.parametrize("solver", [exp_solvers.solve_npg_pd, exp_solvers.solve_admm])
def test_exp_iterative_solvers_restricted_support_and_guards(one_step_model, solver):
    model = replace(one_step_model, expert=np.array([0.6, 0.4, 0.0, 0.25, 0.75]))
    run = solver(model, [1, 1], kl_budget=2, max_iter=500)
    assert_allclose(run.solutions["last"].policy, [0, 1, 0, 0.25, 0.75], atol=1e-7)
    assert run.solutions["last"].policy[2] == 0.0
    assert_allclose(run.solutions["last"].edge_occupancy[3:], 0.0)

    for budgets, status in (([1, 1], "optimal"), ([0, 0], "infeasible")):
        result = solver(model, budgets, kl_budget=0)
        assert result.status == status
        assert result.budget_multipliers is None

    with pytest.raises(ValueError, match="gamma=1"):
        solver(replace(model, gamma=0.9), [1, 1], kl_budget=1)
    with pytest.raises(ValueError, match="kl_budget"):
        solver(model, [1, 1], kl_budget=-1)
