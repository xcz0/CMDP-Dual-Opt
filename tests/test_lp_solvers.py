"""Property-based and analytic tests for exact and iterative LP CMDP solvers."""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from numpy.testing import assert_allclose

from icu_sepsis_cmdp.core import evaluate, fixed_price_dual, recover_policy
from icu_sepsis_cmdp.solvers import lp as lp_solvers
from tests.strategies import (
    absorbing_models,
    feasible_lp_instances,
    finite_floats,
    policy_from_logits,
)


@given(feasible_lp_instances(allow_unreachable=True))
def test_lp_exact_strong_duality_kkt_and_finite_randomization(instance):
    model, budgets, witness = instance
    res = lp_solvers.solve_exact(model, budgets, verify_dual=True)
    assert res.status == "optimal"
    assert "last" in res.solutions
    assert res.budget_multipliers is not None

    for key in (
        "flow_residual",
        "budget_violation",
        "dual_violation",
        "complementarity",
        "duality_gap",
        "explicit_duality_gap",
    ):
        assert abs(res.diagnostics[key]) <= 1e-8

    upper, _, bellman_res = fixed_price_dual(
        model, budgets, np.maximum(res.budget_multipliers, 0.0)
    )
    assert bellman_res <= 1e-11
    assert_allclose(
        upper, float(res.solutions["last"].edge_occupancy @ model.r), atol=1e-7
    )
    assert res.diagnostics["extra_actions"] <= 2

    witness_reward = evaluate(model, witness).reward_return
    assert (
        evaluate(model, res.solutions["last"].policy).reward_return
        >= witness_reward - 1e-8
    )


def test_lp_exact_analytic_optimum_unconstrained_and_infeasible(one_step_model):
    result = lp_solvers.solve_exact(one_step_model, [0.2, 0.3])
    assert result.status == "optimal"
    assert_allclose(
        result.solutions["last"].edge_occupancy, [0.5, 0.2, 0.3, 0, 0], atol=1e-8
    )
    assert_allclose(result.budget_multipliers, [0.6, 0.8], atol=1e-8)
    assert result.flow_dual is not None
    assert_allclose(result.flow_dual[0], 0.1, atol=1e-8)
    assert result.flow_dual[1] >= 0.2 - 1e-8
    assert_allclose(
        recover_policy(one_step_model, result.solutions["last"].edge_occupancy),
        [0.5, 0.2, 0.3, 0.25, 0.75],
    )
    assert_allclose(
        evaluate(one_step_model, result.solutions["last"].policy).returns,
        [0.46, 0.2, 0.3],
    )
    assert np.count_nonzero(result.solutions["last"].edge_occupancy > 1e-8) - 1 == 2

    free = lp_solvers.solve_exact(one_step_model, None)
    assert free.status == "optimal"
    assert_allclose(
        evaluate(one_step_model, free.solutions["last"].policy).returns, [0.9, 0, 1]
    )

    # Every visit to the initial state costs at least one unit.
    one_step_model.C[0] += 1.0
    infeasible = lp_solvers.solve_exact(one_step_model, [0.9, 2.0])
    assert infeasible.status == "infeasible"
    assert infeasible.diagnostics["solver_status"] == "infeasible"


@given(st.data())
def test_lp_exact_action_caps_property(data):
    model, budgets, witness = data.draw(feasible_lp_instances(allow_unreachable=True))
    edge = data.draw(st.integers(0, len(model.r) - 1))
    cap_slack = data.draw(finite_floats(0.0, 0.3))
    cap = min(1.0, float(witness[edge]) + cap_slack)
    caps = {(int(model.states[edge]), int(model.actions[edge])): cap}

    uncapped = lp_solvers.solve_exact(model, budgets)
    capped = lp_solvers.solve_exact(model, budgets, action_caps=caps)
    assert uncapped.status == "optimal"
    assert capped.status == "optimal"
    assert "last" in capped.solutions
    assert abs(capped.diagnostics["explicit_duality_gap"]) <= 1e-8

    ev = evaluate(model, capped.solutions["last"].policy)
    if ev.state_occupancy[model.states[edge]] > 1e-10:
        assert capped.solutions["last"].policy[edge] <= cap + 1e-8
    assert (
        ev.reward_return
        <= float(uncapped.solutions["last"].edge_occupancy @ model.r) + 1e-8
    )


def test_lp_exact_action_caps_analytic_and_validation(two_state_model):
    budgets = 0.9 * evaluate(two_state_model, two_state_model.expert).cost_returns
    caps = {(0, 3): 0.3, (1, 3): 0.6}
    result = lp_solvers.solve_exact(two_state_model, budgets, action_caps=caps)
    assert result.status == "optimal"
    assert_allclose(result.solutions["last"].policy, [0.7, 0.3, 0.4, 0.6])
    assert_allclose(
        result.solutions["last"].edge_occupancy,
        result.solutions["last"].policy * two_state_model.d0[two_state_model.states],
    )
    expected = 0.25 * (0.1 + 0.8 * 0.3) + 0.75 * (0.2 + 0.5 * 0.6)
    assert_allclose(result.diagnostics["explicit_dual_objective"], expected)
    assert_allclose(result.diagnostics["duality_gap"], 0, atol=1e-12)
    assert result.budget_multipliers is not None
    assert result.budget_multipliers.shape == (2,)

    for invalid in [{(0, 3): -0.1}, {(0, 15): 0.5}]:
        with pytest.raises(ValueError, match="Invalid action cap"):
            lp_solvers.solve_exact(two_state_model, budgets, action_caps=invalid)


def test_lp_caps_without_budgets_and_free_flow_dual(binary_model):
    # A negative optimal reward requires an unrestricted flow variable.
    model = replace(binary_model, r=np.array([-2.0, -1.0]))
    result = lp_solvers.solve_exact(model, action_caps={(0, 1): 0.25})
    assert result.status == "optimal"
    assert_allclose(result.solutions["last"].policy, [0.75, 0.25])
    assert_allclose(result.flow_dual, [-1.75])
    assert_allclose(result.budget_multipliers, [0, 0])
    assert_allclose(result.diagnostics["explicit_dual_objective"], -1.75)
    assert result.diagnostics["reduced_cost_residual"] < 1e-8


def test_lp_optional_dual_and_invalid_marginals(one_step_model, monkeypatch):
    from icu_sepsis_cmdp.solvers.lp import exact

    def unexpected_dual(*args):
        pytest.fail("independent dual disabled")

    monkeypatch.setattr(exact, "_solve_independent_dual", unexpected_dual)
    result = lp_solvers.solve_exact(one_step_model, [0.2, 0.3], verify_dual=False)
    assert result.status == "optimal"
    assert "explicit_duality_gap" not in result.diagnostics
    assert_allclose(result.budget_multipliers, [0.6, 0.8])

    solve = exact.solve_occupancy_lp

    def reversed_marginals(*args):
        raw = solve(*args)
        raw.ineqlin.marginals *= -1
        return raw

    monkeypatch.setattr(exact, "solve_occupancy_lp", reversed_marginals)
    invalid = lp_solvers.solve_exact(one_step_model, [0.2, 0.3], verify_dual=False)
    assert invalid.status == "inaccurate"
    assert invalid.diagnostics["dual_violation"] > 0
    assert not invalid.solutions


@given(st.data())
def test_pd_pg_step_matches_finite_difference(data):
    model = data.draw(absorbing_models(allow_zero_prior=False, gamma=1.0))
    eta = data.draw(finite_floats(0.1, 1.0))
    logits = np.log(model.expert)
    gradient = np.empty_like(logits)
    for i in range(len(logits)):
        delta = np.zeros_like(logits)
        delta[i] = 1e-5
        plus = evaluate(model, policy_from_logits(model, logits + delta)).reward_return
        minus = evaluate(model, policy_from_logits(model, logits - delta)).reward_return
        gradient[i] = (plus - minus) / 2e-5

    result = lp_solvers.solve_pd_pg(model, [10.0, 10.0], eta=eta, max_iter=1)
    assert_allclose(
        result.solutions["last"].policy,
        policy_from_logits(model, logits + eta * gradient),
        rtol=1e-6,
        atol=1e-7,
    )


@given(st.data())
def test_npg_pd_occupancy_averages_preserve_returns(data):
    model, budgets, _ = data.draw(feasible_lp_instances(max_states=3))
    steps = data.draw(st.integers(2, 6))
    half = steps // 2

    iterates = [
        lp_solvers.solve_npg_pd(model, budgets, max_iter=k) for k in range(1, steps + 1)
    ]
    mus = [item.solutions["last"].edge_occupancy for item in iterates]
    mean_mu = np.mean(mus, axis=0)
    tail_mu = np.mean(mus[half:], axis=0)

    full = lp_solvers.solve_npg_pd(
        model, budgets, max_iter=steps, checkpoints=[0, half], log_every=steps
    )
    assert_allclose(full.solutions["avg"].edge_occupancy, mean_mu, atol=1e-12)
    assert_allclose(full.solutions["tail"].edge_occupancy, tail_mu, atol=1e-12)

    signals = np.vstack((model.r, model.C))
    avg_eval = evaluate(model, full.solutions["avg"].policy)
    assert_allclose(avg_eval.edge_occupancy, mean_mu, atol=1e-11)
    assert_allclose(avg_eval.returns, signals @ mean_mu, atol=1e-11)

    tail_eval = evaluate(model, full.solutions["tail"].policy)
    assert_allclose(tail_eval.edge_occupancy, tail_mu, atol=1e-11)
    assert_allclose(tail_eval.returns, signals @ tail_mu, atol=1e-11)

    assert_allclose(full.trace[0].solutions["avg"].policy, model.expert, atol=1e-12)
    assert_allclose(full.trace[0].solutions["tail"].policy, model.expert, atol=1e-12)


@given(st.data())
def test_alm_npg_single_step_matches_effective_multiplier(data):
    model = data.draw(absorbing_models(allow_zero_prior=False, gamma=1.0))
    budgets = np.array([data.draw(finite_floats(0.0, 2.0)) for _ in range(2)])
    rho = data.draw(finite_floats(0.1, 2.0))
    eta = data.draw(finite_floats(0.1, 1.0))

    ev = evaluate(model, model.expert)
    effective = np.maximum(0.0, rho * (ev.cost_returns - budgets))
    lagrangian_q = ev.reward_q - effective @ ev.cost_q
    expected_policy = policy_from_logits(
        model, np.log(model.expert) + eta * lagrangian_q
    )

    result = lp_solvers.solve_alm_npg(
        model, budgets, rho=rho, eta=eta, max_iter=1, inner_steps=1
    )
    assert_allclose(result.solutions["last"].policy, expected_policy, atol=1e-11)
    expected_mult = np.maximum(
        0.0, rho * (evaluate(model, expected_policy).cost_returns - budgets)
    )
    assert_allclose(result.budget_multipliers, expected_mult, atol=1e-11)


@pytest.mark.parametrize("solver", [lp_solvers.solve_npg_pd, lp_solvers.solve_alm_npg])
@given(st.data())
def test_normalized_prices_match_explicitly_scaled_model(solver, data):
    model, budgets, _ = data.draw(
        feasible_lp_instances(max_states=3, positive_budgets=True)
    )
    scaled = replace(model, C=model.C / budgets[:, None])
    raw = solver(scaled, np.ones(2), max_iter=3)
    norm = solver(model, budgets, max_iter=3, normalize=True)

    assert_allclose(
        norm.solutions["last"].policy, raw.solutions["last"].policy, atol=1e-12
    )
    assert_allclose(
        norm.budget_multipliers, raw.budget_multipliers / budgets, atol=1e-12
    )
    assert_allclose(
        [norm.trace[-1].variants["last"][k] for k in ("cost1", "cost2")],
        model.C @ norm.solutions["last"].edge_occupancy,
        atol=1e-12,
    )


@pytest.mark.parametrize("solver", [lp_solvers.solve_npg_pd, lp_solvers.solve_alm_npg])
def test_normalized_prices_reject_nonpositive_budgets(sequential_model, solver):
    with pytest.raises(ValueError, match="positive budgets"):
        solver(sequential_model, [0.0, 0.6], normalize=True)


@pytest.mark.parametrize(
    ("alpha", "adaptive", "rho"),
    [
        (1.0, False, 1.0),
        (1.6, False, 1.0),
        (1.6, True, 0.01),
    ],
)
def test_admm_lp_converges_to_analytic_optimum(one_step_model, alpha, adaptive, rho):
    result = lp_solvers.solve_admm(
        one_step_model,
        [0.2, 0.3],
        rho=rho,
        max_iter=10000,
        tol=1e-9,
        alpha=alpha,
        adaptive=adaptive,
    )
    assert result.status == "converged"
    assert_allclose(result.budget_multipliers, [0.6, 0.8], atol=1e-7)
    assert_allclose(
        evaluate(one_step_model, result.solutions["last"].policy).returns,
        [0.46, 0.2, 0.3],
        atol=1e-7,
    )
    for key in ("primal_residual", "dual_residual"):
        assert result.diagnostics[key] <= 1e-9
    if adaptive:
        assert result.diagnostics["rho_updates"] > 0


@settings(max_examples=15)
@given(feasible_lp_instances(min_states=2, max_states=3, min_slack=0.1))
def test_admm_lp_stopping_status_and_solution_on_random_models(instance):
    model, budgets, _ = instance
    max_iter, tol = 4000, 1e-7
    result = lp_solvers.solve_admm(
        model, budgets, alpha=1.6, adaptive=True, max_iter=max_iter, tol=tol
    )
    ev = evaluate(model, result.solutions["last"].policy)
    last = result.trace[-1]
    assert_allclose(result.solutions["last"].edge_occupancy, ev.edge_occupancy)
    assert_allclose(
        [last.variants["last"][k] for k in ("reward", "cost1", "cost2")], ev.returns
    )

    residuals = [
        result.diagnostics[key] for key in ("primal_residual", "dual_residual")
    ]
    assert np.all(np.isfinite(residuals))
    if result.status == "iteration_limit":
        assert last.iteration == max_iter
        assert max(residuals) > tol
    else:
        assert result.status == "converged"
        assert max(residuals) <= tol
        ref = lp_solvers.solve_exact(model, budgets)
        assert ref.status == "optimal"
        assert np.all(ev.cost_returns <= budgets + 1e-5)
        assert_allclose(
            ev.reward_return,
            float(model.r @ ref.solutions["last"].edge_occupancy),
            atol=1e-4,
        )


@pytest.mark.parametrize("normalize", [False, True])
def test_optimistic_npg_prediction_and_correction(
    sequential_model, normalize, monkeypatch
):
    from icu_sepsis_cmdp.solvers import policy_runner
    from icu_sepsis_cmdp.solvers.lp import optimistic_npg_pd

    model = sequential_model
    pi = model.expert
    base = evaluate(model, pi)
    budgets = base.cost_returns * [0.6, 1.1]
    scale = budgets if normalize else np.ones(2)
    eta, dual_step = 0.6, 0.15
    # Q and advantage differ only by a state-dependent softmax offset.
    predicted = policy_from_logits(model, np.log(pi) + eta * base.reward_q)
    pred_ev = evaluate(model, predicted)
    pred_prices = np.maximum(0, dual_step * (base.cost_returns - budgets) / scale**2)
    corrected = policy_from_logits(
        model, np.log(pi) + eta * (pred_ev.reward_q - pred_prices @ pred_ev.cost_q)
    )
    corrected_prices = np.maximum(
        0, dual_step * (pred_ev.cost_returns - budgets) / scale**2
    )
    observed = []

    def counted_evaluate(model, policy, **kwargs):
        observed.append(policy.copy())
        return evaluate(model, policy, **kwargs)

    monkeypatch.setattr(policy_runner, "evaluate", counted_evaluate)
    monkeypatch.setattr(policy_runner, "_evaluate_normalized", counted_evaluate)
    monkeypatch.setattr(optimistic_npg_pd, "_evaluate_normalized", counted_evaluate)
    result = lp_solvers.solve_optimistic_npg_pd(
        model, budgets, max_iter=1, eta=eta, dual_step=dual_step, normalize=normalize
    )
    assert_allclose(observed, [pi, predicted, corrected], atol=1e-13, rtol=0)
    assert [p.evaluations for p in result.trace] == [1, len(observed)]
    assert_allclose(result.trace[-1].input_prices, pred_prices)
    assert_allclose(result.budget_multipliers, corrected_prices)
    for variant in ("last", "avg", "tail"):
        assert_allclose(result.solutions[variant].policy, corrected)
        assert_allclose(
            result.solutions[variant].edge_occupancy,
            evaluate(model, corrected).edge_occupancy,
        )


def test_optimistic_npg_last_converges_at_two_budget_kink(one_step_model):
    budgets = np.array([0.25, 0.35])
    result = lp_solvers.solve_optimistic_npg_pd(
        one_step_model, budgets, eta=1.0, dual_step=1.0, max_iter=1200, log_every=200
    )
    last = result.solutions["last"]
    assert_allclose(last.edge_occupancy, [0.4, 0.25, 0.35, 0, 0], atol=1e-8, rtol=0)
    assert_allclose(result.budget_multipliers, [0.6, 0.8], atol=1e-8, rtol=0)
    ev = evaluate(one_step_model, last.policy)
    assert np.max(ev.cost_returns - budgets) <= 1e-8
    upper, _, _ = fixed_price_dual(one_step_model, budgets, result.budget_multipliers)
    assert abs(upper - ev.reward_return) <= 1e-8
    assert result.diagnostics["policy_evaluations"] == 2401
