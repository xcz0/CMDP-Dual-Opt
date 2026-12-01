"""Property-based and analytic tests for exact and iterative LP CMDP solvers."""

from dataclasses import replace

from hypothesis import given, settings, strategies as st
import numpy as np
from numpy.testing import assert_allclose
import pytest

from icu_sepsis_cmdp.core import evaluate, fixed_price_dual, recover_policy
from icu_sepsis_cmdp.solvers.lp import admm as admm_lp, alm_npg, exact as lp_exact, npg_pd, pd_pg
from tests.strategies import (
    absorbing_models,
    feasible_lp_instances,
    policy_from_logits,
)


@given(feasible_lp_instances(allow_unreachable=True))
def test_lp_exact_strong_duality_kkt_and_finite_randomization(instance):
    model, budgets, witness = instance
    res = lp_exact.solve(model, budgets, verify_dual=True)
    assert res.status == "optimal"
    assert res.policy is not None
    assert res.edge_occupancy is not None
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
    assert_allclose(upper, float(res.edge_occupancy @ model.r), atol=1e-7)
    assert res.diagnostics["extra_actions"] <= 2

    witness_reward = evaluate(model, witness).reward_return
    assert evaluate(model, res.policy).reward_return >= witness_reward - 1e-8


def test_lp_exact_analytic_optimum_unconstrained_and_infeasible(one_step_model):
    result = lp_exact.solve(one_step_model, [0.2, 0.3])
    assert result.status == "optimal"
    assert_allclose(result.edge_occupancy, [0.5, 0.2, 0.3, 0, 0], atol=1e-8)
    assert_allclose(result.budget_multipliers, [0.6, 0.8], atol=1e-8)
    assert_allclose(
        recover_policy(one_step_model, result.edge_occupancy),
        [0.5, 0.2, 0.3, 0.25, 0.75],
    )
    assert_allclose(evaluate(one_step_model, result.policy).returns, [0.46, 0.2, 0.3])
    assert np.count_nonzero(result.edge_occupancy > 1e-8) - 1 == 2

    free = lp_exact.solve(one_step_model, None)
    assert free.status == "optimal"
    assert_allclose(evaluate(one_step_model, free.policy).returns, [0.9, 0, 1])

    # Every visit to the initial state costs at least one unit.
    one_step_model.C[0] += 1.0
    assert lp_exact.solve(one_step_model, [0.9, 2.0]).status == "infeasible"


@given(st.data())
def test_lp_exact_action_caps_property(data):
    model, budgets, witness = data.draw(feasible_lp_instances(allow_unreachable=True))
    edge = data.draw(st.integers(0, len(model.r) - 1))
    cap_slack = data.draw(
        st.floats(
            0.0, 0.3, allow_nan=False, allow_infinity=False, allow_subnormal=False
        )
    )
    cap = min(1.0, float(witness[edge]) + cap_slack)
    caps = {(int(model.states[edge]), int(model.actions[edge])): cap}

    uncapped = lp_exact.solve(model, budgets)
    capped = lp_exact.solve(model, budgets, action_caps=caps)
    assert uncapped.status == "optimal"
    assert capped.status == "optimal"
    assert capped.policy is not None
    assert abs(capped.diagnostics["explicit_duality_gap"]) <= 1e-8

    ev = evaluate(model, capped.policy)
    if ev.state_occupancy[model.states[edge]] > 1e-10:
        assert capped.policy[edge] <= cap + 1e-8
    assert ev.reward_return <= float(uncapped.edge_occupancy @ model.r) + 1e-8


def test_lp_exact_action_caps_analytic_and_validation(two_state_model):
    budgets = 0.9 * evaluate(two_state_model, two_state_model.expert).cost_returns
    caps = {(0, 3): 0.3, (1, 3): 0.6}
    result = lp_exact.solve(two_state_model, budgets, action_caps=caps)
    assert result.status == "optimal"
    assert_allclose(result.policy, [0.7, 0.3, 0.4, 0.6])
    assert_allclose(
        result.edge_occupancy,
        result.policy * two_state_model.d0[two_state_model.states],
    )
    expected = 0.25 * (0.1 + 0.8 * 0.3) + 0.75 * (0.2 + 0.5 * 0.6)
    assert_allclose(result.diagnostics["explicit_dual_objective"], expected)
    assert_allclose(result.diagnostics["duality_gap"], 0, atol=1e-12)
    assert result.budget_multipliers is not None
    assert result.budget_multipliers.shape == (2,)

    for invalid in [{(0, 3): -0.1}, {(0, 15): 0.5}]:
        with pytest.raises(ValueError, match="Invalid action cap"):
            lp_exact.solve(two_state_model, budgets, action_caps=invalid)


@given(st.data())
def test_pd_pg_step_matches_finite_difference(data):
    model = data.draw(absorbing_models(allow_zero_prior=False, gamma=1.0))
    eta = data.draw(
        st.floats(
            0.1, 1.0, allow_nan=False, allow_infinity=False, allow_subnormal=False
        )
    )
    logits = np.log(model.expert)
    gradient = np.empty_like(logits)
    for i in range(len(logits)):
        delta = np.zeros_like(logits)
        delta[i] = 1e-5
        plus = evaluate(model, policy_from_logits(model, logits + delta)).reward_return
        minus = evaluate(model, policy_from_logits(model, logits - delta)).reward_return
        gradient[i] = (plus - minus) / 2e-5

    result = pd_pg.solve(model, [10.0, 10.0], eta=eta, max_iter=1)
    assert_allclose(
        result.policy,
        policy_from_logits(model, logits + eta * gradient),
        rtol=1e-6,
        atol=1e-7,
    )


@given(st.data())
def test_npg_pd_occupancy_averages_preserve_returns(data):
    model, budgets, _ = data.draw(feasible_lp_instances(max_states=3))
    steps = data.draw(st.integers(2, 6))
    half = steps // 2

    iterates = [npg_pd.solve(model, budgets, max_iter=k) for k in range(1, steps + 1)]
    mus = [item.edge_occupancy for item in iterates]
    mean_mu = np.mean(mus, axis=0)
    tail_mu = np.mean(mus[half:], axis=0)

    full = npg_pd.solve(
        model, budgets, max_iter=steps, checkpoints=[0, half], log_every=steps
    )
    assert_allclose(full.average_edge_occupancy, mean_mu, atol=1e-12)
    assert_allclose(full.tail_edge_occupancy, tail_mu, atol=1e-12)

    signals = np.vstack((model.r, model.C))
    avg_eval = evaluate(model, full.average_policy)
    assert_allclose(avg_eval.edge_occupancy, mean_mu, atol=1e-11)
    assert_allclose(avg_eval.returns, signals @ mean_mu, atol=1e-11)

    tail_eval = evaluate(model, full.tail_policy)
    assert_allclose(tail_eval.edge_occupancy, tail_mu, atol=1e-11)
    assert_allclose(tail_eval.returns, signals @ tail_mu, atol=1e-11)

    assert_allclose(full.checkpoints[0]["avg"], model.expert, atol=1e-12)
    assert_allclose(full.checkpoints[0]["tail"], model.expert, atol=1e-12)


@given(st.data())
def test_alm_npg_single_step_matches_effective_multiplier(data):
    model = data.draw(absorbing_models(allow_zero_prior=False, gamma=1.0))
    budgets = np.array(
        [
            data.draw(
                st.floats(
                    0.0,
                    2.0,
                    allow_nan=False,
                    allow_infinity=False,
                    allow_subnormal=False,
                )
            )
            for _ in range(2)
        ]
    )
    rho = data.draw(
        st.floats(
            0.1, 2.0, allow_nan=False, allow_infinity=False, allow_subnormal=False
        )
    )
    eta = data.draw(
        st.floats(
            0.1, 1.0, allow_nan=False, allow_infinity=False, allow_subnormal=False
        )
    )

    ev = evaluate(model, model.expert)
    effective = np.maximum(0.0, rho * (ev.cost_returns - budgets))
    lagrangian_q = ev.reward_q - effective @ ev.cost_q
    expected_policy = policy_from_logits(
        model, np.log(model.expert) + eta * lagrangian_q
    )

    result = alm_npg.solve(model, budgets, rho=rho, eta=eta, max_iter=1, inner_steps=1)
    assert_allclose(result.policy, expected_policy, atol=1e-11)
    expected_mult = np.maximum(
        0.0, rho * (evaluate(model, expected_policy).cost_returns - budgets)
    )
    assert_allclose(result.budget_multipliers, expected_mult, atol=1e-11)


@pytest.mark.parametrize("solver", [npg_pd, alm_npg])
@given(st.data())
def test_normalized_prices_match_explicitly_scaled_model(solver, data):
    model, budgets, _ = data.draw(
        feasible_lp_instances(max_states=3, positive_budgets=True)
    )
    scaled = replace(model, C=model.C / budgets[:, None])
    raw = solver.solve(scaled, np.ones(2), max_iter=3)
    norm = solver.solve(model, budgets, max_iter=3, normalize=True)

    assert_allclose(norm.policy, raw.policy, atol=1e-12)
    assert_allclose(
        norm.budget_multipliers, raw.budget_multipliers / budgets, atol=1e-12
    )
    assert_allclose(
        [norm.trace[-1]["cost1"], norm.trace[-1]["cost2"]],
        model.C @ norm.edge_occupancy,
        atol=1e-12,
    )


@pytest.mark.parametrize("solver", [npg_pd, alm_npg])
def test_normalized_prices_reject_nonpositive_budgets(sequential_model, solver):
    with pytest.raises(ValueError, match="positive budgets"):
        solver.solve(sequential_model, [0.0, 0.6], normalize=True)


@pytest.mark.parametrize(
    ("alpha", "adaptive", "rho"),
    [
        (1.0, False, 1.0),
        (1.6, False, 1.0),
        (1.6, True, 0.01),
    ],
)
def test_admm_lp_converges_to_analytic_optimum(one_step_model, alpha, adaptive, rho):
    result = admm_lp.solve(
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
        evaluate(one_step_model, result.policy).returns, [0.46, 0.2, 0.3], atol=1e-7
    )
    for key in ("primal_residual", "dual_residual"):
        assert result.diagnostics[key] <= 1e-9
    if adaptive:
        assert result.diagnostics["rho_updates"] > 0


@settings(max_examples=15)
@given(feasible_lp_instances(min_states=2, max_states=3, min_slack=0.1))
def test_admm_lp_matches_lp_exact_on_random_models(instance):
    model, budgets, _ = instance
    ref = lp_exact.solve(model, budgets)
    assert ref.status == "optimal"

    result = admm_lp.solve(
        model,
        budgets,
        rho=1.0,
        alpha=1.6,
        adaptive=True,
        max_iter=4000,
        tol=1e-7,
    )
    assert result.status == "converged"
    ev = evaluate(model, result.policy)
    assert np.all(ev.cost_returns <= budgets + 1e-5)
    assert_allclose(ev.reward_return, float(model.r @ ref.edge_occupancy), atol=1e-4)
