"""Property-based and analytic tests for exact MDP operators and fixed-price duals."""

import itertools
from unittest.mock import patch

from hypothesis import given, strategies as st
import numpy as np
from numpy.testing import assert_allclose
import pytest

from icu_sepsis_cmdp.core import (
    duals,
    evaluate,
    evaluation,
    expert_budgets,
    finite_kl_subgraph,
    finite_kl_support,
    fixed_price_dual,
    policy_structure,
    recover_policy,
    state_softmax,
    trajectory_kl,
    trajectory_kl_dual,
    uniform_policy,
    visit_weighted_kl,
)
from tests.strategies import finite_floats, absorbing_models, make_model, policies_for


@given(st.data())
def test_evaluate_identities_and_bellman_equations(data):
    model = data.draw(absorbing_models(gamma=None, allow_unreachable=True))
    policy = data.draw(policies_for(model))
    ev = evaluate(model, policy)

    assert_allclose(model.B @ ev.edge_occupancy, model.d0, atol=1e-11)
    assert_allclose(
        ev.state_occupancy,
        np.bincount(model.states, ev.edge_occupancy, minlength=model.n),
        atol=1e-11,
    )
    assert_allclose(
        ev.edge_occupancy, policy * ev.state_occupancy[model.states], atol=1e-11
    )

    signals = np.vstack((model.r, model.C))
    assert_allclose(ev.returns, signals @ ev.edge_occupancy, atol=1e-11)
    assert_allclose(ev.reward_value @ model.d0, ev.reward_return, atol=1e-11)
    assert_allclose(ev.cost_values @ model.d0, ev.cost_returns, atol=1e-11)
    assert_allclose(
        ev.reward_q,
        model.r + model.gamma * (model.edge_transition @ ev.reward_value),
        atol=1e-11,
    )
    assert_allclose(
        ev.cost_q,
        model.C + model.gamma * (model.edge_transition @ ev.cost_values.T).T,
        atol=1e-11,
    )
    assert_allclose(
        ev.reward_value,
        np.bincount(model.states, policy * ev.reward_q, minlength=model.n),
        atol=1e-11,
    )

    recovered = recover_policy(model, ev.edge_occupancy)
    for s in range(model.n):
        mask = model.states == s
        if ev.state_occupancy[s] > 1e-10:
            assert_allclose(recovered[mask], policy[mask], atol=1e-10)
        elif ev.state_occupancy[s] <= 0.0:
            assert_allclose(recovered[mask], model.expert[mask], atol=1e-12)
        else:
            assert np.all(recovered[mask] >= 0.0)
            assert_allclose(recovered[mask].sum(), 1.0, atol=1e-12)
    assert_allclose(
        recover_policy(model, np.zeros_like(model.r)), model.expert, atol=1e-12
    )


def test_exact_policy_values_analytic(sequential_model):
    result = evaluate(sequential_model, sequential_model.expert)
    # P(visit 1 after 0) = 0.52, P(stay in 1) = 0.09.
    nu = np.array([1.0, 0.52 / 0.91])
    mu = nu[sequential_model.states] * sequential_model.expert
    assert_allclose(result.state_occupancy, nu)
    assert_allclose(result.edge_occupancy, mu)


@given(absorbing_models(gamma=0.8))
def test_discounted_evaluation_dense_and_sparse_agree(model):
    dense = evaluate(model, model.expert)
    with patch.object(evaluation, "DENSE_SOLVE_MAX_STATES", 0):
        sparse = evaluate(model, model.expert)

    assert_allclose(dense.reward_value, sparse.reward_value, atol=1e-12, rtol=0)
    assert_allclose(dense.cost_values, sparse.cost_values, atol=1e-12, rtol=0)
    assert_allclose(dense.state_occupancy, sparse.state_occupancy, atol=1e-12, rtol=0)
    assert_allclose(dense.edge_occupancy, sparse.edge_occupancy, atol=1e-12, rtol=0)


def test_trajectory_dual_dense_and_sparse_agree(sequential_model, monkeypatch):
    budgets = [1.0, 1.0, 0.5]
    prices = [0.1, 0.2, 0.3]
    dense = trajectory_kl_dual(sequential_model, budgets, prices)
    monkeypatch.setattr(duals, "DENSE_SOLVE_MAX_STATES", 0)
    monkeypatch.setattr(evaluation, "DENSE_SOLVE_MAX_STATES", 0)
    sparse = trajectory_kl_dual(sequential_model, budgets, prices)

    assert_allclose(dense.objective, sparse.objective, atol=1e-12, rtol=0)
    assert_allclose(dense.policy, sparse.policy, atol=1e-12, rtol=0)
    assert_allclose(dense.value, sparse.value, atol=1e-12, rtol=0)
    assert_allclose(dense.budget_slack, sparse.budget_slack, atol=1e-12, rtol=0)
    assert max(dense.bellman_residual, sparse.bellman_residual) <= 1e-12


def test_unreachable_state_roundoff_preserves_trajectory_kl():
    # State 0 loops with probability 2/3 and cannot reach state 1.
    model = make_model(
        [0, 0, 1],
        [0, 1, 0],
        [[0, 0], [2 / 3, 0], [47 / 135, 8 / 45]],
        [0, 0, 0],
        np.zeros((2, 3)),
        [1, 0],
        [0.5, 0.5, 1],
    )
    ev = evaluate(model, [0, 1, 1])
    assert np.all(ev.state_occupancy >= 0)
    assert np.all(ev.edge_occupancy >= 0)
    assert_allclose(ev.state_occupancy, [3, 0], atol=1e-14)
    assert_allclose(model.B @ ev.edge_occupancy, model.d0, atol=1e-14)
    assert_allclose(trajectory_kl(model, ev.edge_occupancy), 3 * np.log(2))


@given(st.data())
def test_state_softmax_invariance_and_masking(data):
    model = data.draw(absorbing_models(min_actions=2, max_actions=4))
    m = len(model.r)
    logits = np.array([data.draw(finite_floats(-30.0, 30.0)) for _ in range(m)])
    masked = logits.copy()
    for s in range(model.n):
        indices = np.flatnonzero(model.states == s)
        drop_flags = data.draw(
            st.lists(st.booleans(), min_size=len(indices), max_size=len(indices))
        )
        keep = data.draw(st.integers(0, len(indices) - 1))
        for i, edge in enumerate(indices):
            if i != keep and drop_flags[i]:
                masked[edge] = -np.inf

    shifts = np.array([data.draw(finite_floats(-50.0, 50.0)) for _ in range(model.n)])
    probs = state_softmax(model, masked)
    shifted = state_softmax(model, masked + shifts[model.states])
    assert_allclose(probs, shifted, atol=1e-12)
    assert np.all(probs >= 0.0)
    assert_allclose(
        np.bincount(model.states, probs, minlength=model.n), 1.0, atol=1e-12
    )
    assert_allclose(probs[np.isneginf(masked)], 0.0)


@given(st.data())
def test_trajectory_kl_and_evaluate_with_kl_consistency(data):
    model = data.draw(
        absorbing_models(gamma=1.0, allow_zero_prior=True, allow_unreachable=True)
    )
    policy = data.draw(policies_for(model, respect_expert_support=True))
    ev = evaluate(model, policy, with_kl=True)
    assert ev.kl_value is not None

    kl = trajectory_kl(model, ev.edge_occupancy)
    assert kl >= 0.0
    assert_allclose(ev.kl_value @ model.d0, kl, atol=1e-11)
    assert trajectory_kl(model, evaluate(model, model.expert).edge_occupancy) < 1e-13

    local_kl = np.bincount(
        model.states,
        np.where(
            policy > 0,
            policy
            * np.log(np.maximum(policy, 1e-300) / np.maximum(model.expert, 1e-300)),
            0.0,
        ),
        minlength=model.n,
    )
    expected_kl_v = local_kl + np.bincount(
        model.states,
        policy * (model.edge_transition @ ev.kl_value),
        minlength=model.n,
    )
    assert_allclose(ev.kl_value, expected_kl_v, atol=1e-11)

    zero_edges = np.flatnonzero(model.expert == 0)
    if len(zero_edges) > 0:
        bad_mu = ev.edge_occupancy.copy()
        bad_mu[zero_edges[0]] = 0.1
        assert np.isinf(trajectory_kl(model, bad_mu))


def test_path_kl_analytic(sequential_model):
    policy = np.array([0.8, 0.2, 0.4, 0.6])
    visits = (0.8 * 0.8 + 0.2 * 0.1) / (1.0 - 0.4 * 0.3)
    local = policy * np.log(policy / sequential_model.expert)
    expected = local[:2].sum() + visits * local[2:].sum()
    assert_allclose(
        trajectory_kl(
            sequential_model, evaluate(sequential_model, policy).edge_occupancy
        ),
        expected,
    )


@given(st.data())
def test_fixed_price_dual_weak_duality_and_warm_start(data):
    model = data.draw(absorbing_models(gamma=None, allow_unreachable=True))
    policy = data.draw(policies_for(model))
    budgets = np.array([data.draw(finite_floats(0.0, 5.0)) for _ in range(2)])
    prices = np.array([data.draw(finite_floats(0.0, 5.0)) for _ in range(2)])

    upper, edges, residual = fixed_price_dual(model, budgets, prices)
    assert residual <= 1e-12
    ev = evaluate(model, policy)
    lagrangian = ev.reward_return + float(prices @ (budgets - ev.cost_returns))
    assert upper >= lagrangian - 1e-10

    warm_upper, _, warm_residual = fixed_price_dual(model, budgets, prices, edges)
    assert warm_residual <= 1e-12
    assert_allclose(warm_upper, upper, atol=1e-12)


@given(st.data())
def test_fixed_price_dual_matches_deterministic_optimum(data):
    model = data.draw(
        absorbing_models(min_states=2, max_states=3, min_actions=1, max_actions=3)
    )
    budgets = np.array([data.draw(finite_floats(0.0, 3.0)) for _ in range(2)])
    prices = np.array([data.draw(finite_floats(0.0, 3.0)) for _ in range(2)])

    state_edges = [np.flatnonzero(model.states == s) for s in range(model.n)]
    best = -np.inf
    for combo in itertools.product(*state_edges):
        det_policy = np.zeros_like(model.r)
        det_policy[list(combo)] = 1.0
        ev = evaluate(model, det_policy)
        value = ev.reward_return + float(prices @ (budgets - ev.cost_returns))
        best = max(best, value)

    upper, _, residual = fixed_price_dual(model, budgets, prices)
    assert residual <= 1e-12
    assert_allclose(upper, best, atol=1e-10)


@given(st.data())
def test_trajectory_kl_dual_weak_duality_and_envelope_gradient(data):
    model = data.draw(
        absorbing_models(gamma=1.0, allow_zero_prior=True, allow_unreachable=True)
    )
    policy = data.draw(policies_for(model, respect_expert_support=True))
    budgets = np.array([data.draw(finite_floats(0.1, 3.0)) for _ in range(3)])
    prices = np.array([data.draw(finite_floats(0.05, 2.0)) for _ in range(3)])

    dual = trajectory_kl_dual(model, budgets, prices)
    assert dual.bellman_residual <= 1e-11

    cand_ev = evaluate(model, policy)
    cand_kl = trajectory_kl(model, cand_ev.edge_occupancy)
    cand_lagrangian = cand_ev.reward_return + float(
        prices @ (budgets - np.r_[cand_ev.cost_returns, cand_kl])
    )
    assert dual.objective >= cand_lagrangian - 1e-10

    dual_ev = evaluate(model, dual.policy)
    assert_allclose(
        dual.objective,
        dual_ev.reward_return + float(prices @ dual.budget_slack),
        atol=1e-11,
    )

    reachable, edges = finite_kl_support(model)
    q = model.r - prices[:2] @ model.C + model.edge_transition @ dual.value
    assert_allclose(
        dual.policy[edges],
        model.expert[edges]
        * np.exp((q[edges] - dual.value[model.states[edges]]) / prices[2]),
        atol=1e-10,
    )
    assert_allclose(dual.policy[~edges], model.expert[~edges], atol=1e-12)
    assert_allclose(dual.value[~reachable], 0.0)

    step_size = 1e-5
    for i, direction in enumerate(step_size * np.eye(3)):
        plus = trajectory_kl_dual(model, budgets, prices + direction)
        minus = trajectory_kl_dual(model, budgets, prices - direction)
        assert_allclose(
            (plus.objective - minus.objective) / (2.0 * step_size),
            dual.budget_slack[i],
            atol=1e-7,
        )


@pytest.mark.parametrize("tau", [0, 1e-16, 0.2])
def test_trajectory_kl_dual_reduced_support(one_step_model, tau):
    one_step_model.expert = np.array([0.6, 0.4, 0.0, 0.25, 0.75])
    dual = trajectory_kl_dual(one_step_model, [1, 1, 1], [0, 0, tau])
    assert dual.bellman_residual < 1e-12
    assert dual.policy[2] == 0.0
    assert_allclose(dual.policy[3:], one_step_model.expert[3:])
    if tau < 1e-10:
        assert_allclose(dual.policy[:3], [0.0, 1.0, 0.0])
        assert_allclose(dual.objective, 0.7, atol=1e-14)
    else:
        assert np.all(dual.policy[:2] > 0.0)


@pytest.mark.parametrize("weights", [[0.5, 0.4], [-0.1, 1.1], [np.nan, 0.0]])
def test_evaluate_rejects_invalid_external_policy(binary_model, weights):
    with pytest.raises(ValueError, match="policy"):
        evaluate(binary_model, weights)


def test_mdp_ops_input_validation(one_step_model):
    with pytest.raises(ValueError):
        fixed_price_dual(one_step_model, [0.2, 0.3], [-0.1, 0.0])
    with pytest.raises(ValueError):
        trajectory_kl_dual(one_step_model, [1, 1, 1], [0.0, 0.0, -0.1])

    one_step_model.gamma = 0.9
    with pytest.raises(ValueError, match="gamma=1"):
        trajectory_kl(one_step_model, np.zeros_like(one_step_model.r))
    with pytest.raises(ValueError, match="gamma=1"):
        trajectory_kl_dual(one_step_model, [1, 1, 1], [0, 0, 1])


@given(st.data())
def test_uniform_policy_structure_budgets_and_visit_weighted_kl(data):
    model = data.draw(absorbing_models(min_actions=2, max_actions=4))
    uni = uniform_policy(model)
    assert_allclose(np.bincount(model.states, uni, minlength=model.n), 1.0, atol=1e-12)
    ev_uni = evaluate(model, uni)
    struct = policy_structure(model, ev_uni.edge_occupancy)
    assert struct["randomized_states"] >= 1
    assert struct["extra_actions"] >= struct["randomized_states"]

    expert_costs = evaluate(model, model.expert).cost_returns
    assert_allclose(expert_budgets(model, 0.9), 0.9 * expert_costs)
    assert_allclose(
        expert_budgets(model, [0.7, 1.1]), np.array([0.7, 1.1]) * expert_costs
    )
    with pytest.raises(ValueError, match="budget factor"):
        expert_budgets(model, -0.1)

    other = data.draw(policies_for(model))
    assert visit_weighted_kl(model, ev_uni.edge_occupancy, uni, uni) == pytest.approx(
        0.0, abs=1e-14
    )
    assert visit_weighted_kl(model, ev_uni.edge_occupancy, uni, other) >= 0.0


@given(st.data())
def test_trajectory_kl_dual_support_cache_and_warm_value(data):
    model = data.draw(
        absorbing_models(gamma=1.0, allow_zero_prior=True, allow_unreachable=True)
    )
    budgets = np.array([data.draw(finite_floats(0.1, 2.0)) for _ in range(3)])
    prices = np.array([data.draw(finite_floats(0.05, 1.5)) for _ in range(3)])
    support = finite_kl_subgraph(model)

    cold = trajectory_kl_dual(model, budgets, prices)
    warm_full = trajectory_kl_dual(
        model, budgets, prices, support=support, value=cold.value * 0.95
    )
    warm_sub = trajectory_kl_dual(
        model,
        budgets,
        prices,
        support=support,
        value=cold.value[support.reachable],
    )
    for warm in (warm_full, warm_sub):
        assert warm.bellman_residual <= 1e-12
        assert_allclose(warm.objective, cold.objective, atol=1e-11)
        assert_allclose(warm.value, cold.value, atol=1e-11)
        assert_allclose(warm.policy, cold.policy, atol=1e-11)
