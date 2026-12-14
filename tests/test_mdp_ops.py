"""Property-based and analytic tests for exact MDP operators and fixed-price duals."""

import itertools
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

from icu_sepsis_cmdp.core import (
    bellman,
    evaluate,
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
from tests.strategies import absorbing_models, finite_floats, make_model, policies_for


@given(st.data())
def test_evaluate_identities_and_bellman_equations(data):
    model = data.draw(absorbing_models(gamma=None, allow_unreachable=True))
    policy = data.draw(policies_for(model))
    ev = evaluate(model, policy)

    assert_allclose(
        model.flow @ ev.edge_occupancy, model.initial_distribution, atol=1e-11
    )
    assert_allclose(
        ev.state_occupancy,
        np.bincount(model.edge_states, ev.edge_occupancy, minlength=model.n_states),
        atol=1e-11,
    )
    assert_allclose(
        ev.edge_occupancy, policy * ev.state_occupancy[model.edge_states], atol=1e-11
    )

    signals = np.vstack((model.reward, model.costs))
    assert_allclose(ev.returns, signals @ ev.edge_occupancy, atol=1e-11)
    assert_allclose(
        ev.reward_value @ model.initial_distribution, ev.reward_return, atol=1e-11
    )
    assert_allclose(
        ev.cost_values @ model.initial_distribution, ev.cost_returns, atol=1e-11
    )
    assert_allclose(
        ev.reward_q,
        model.reward
        + model.discount_factor * (model.edge_transition @ ev.reward_value),
        atol=1e-11,
    )
    assert_allclose(
        ev.cost_q,
        model.costs
        + model.discount_factor * (model.edge_transition @ ev.cost_values.T).T,
        atol=1e-11,
    )
    assert_allclose(
        ev.reward_value,
        np.bincount(model.edge_states, policy * ev.reward_q, minlength=model.n_states),
        atol=1e-11,
    )

    recovered = recover_policy(model, ev.edge_occupancy)
    for s in range(model.n_states):
        mask = model.edge_states == s
        if ev.state_occupancy[s] > 1e-10:
            assert_allclose(recovered[mask], policy[mask], atol=1e-10)
        elif ev.state_occupancy[s] <= 0.0:
            assert_allclose(recovered[mask], model.reference_policy[mask], atol=1e-12)
        else:
            assert np.all(recovered[mask] >= 0.0)
            assert_allclose(recovered[mask].sum(), 1.0, atol=1e-12)
    assert_allclose(
        recover_policy(model, np.zeros_like(model.reward)),
        model.reference_policy,
        atol=1e-12,
    )


def test_exact_policy_values_analytic(sequential_model):
    result = evaluate(sequential_model, sequential_model.reference_policy)
    # P(visit 1 after 0) = 0.52, P(stay in 1) = 0.09.
    nu = np.array([1.0, 0.52 / 0.91])
    mu = nu[sequential_model.edge_states] * sequential_model.reference_policy
    assert_allclose(result.state_occupancy, nu)
    assert_allclose(result.edge_occupancy, mu)


@given(absorbing_models(gamma=0.8))
def test_discounted_evaluation_dense_and_sparse_agree(model):
    dense = evaluate(model, model.reference_policy)
    with patch.object(bellman, "DENSE_SOLVE_MAX_STATES", 0):
        sparse = evaluate(model, model.reference_policy)

    assert_allclose(dense.reward_value, sparse.reward_value, atol=1e-12, rtol=0)
    assert_allclose(dense.cost_values, sparse.cost_values, atol=1e-12, rtol=0)
    assert_allclose(dense.state_occupancy, sparse.state_occupancy, atol=1e-12, rtol=0)
    assert_allclose(dense.edge_occupancy, sparse.edge_occupancy, atol=1e-12, rtol=0)


def test_trajectory_dual_dense_and_sparse_agree(sequential_model, monkeypatch):
    budgets = [1.0, 1.0, 0.5]
    prices = [0.1, 0.2, 0.3]
    dense = trajectory_kl_dual(sequential_model, budgets, prices)
    monkeypatch.setattr(bellman, "DENSE_SOLVE_MAX_STATES", 0)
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
    assert_allclose(
        model.flow @ ev.edge_occupancy, model.initial_distribution, atol=1e-14
    )
    assert_allclose(trajectory_kl(model, ev.edge_occupancy), 3 * np.log(2))


@given(st.data())
def test_state_softmax_invariance_and_masking(data):
    model = data.draw(absorbing_models(min_actions=2, max_actions=4))
    m = model.n_edges
    logits = np.array([data.draw(finite_floats(-30.0, 30.0)) for _ in range(m)])
    masked = logits.copy()
    for s in range(model.n_states):
        indices = np.flatnonzero(model.edge_states == s)
        drop_flags = data.draw(
            st.lists(st.booleans(), min_size=len(indices), max_size=len(indices))
        )
        keep = data.draw(st.integers(0, len(indices) - 1))
        for i, edge in enumerate(indices):
            if i != keep and drop_flags[i]:
                masked[edge] = -np.inf

    shifts = np.array(
        [data.draw(finite_floats(-50.0, 50.0)) for _ in range(model.n_states)]
    )
    probs = state_softmax(model, masked)
    shifted = state_softmax(model, masked + shifts[model.edge_states])
    assert_allclose(probs, shifted, atol=1e-12)
    assert np.all(probs >= 0.0)
    assert_allclose(
        np.bincount(model.edge_states, probs, minlength=model.n_states), 1.0, atol=1e-12
    )
    assert_allclose(probs[np.isneginf(masked)], 0.0)


@given(st.data())
def test_trajectory_kl_and_evaluate_with_kl_consistency(data):
    model = data.draw(absorbing_models(allow_zero_prior=True, allow_unreachable=True))
    policy = data.draw(policies_for(model, respect_expert_support=True))
    ev = evaluate(model, policy, with_kl=True)
    assert ev.kl_value is not None

    kl = trajectory_kl(model, ev.edge_occupancy)
    assert kl >= 0.0
    assert_allclose(ev.kl_value @ model.initial_distribution, kl, atol=1e-11)
    assert (
        trajectory_kl(model, evaluate(model, model.reference_policy).edge_occupancy)
        < 1e-13
    )

    local_kl = np.bincount(
        model.edge_states,
        np.where(
            policy > 0,
            policy
            * np.log(
                np.maximum(policy, 1e-300) / np.maximum(model.reference_policy, 1e-300)
            ),
            0.0,
        ),
        minlength=model.n_states,
    )
    expected_kl_v = local_kl + np.bincount(
        model.edge_states,
        policy * (model.edge_transition @ ev.kl_value),
        minlength=model.n_states,
    )
    assert_allclose(ev.kl_value, expected_kl_v, atol=1e-11)

    zero_edges = np.flatnonzero(model.reference_policy == 0)
    if len(zero_edges) > 0:
        bad_mu = ev.edge_occupancy.copy()
        bad_mu[zero_edges[0]] = 0.1
        assert np.isinf(trajectory_kl(model, bad_mu))


def test_path_kl_analytic(sequential_model):
    policy = np.array([0.8, 0.2, 0.4, 0.6])
    visits = (0.8 * 0.8 + 0.2 * 0.1) / (1.0 - 0.4 * 0.3)
    local = policy * np.log(policy / sequential_model.reference_policy)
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

    dual = fixed_price_dual(model, budgets, prices)
    assert dual.bellman_residual <= 1e-12
    ev = evaluate(model, policy)
    lagrangian = ev.reward_return + float(prices @ (budgets - ev.cost_returns))
    assert dual.objective >= lagrangian - 1e-10

    warm = fixed_price_dual(model, budgets, prices, dual.greedy_edges)
    assert warm.bellman_residual <= 1e-12
    assert_allclose(warm.objective, dual.objective, atol=1e-12)


@given(st.data())
def test_fixed_price_dual_matches_deterministic_optimum(data):
    model = data.draw(absorbing_models(max_states=3))
    budgets = np.array([data.draw(finite_floats(0.0, 3.0)) for _ in range(2)])
    prices = np.array([data.draw(finite_floats(0.0, 3.0)) for _ in range(2)])

    state_edges = [
        np.flatnonzero(model.edge_states == s) for s in range(model.n_states)
    ]
    best = -np.inf
    for combo in itertools.product(*state_edges):
        det_policy = np.zeros_like(model.reward)
        det_policy[list(combo)] = 1.0
        ev = evaluate(model, det_policy)
        value = ev.reward_return + float(prices @ (budgets - ev.cost_returns))
        best = max(best, value)

    dual = fixed_price_dual(model, budgets, prices)
    assert dual.bellman_residual <= 1e-12
    assert_allclose(dual.objective, best, atol=1e-10)


@given(st.data())
def test_trajectory_kl_dual_weak_duality_and_envelope_gradient(data):
    model = data.draw(absorbing_models(allow_zero_prior=True, allow_unreachable=True))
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
    q = model.reward - prices[:2] @ model.costs + model.edge_transition @ dual.value
    assert_allclose(
        dual.policy[edges],
        model.reference_policy[edges]
        * np.exp((q[edges] - dual.value[model.edge_states[edges]]) / prices[2]),
        atol=1e-10,
    )
    assert_allclose(dual.policy[~edges], model.reference_policy[~edges], atol=1e-12)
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
    one_step_model.reference_policy = np.array([0.6, 0.4, 0.0, 0.25, 0.75])
    dual = trajectory_kl_dual(one_step_model, [1, 1, 1], [0, 0, tau])
    assert dual.bellman_residual < 1e-12
    assert dual.policy[2] == 0.0
    assert_allclose(dual.policy[3:], one_step_model.reference_policy[3:])
    if tau < 1e-10:
        assert_allclose(dual.policy[:3], [0.0, 1.0, 0.0])
        assert_allclose(dual.objective, 0.7, atol=1e-14)
    else:
        assert np.all(dual.policy[:2] > 0.0)


def test_trajectory_kl_requires_undiscounted_model(one_step_model):
    one_step_model.discount_factor = 0.9
    with pytest.raises(ValueError, match="gamma=1"):
        trajectory_kl(one_step_model, np.zeros_like(one_step_model.reward))
    with pytest.raises(ValueError, match="gamma=1"):
        trajectory_kl_dual(one_step_model, [1, 1, 1], [0, 0, 1])


@given(st.data())
def test_uniform_policy_structure_budgets_and_visit_weighted_kl(data):
    model = data.draw(absorbing_models(min_actions=2, max_actions=4))
    uni = uniform_policy(model)
    assert_allclose(
        np.bincount(model.edge_states, uni, minlength=model.n_states), 1.0, atol=1e-12
    )
    ev_uni = evaluate(model, uni)
    struct = policy_structure(model, ev_uni.edge_occupancy)
    assert struct["randomized_states"] >= 1
    assert struct["extra_actions"] >= struct["randomized_states"]

    expert_costs = evaluate(model, model.reference_policy).cost_returns
    assert_allclose(expert_budgets(model, 0.9), 0.9 * expert_costs)
    assert_allclose(
        expert_budgets(model, [0.7, 1.1]), np.array([0.7, 1.1]) * expert_costs
    )
    other = data.draw(policies_for(model))
    assert visit_weighted_kl(model, ev_uni.edge_occupancy, uni, uni) == pytest.approx(
        0.0, abs=1e-14
    )
    assert visit_weighted_kl(model, ev_uni.edge_occupancy, uni, other) >= 0.0


@given(st.data())
def test_trajectory_kl_dual_support_cache_and_warm_value(data):
    model = data.draw(absorbing_models(allow_zero_prior=True, allow_unreachable=True))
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


@given(absorbing_models(allow_unreachable=True, allow_zero_prior=True))
def test_compact_support_round_trip(model):
    support = finite_kl_subgraph(model)
    compact = support.restrict_model(model)
    assert compact.n_edges == support.edges.sum()
    assert compact.n_states == support.reachable.sum()
    assert_allclose(compact.edge_actions, model.edge_actions[support.edges])

    policy = uniform_policy(compact)
    full_policy = support.expand_policy(model, policy)
    compact_eval = evaluate(compact, policy)
    full_eval = evaluate(model, full_policy)
    assert_allclose(full_eval.returns, compact_eval.returns, atol=1e-12)
    assert_allclose(
        full_eval.edge_occupancy,
        support.expand_occupancy(compact_eval.edge_occupancy),
        atol=1e-12,
    )
    value = support.expand_value(compact_eval.reward_value)
    assert_allclose(value[support.reachable], full_eval.reward_value[support.reachable])
    assert_allclose(value[~support.reachable], 0.0)


def test_face_expansion_resets_excluded_actions(one_step_model):
    from icu_sepsis_cmdp.core import FiniteKLSupport

    model = one_step_model
    allowed = np.arange(model.n_edges) == 0
    face = FiniteKLSupport.from_masks(model, *finite_kl_support(model, allowed=allowed))
    assert_allclose(face.reference_policy, model.reference_policy[:1])
    policy = face.expand_policy(model, np.ones(1))
    assert_allclose(policy[:3], [1, 0, 0])
    assert_allclose(policy[3:], model.reference_policy[3:])
    assert_allclose(model.reference_policy[:1], face.reference_policy)
