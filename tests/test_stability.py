"""Independent small-model checks of the regularized updates and their linearization."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import entr

from icu_sepsis_cmdp.analysis.stability import Setting, equilibrium, settings, spectrum
from icu_sepsis_cmdp.core import (
    evaluate,
    state_softmax,
    support_model,
    trajectory_kl,
    trajectory_kl_dual,
)
from icu_sepsis_cmdp.solvers import SolverResult, lp
from icu_sepsis_cmdp.solvers.lp.regularized import soft_model, solve
from icu_sepsis_cmdp.solvers.policy_runner import MirrorStep
from tests.strategies import make_model


def test_common_support_excludes_zero_prior_and_unreachable(one_step_model):
    model = replace(
        one_step_model, reference_policy=np.array([0.7, 0, 0.3, 0.25, 0.75])
    )
    cut = support_model(model)
    np.testing.assert_array_equal(cut.edge_actions, [0, 15])
    np.testing.assert_array_equal(cut.reference_policy, [0.7, 0.3])
    assert cut.n_states == 1
    np.testing.assert_allclose(
        evaluate(cut, cut.reference_policy).returns,
        evaluate(model, model.reference_policy).returns,
    )


@pytest.mark.parametrize("entropy", [False, True])
def test_regularized_gradient_and_one_step(entropy):
    # Action 0 can lead to a state with a different action count.
    m = make_model(
        [0, 0, 1, 1, 1],
        [0, 1, 0, 1, 2],
        [[0, 0.8], [0, 0], [0, 0], [0, 0.3], [0, 0.1]],
        [0.1, 0.2, 0.3, 0.6, 0.2],
        [[0, 1, 0, 1, 1], [1, 0, 1, 0, 1]],
        [1, 0],
        [0.2, 0.8, 0.1, 0.6, 0.3],
    )
    eta, tau = 0.3, 0.2
    x = np.log(m.reference_policy)
    p = m.reference_policy
    ev = evaluate(m, p, with_kl=True, with_entropy=True)
    log_prior = np.zeros_like(x) if entropy else x
    mirror = MirrorStep(np.ones(len(p), bool), log_prior, entropy=entropy)
    delta = mirror.increment(m, ev, x, np.zeros(2), eta, tau)
    q = delta * (1 + eta * tau) / eta
    grad = ev.edge_occupancy * (q - np.bincount(m.edge_states, p * q)[m.edge_states])

    def objective(logits):
        policy = state_softmax(m, logits)
        v = evaluate(m, policy)
        bonus = (
            v.state_occupancy @ np.bincount(m.edge_states, entr(policy))
            if entropy
            else -trajectory_kl(m, v.edge_occupancy)
        )
        return v.reward_return + tau * bonus

    h = 1e-5
    for j, direction in enumerate(np.eye(len(p))):
        assert grad[j] == pytest.approx(
            (objective(x + h * direction) - objective(x - h * direction)) / (2 * h),
            abs=1e-9,
        )
    result = solve(m, [1.0, 1.0], tau=tau, eta=eta, entropy=entropy, max_iter=1)
    np.testing.assert_allclose(result.last_solution.policy, state_softmax(m, x + delta))
    oracle = trajectory_kl_dual(soft_model(m, tau, entropy), [1, 1, 0], [0, 0, tau])
    assert objective(np.log(oracle.policy)) == pytest.approx(
        oracle.objective, abs=1e-12
    )


@pytest.mark.parametrize("family", ["fixed_kl", "exact_kl", "exp", "entropy"])
def test_full_finite_difference_jacobian(sequential_model, family):
    m = sequential_model
    tau = 0.2
    eta, dual_step = 0.6, 0.13
    # Stress the temperature feedback so the unstable price mode dominates.
    kl_step = 100.0 if family == "exp" else 0.17
    prices = np.array([0.15, 0.17, tau])
    entropy = family == "entropy"
    learned = family == "exp"
    opt = soft_model(m, tau, entropy)
    p = trajectory_kl_dual(opt, [1, 1, 1], prices).policy
    ev = evaluate(m, p, with_kl=True)
    limits = np.r_[ev.cost_returns, trajectory_kl(m, ev.edge_occupancy)]
    reference = SolverResult(
        status="optimal", budget_multipliers=prices if learned else prices[:2]
    )
    eq = equilibrium(m, limits, reference, tau, entropy=entropy, learned=learned)
    case = Setting(family, eta=eta, dual_step=dual_step, kl_step=kl_step)
    result = spectrum(eq, case, tau)
    x = np.log(p[1::2] / p[::2])
    params = prices if learned else prices[:2]

    def update(z):
        if family == "exact_kl":
            policy = trajectory_kl_dual(m, limits, np.r_[z, tau]).policy
            return np.maximum(
                0.0, z + dual_step * (evaluate(m, policy).cost_returns - limits[:2])
            )
        logits = np.zeros_like(p)
        logits[1::2] = z[:2]
        pp = z[2:]
        t = pp[2] if learned else tau
        v = evaluate(m, state_softmax(m, logits), with_kl=True, with_entropy=entropy)
        log_reference = np.zeros_like(p) if entropy else np.log(m.reference_policy)
        mirror = MirrorStep(np.ones(len(p), bool), log_reference, entropy=entropy)
        delta = mirror.increment(m, v, logits, pp, eta, t)
        policy = state_softmax(m, logits + delta)
        new = evaluate(m, policy)
        violation = (
            np.r_[new.cost_returns, trajectory_kl(m, new.edge_occupancy)] - limits
        )
        projected = np.maximum(
            0.0,
            pp
            + np.array([dual_step, dual_step, kl_step])[: len(pp)]
            * violation[: len(pp)],
        )
        return np.r_[np.log(policy[1::2] / policy[::2]), projected]

    z = params if family == "exact_kl" else np.r_[x, params]
    np.testing.assert_allclose(update(z), z, atol=1e-11)
    jac = np.column_stack(
        [(update(z + d * 1e-6) - update(z - d * 1e-6)) / 2e-6 for d in np.eye(len(z))]
    )
    assert result["spectral_radius"] == pytest.approx(
        max(abs(np.linalg.eigvals(jac))), abs=2e-8
    )
    if learned:
        assert result["stability"] == "unstable"
    if family != "exact_kl":
        assert result["policy_radius"] == pytest.approx(
            max(abs(np.linalg.eigvals(jac[:2, :2]))), abs=2e-8
        )


def test_lp_face_and_partly_active_projection():
    m = make_model(
        [0, 0, 0],
        [0, 1, 2],
        [[0]] * 3,
        [0.2, 0.7, 0.0],
        [[0, 1, 0], [0, 0, 0]],
        [1.0],
        [0.4, 0.4, 0.2],
    )
    limits = np.array([0.4, 1.0, 1.0])
    ref = lp.solve_exact(m, limits[:2])
    eq = equilibrium(m, limits, ref, 0.0)
    np.testing.assert_allclose(eq.boundary_advantages, [-0.2])
    assert spectrum(eq, Setting("lp"), 0.0)["spectral_radius"] == pytest.approx(1.0)
    # Perturb onto the excluded action from its feasible side.
    p = ref.last_solution.policy * (1 - 1e-7)
    p[2] = 1e-7
    q = m.reward - eq.prices @ m.costs
    new = p * np.exp(0.5 * q)
    assert (new / new.sum())[2] / 1e-7 == pytest.approx(np.exp(-0.1))
    eq.slack[1] = 0.0
    row = spectrum(eq, Setting("lp"), 0.0)
    assert row["projection"] == "directional" and np.isnan(row["spectral_radius"])


def test_exact_inner_uses_preupdate_prices(sequential_model):
    from experiments.stability import run_case

    m = sequential_model
    limits = np.array([0.85, 0.95, 0.1])
    ref = lp.solve_exact(m, limits[:2])
    _, gaps, summary = run_case(
        m,
        limits,
        ref.diagnostics["primal_objective"],
        Setting("exact_kl", tau=0.15),
        6,
        1,
    )
    assert max(abs(r["inner_gap"]) for r in gaps[1:]) < 1e-10
    assert summary["checkpoints"] == 1
    assert len({c.method for c in settings(0.017)}) == len(settings(0.017))


def test_learned_price_and_fixed_price_share_the_same_mirror_update(sequential_model):
    from icu_sepsis_cmdp.solvers import exp

    m = sequential_model
    eta = 0.8
    limits = np.array([0.8, 0.9, 1e-5])
    result = exp.solve_npg_pd(
        m,
        limits[:2],
        kl_budget=limits[2],
        eta=eta,
        kl_step=0.4,
        max_iter=2,
        checkpoints=[1],
    )
    first = result.trace[1]
    p = first.solutions["last"].policy
    assert first.prices[2] > 0
    ev = evaluate(m, p, with_kl=True)
    # Closed form at these fixed prices, using the normalized log policy.
    tau = first.prices[2]
    q = (
        ev.reward_q
        - first.prices[:2] @ ev.cost_q
        - tau * (m.edge_transition @ ev.kl_value)
    )
    expected = state_softmax(
        m, (np.log(p) + eta * (q + tau * np.log(m.reference_policy))) / (1 + eta * tau)
    )
    np.testing.assert_allclose(
        result.last_solution.policy, expected, rtol=0, atol=1e-14
    )
    np.testing.assert_array_equal(result.trace[-1].input_prices, first.prices)
