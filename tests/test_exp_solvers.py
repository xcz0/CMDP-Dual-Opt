"""Property-based and analytic tests for trajectory-KL exponential-cone solvers."""

from dataclasses import replace

from hypothesis import given, settings, strategies as st
import numpy as np
from numpy.testing import assert_allclose
import pytest

from icu_sepsis_cmdp.core import evaluate, finite_kl_support, trajectory_kl
from icu_sepsis_cmdp.solvers.exp import (
    REFERENCE_TOL,
    admm as admm_exp,
    certificates,
    cone_exact as exp_cone_solver,
    npg_pd as npg_pd_exp,
    refine_prices,
    slater_witness,
)
from icu_sepsis_cmdp.solvers.lp import admm as admm_lp, exact as lp_exact, npg_pd
from tests.strategies import (
    absorbing_models,
    feasible_exp_instances,
    feasible_lp_instances,
    make_model,
)


def test_exp_solver_analytic_binary_boundary(binary_model):
    # Reward equals p_1. Choose radius whose upper feasible endpoint is p_1 = 0.75.
    radius = 0.75 * np.log(1.5) + 0.25 * np.log(0.5)
    result = exp_cone_solver.solve(binary_model, [1, 1], kl_budget=radius)
    assert result.status == "optimal", result.diagnostics
    assert_allclose(result.policy, [0.25, 0.75], atol=1e-8)
    assert_allclose(result.diagnostics["reward"], 0.75, atol=1e-8)
    assert_allclose(result.diagnostics["trajectory_kl"], radius, atol=1e-8)
    assert_allclose(result.budget_multipliers, [0, 0, 1 / np.log(3)], atol=1e-4)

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


def test_exp_solver_reports_failed_cone_certificate(binary_model, monkeypatch):
    violation = 2 * REFERENCE_TOL
    monkeypatch.setattr(certificates, "exp_violation", lambda x, y, z: violation)
    result = exp_cone_solver.solve(binary_model, [1, 1], kl_budget=0.1)

    assert result.status == "inaccurate"
    assert result.policy is None
    assert result.certificate_arrays == {}
    assert result.diagnostics["solver_status"] == "Solved"
    assert result.diagnostics["kkt"]["primal_cone_violation"] == violation
    assert abs(result.diagnostics["bellman"]["duality_gap"]) <= REFERENCE_TOL


@settings(max_examples=20)
@given(feasible_exp_instances(allow_zero_prior=False, allow_unreachable=False))
def test_exp_solver_strong_duality_monotonicity_and_lp_limit(instance):
    model, budgets, kl_budget, witness = instance
    exp = exp_cone_solver.solve(model, budgets, kl_budget=kl_budget)
    lp = lp_exact.solve(model, budgets)
    assert exp.status == "optimal", exp.diagnostics
    assert lp.status == "optimal", lp.diagnostics
    assert exp.policy is not None
    assert exp.edge_occupancy is not None
    assert exp.budget_multipliers is not None

    assert abs(exp.diagnostics["duality_gap"]) <= 1e-8
    assert abs(exp.diagnostics["kkt"]["duality_gap"]) <= 1e-8
    assert abs(exp.diagnostics["bellman"]["duality_gap"]) <= 1e-8
    assert exp.diagnostics["budget_violation"] <= 1e-8

    exp_reward = exp.diagnostics["reward"]
    lp_reward = float(model.r @ lp.edge_occupancy)
    witness_reward = evaluate(model, witness).reward_return
    assert exp_reward >= witness_reward - 1e-7
    assert exp_reward <= lp_reward + 1e-7

    relaxed = exp_cone_solver.solve(model, budgets, kl_budget=kl_budget + 0.5)
    assert relaxed.status == "optimal", relaxed.diagnostics
    assert relaxed.diagnostics["reward"] >= exp_reward - 1e-7

    lp_kl = trajectory_kl(model, lp.edge_occupancy)
    unconstrained_kl = exp_cone_solver.solve(model, budgets, kl_budget=lp_kl + 1.0)
    assert unconstrained_kl.status == "optimal", unconstrained_kl.diagnostics
    assert_allclose(unconstrained_kl.diagnostics["reward"], lp_reward, atol=1e-6)
    assert unconstrained_kl.budget_multipliers[2] < 1e-6


@settings(max_examples=20)
@given(feasible_exp_instances(allow_zero_prior=True, allow_unreachable=True))
def test_exp_solver_preserves_zero_prior_and_unreachable_states(instance):
    model, budgets, kl_budget, _ = instance
    exp = exp_cone_solver.solve(model, budgets, kl_budget=kl_budget)
    assert exp.status == "optimal", exp.diagnostics
    assert exp.policy is not None
    assert exp.edge_occupancy is not None

    reachable, edges = finite_kl_support(model)
    zero_prior = model.expert == 0
    assert_allclose(exp.edge_occupancy[zero_prior], 0.0, atol=1e-12)
    assert_allclose(exp.policy[reachable[model.states] & zero_prior], 0.0, atol=1e-12)
    assert_allclose(exp.policy[~edges], model.expert[~edges], atol=1e-12)
    assert_allclose(exp.edge_occupancy[~reachable[model.states]], 0.0, atol=1e-12)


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


def test_refine_prices_analytic(binary_model):
    radius = 0.75 * np.log(1.5) + 0.25 * np.log(0.5)
    result = refine_prices(
        binary_model, [1, 1], kl_budget=radius, initial_prices=[0, 0, 0.8]
    )
    assert result.status == "optimal", result.diagnostics
    assert_allclose(result.policy, [0.25, 0.75], atol=1e-8)
    assert abs(result.diagnostics["duality_gap"]) <= 1e-8


@settings(max_examples=12)
@given(st.data())
def test_refine_prices_recovers_active_kl_solution(data):
    # Construct a model where LP optimum differs from expert so KL is strictly active.
    n = data.draw(st.integers(2, 3))
    k = data.draw(st.integers(2, 3))
    states = np.repeat(np.arange(n), k)
    actions = np.tile(np.arange(k), n)
    m = len(states)

    transitions = np.zeros((m, n))
    for e in range(m):
        w = np.array(
            [
                data.draw(
                    st.floats(
                        0.0,
                        1.0,
                        allow_nan=False,
                        allow_infinity=False,
                        allow_subnormal=False,
                    )
                )
                for _ in range(n)
            ]
        )
        total = w.sum() + 0.5
        row = w / total
        if row.sum() > 0.85:
            row *= 0.85 / row.sum()
        transitions[e] = row

    d0_w = np.array(
        [
            data.draw(
                st.floats(
                    0.2,
                    1.0,
                    allow_nan=False,
                    allow_infinity=False,
                    allow_subnormal=False,
                )
            )
            for _ in range(n)
        ]
    )
    d0 = d0_w / d0_w.sum()
    # Keep expert away from deterministic action 0 while reward strongly favors action 0.
    expert = np.tile(np.r_[0.15, np.full(k - 1, 0.85 / (k - 1))], n)
    rewards = np.tile(np.r_[1.0, np.zeros(k - 1)], n)
    costs = np.zeros((2, m))
    model = make_model(states, actions, transitions, rewards, costs, d0, expert)

    budgets = np.array([1.0, 1.0])
    lp = lp_exact.solve(model, budgets)
    lp_kl = trajectory_kl(model, lp.edge_occupancy)
    kl_budget = 0.5 * lp_kl

    ref = exp_cone_solver.solve(model, budgets, kl_budget=kl_budget)
    assert ref.status == "optimal"
    assert ref.budget_multipliers is not None
    assert ref.budget_multipliers[2] > 1e-3

    refined = refine_prices(
        model,
        budgets,
        kl_budget=kl_budget,
        initial_prices=np.maximum(ref.budget_multipliers, 0.0) * 1.15,
    )
    assert refined.status == "optimal", refined.diagnostics
    assert abs(refined.diagnostics["duality_gap"]) <= 1e-8
    assert refined.diagnostics["budget_violation"] <= 1e-8
    assert_allclose(refined.diagnostics["reward"], ref.diagnostics["reward"], atol=1e-7)
    assert_allclose(refined.policy, ref.policy, atol=1e-4)


def test_exp_zero_radius_infeasible_and_invalid_inputs(one_step_model):
    safe = exp_cone_solver.solve(one_step_model, [0.3, 0.3], kl_budget=0)
    assert safe.status == "optimal"
    assert_allclose(safe.policy, one_step_model.expert)
    assert safe.budget_multipliers is None
    assert safe.diagnostics["kkt"] is None and safe.diagnostics["bellman"] is None
    assert not safe.certificate_arrays

    for radius in (0.0, 0.01):
        infeasible = exp_cone_solver.solve(one_step_model, [0.1, 0.1], kl_budget=radius)
        assert infeasible.status == "infeasible", infeasible.diagnostics
        assert infeasible.policy is None and infeasible.edge_occupancy is None

    for bad_radius in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="kl_budget"):
            exp_cone_solver.solve(one_step_model, [1, 1], kl_budget=bad_radius)

    with pytest.raises(ValueError, match="gamma=1"):
        exp_cone_solver.solve(replace(one_step_model, gamma=0.9), [1, 1], kl_budget=1)


@settings(max_examples=20)
@given(feasible_lp_instances(max_states=3))
def test_npg_pd_exp_zero_price_matches_lp_npg(instance):
    model, budgets, _ = instance
    options = dict(max_iter=5, log_every=1, checkpoints=range(6))
    lp = npg_pd.solve(model, budgets, **options)
    exp = npg_pd_exp.solve(model, budgets, kl_budget=1e4, **options)

    for k, row in enumerate(exp.trace):
        assert row["tau"] == 0.0
        for variant in ("last", "avg", "tail"):
            assert_allclose(
                exp.checkpoints[k][variant], lp.checkpoints[k][variant], atol=1e-13
            )
            mu = evaluate(model, exp.checkpoints[k][variant]).edge_occupancy
            prefix = "" if variant == "last" else variant + "_"
            assert_allclose(
                row[prefix + "trajectory_kl"], trajectory_kl(model, mu), atol=1e-13
            )


@given(st.data())
def test_npg_pd_exp_future_kl_mirror_update(data):
    model = data.draw(absorbing_models(max_states=3, allow_zero_prior=False, gamma=1.0))
    eta = data.draw(
        st.floats(
            0.2, 1.5, allow_nan=False, allow_infinity=False, allow_subnormal=False
        )
    )
    kl_step = data.draw(
        st.floats(
            0.5, 3.0, allow_nan=False, allow_infinity=False, allow_subnormal=False
        )
    )

    result = npg_pd_exp.solve(
        model,
        [10.0, 10.0],
        kl_budget=1e-6,
        max_iter=2,
        log_every=1,
        checkpoints=[1],
        eta=eta,
        kl_step=kl_step,
    )
    policy_1 = result.checkpoints[1]["last"]
    tau_1 = result.trace[1]["tau"]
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
    assert_allclose(result.policy, expected, atol=1e-12)


@given(st.data())
def test_admm_exp_affine_projection_matches_dense(data):
    model = data.draw(
        absorbing_models(
            max_states=4, allow_zero_prior=True, allow_unreachable=True, gamma=1.0
        )
    )
    limits = np.array(
        [
            data.draw(
                st.floats(
                    0.1,
                    3.0,
                    allow_nan=False,
                    allow_infinity=False,
                    allow_subnormal=False,
                )
            )
            for _ in range(3)
        ]
    )
    reachable, edges = finite_kl_support(model)
    projection = admm_exp._AffineProjection(model, limits, reachable, edges)

    n_r = int(reachable.sum())
    m_r = int(edges.sum())
    r_states = (np.cumsum(reachable) - 1)[model.states[edges]]
    r_prior = model.expert[edges]

    # Build dense A on the reduced finite-KL support with interleaved (-t, mu, z) and slacks.
    dense_a = np.zeros((n_r + m_r + 3, 3 * m_r + 3))
    dense_a[:n_r, 1 : 3 * m_r : 3] = model.B[reachable][:, edges].toarray()
    same_state = r_states[:, None] == r_states[None, :]
    dense_a[n_r : n_r + m_r, 1 : 3 * m_r : 3] = -r_prior[:, None] * same_state
    dense_a[n_r : n_r + m_r, 2 : 3 * m_r : 3] = np.eye(m_r)
    dense_a[-3:-1, 1 : 3 * m_r : 3] = model.C[:, edges]
    dense_a[-1, 0 : 3 * m_r : 3] = -1.0
    dense_a[-3:, -3:] = np.eye(3)
    dense_b = np.r_[model.d0[reachable], np.zeros(m_r), limits]

    w = np.array(
        [
            data.draw(
                st.floats(
                    -10.0,
                    10.0,
                    allow_nan=False,
                    allow_infinity=False,
                    allow_subnormal=False,
                )
            )
            for _ in range(3 * m_r + 3)
        ]
    )
    y = np.linalg.solve(dense_a @ dense_a.T, dense_a @ w - dense_b)
    triples, slack, prices = projection.project(w[:-3].reshape(-1, 3), w[-3:])
    assert_allclose(np.r_[triples.ravel(), slack], w - dense_a.T @ y, atol=1e-11)
    assert_allclose(prices, np.r_[y[:n_r], y[-3:]], atol=1e-11)


@pytest.mark.parametrize(
    ("solver", "options"), [(admm_lp, {}), (admm_exp, {"kl_budget": 0.75})]
)
def test_admm_checkpoints_evaluate_the_recovered_policy(
    one_step_model, solver, options
):
    run = solver.solve(one_step_model, [0.2, 0.3], max_iter=7, log_every=3, **options)
    assert run.status == "iteration_limit"
    assert [row["iteration"] for row in run.trace] == [1, 3, 6, 7]
    assert [row["evaluations"] for row in run.trace] == [1, 2, 3, 4]
    last = run.trace[-1]
    ev = evaluate(one_step_model, run.policy)
    assert_allclose([last["reward"], last["cost1"], last["cost2"]], ev.returns)
    assert_allclose(run.edge_occupancy, ev.edge_occupancy)
    if solver is admm_exp:
        kl = trajectory_kl(one_step_model, ev.edge_occupancy)
        assert last["trajectory_kl"] == pytest.approx(kl)
        assert last["violation_kl"] == pytest.approx(kl - options["kl_budget"])
    else:
        assert "trajectory_kl" not in last


@pytest.mark.parametrize("solver", [npg_pd_exp, admm_exp])
def test_exp_iterative_solvers_active_kl_boundary(binary_model, solver):
    radius = 0.75 * np.log(1.5) + 0.25 * np.log(0.5)
    ref = exp_cone_solver.solve(binary_model, [1, 1], kl_budget=radius)
    assert ref.status == "optimal"

    options = dict(kl_step=0.2) if solver is npg_pd_exp else dict(tol=1e-11)
    run = solver.solve(
        binary_model, [1, 1], kl_budget=radius, max_iter=1500, log_every=100, **options
    )
    assert_allclose(run.policy, ref.policy, atol=1e-7)
    assert_allclose(run.budget_multipliers, [0, 0, 1 / np.log(3)], atol=1e-7)
    assert_allclose(binary_model.B @ run.edge_occupancy, binary_model.d0, atol=1e-10)
    assert_allclose(trajectory_kl(binary_model, run.edge_occupancy), radius, atol=1e-8)


@pytest.mark.parametrize("solver", [npg_pd_exp, admm_exp])
def test_exp_iterative_solvers_restricted_support_and_guards(one_step_model, solver):
    model = replace(one_step_model, expert=np.array([0.6, 0.4, 0.0, 0.25, 0.75]))
    run = solver.solve(model, [1, 1], kl_budget=2, max_iter=500)
    assert_allclose(run.policy, [0, 1, 0, 0.25, 0.75], atol=1e-7)
    assert run.policy[2] == 0.0
    assert_allclose(run.edge_occupancy[3:], 0.0)

    for budgets, status in (([1, 1], "optimal"), ([0, 0], "infeasible")):
        result = solver.solve(model, budgets, kl_budget=0)
        assert result.status == status
        assert result.budget_multipliers is None

    with pytest.raises(ValueError, match="gamma=1"):
        solver.solve(replace(model, gamma=0.9), [1, 1], kl_budget=1)
    with pytest.raises(ValueError, match="kl_budget"):
        solver.solve(model, [1, 1], kl_budget=-1)
