"""Analytic, edge-case, and property-based tests for exact KL feasible & saturation radii."""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from numpy.testing import assert_allclose

from icu_sepsis_cmdp.analysis import (
    check_kl_frontier,
    solve_kl_frontier_point,
    solve_kl_radii,
)
from icu_sepsis_cmdp.core import evaluate, trajectory_kl
from icu_sepsis_cmdp.solvers import exp as exp_solvers
from icu_sepsis_cmdp.solvers import lp as lp_solvers
from icu_sepsis_cmdp.solvers.exp import (
    REFERENCE_TOL,
    solve_min_kl,
    solve_saturation_kl,
)
from tests.strategies import (
    feasible_exp_instances,
    feasible_lp_instances,
    make_model,
)


def _assert_certified_radius(result) -> None:
    assert result.status == "optimal", result.diagnostics
    assert "last" in result.solutions
    assert abs(result.diagnostics["duality_gap"]) <= REFERENCE_TOL
    assert result.diagnostics["budget_violation"] <= REFERENCE_TOL
    kkt = result.diagnostics["kkt"]
    bellman = result.diagnostics["bellman"]
    for field in (
        "flow_residual",
        "marginal_residual",
        "cone_budget_violation",
        "primal_cone_violation",
        "price_violation",
        "dual_cone_violation",
        "stationarity_residual",
        "max_edge_complementarity",
        "duality_gap",
    ):
        assert abs(kkt[field]) <= REFERENCE_TOL, (field, kkt[field])
    assert abs(bellman["duality_gap"]) <= REFERENCE_TOL
    assert bellman["residual"] <= REFERENCE_TOL
    assert "bellman_policy" in result.certificate_arrays


def test_min_kl_analytic_binary_zero_and_infeasible():
    model = make_model(
        [0, 0],
        [0, 1],
        [[0.0], [0.0]],
        [0.0, 1.0],
        [[1.0, 0.0], [0.0, 0.0]],
        [1.0],
        [0.5, 0.5],
    )
    expected_kl = 0.25 * np.log(0.5) + 0.75 * np.log(1.5)
    res = solve_min_kl(model, [0.25, 1.0])
    _assert_certified_radius(res)
    assert_allclose(res.solutions["last"].policy, [0.25, 0.75], atol=1e-8)
    assert_allclose(res.diagnostics["min_kl"], expected_kl, atol=1e-8)
    assert_allclose(res.diagnostics["bellman"]["lower_bound"], expected_kl, atol=1e-8)
    assert_allclose(res.budget_multipliers, [np.log(3.0), 0.0], atol=1e-5)

    # Safe clinician already satisfies budgets -> exact analytic zero-KL certificate.
    zero_res = solve_min_kl(model, [0.6, 1.0])
    _assert_certified_radius(zero_res)
    assert zero_res.diagnostics["method"] == "zero_kl_feasible"
    assert_allclose(zero_res.diagnostics["min_kl"], 0.0, atol=1e-12)
    assert_allclose(zero_res.budget_multipliers, [0.0, 0.0], atol=1e-12)
    assert_allclose(zero_res.solutions["last"].policy, model.expert, atol=1e-12)

    # Clinically infeasible budgets -> infinite minimum KL radius.
    infeasible = solve_min_kl(model, [-0.1, 1.0])
    assert infeasible.status == "infeasible"
    assert not infeasible.solutions
    assert np.isposinf(infeasible.diagnostics["min_kl"])
    sat = solve_saturation_kl(model, [-0.1, 1.0])
    assert sat.status == "infeasible"
    assert np.isposinf(sat.diagnostics["saturation_kl"])


def test_saturation_keeps_signed_face_prices_in_original_units(binary_model):
    # The LP maximizes p under 4p <= 3. On the optimal face, 4p = 3
    # fixes p above the prior, so minimizing KL gives a negative multiplier.
    binary_model.C[1, 1] = 4
    result = solve_saturation_kl(binary_model, [1, 3])
    _assert_certified_radius(result)
    assert_allclose(result.solutions["last"].policy, [0.25, 0.75], atol=1e-8)
    assert_allclose(result.certificate_arrays["lp_budget_prices"], [0, 0.25])
    assert_allclose(result.certificate_arrays["lp_reduced_costs"], [0, 0])
    assert_allclose(result.budget_multipliers, [0, -np.log(3) / 4], atol=1e-5)
    assert result.diagnostics["face_certificate"]["tight_budgets"] == [False, True]


def test_saturation_kl_multidimensional_lp_optimal_face():
    # Actions 1 and 2 tie at reward=1; KL-minimal optimal-face policy is [0, 3/8, 5/8].
    model = make_model(
        [0, 0, 0],
        [0, 1, 2],
        np.zeros((3, 1)),
        [0.0, 1.0, 1.0],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [1.0],
        [0.2, 0.3, 0.5],
    )
    sat = solve_saturation_kl(model, [1.0, 1.0])
    _assert_certified_radius(sat)
    expected_kl = float(np.log(1.0 / 0.8))
    assert_allclose(sat.solutions["last"].policy, [0.0, 0.375, 0.625], atol=1e-5)
    assert_allclose(sat.diagnostics["saturation_kl"], expected_kl, atol=1e-8)
    assert_allclose(sat.diagnostics["bellman"]["lower_bound"], expected_kl, atol=1e-8)
    assert sat.diagnostics["face_certificate"]["face_edges"] == 2
    assert sat.diagnostics["face_certificate"]["tight_budgets"] == [False, False]
    # Strictly below every LP vertex KL (log 2 and log(10/3)).
    assert sat.diagnostics["saturation_kl"] < np.log(2.0) - 0.4


def test_saturation_kl_dual_degenerate_lp():
    # Actions 1 and 2 tie at reward=1, but c1=[0,0,1] and d1=0 forces mu2=0 on the face.
    model = make_model(
        [0, 0, 0],
        [0, 1, 2],
        np.zeros((3, 1)),
        [0.0, 1.0, 1.0],
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        [1.0],
        [0.2, 0.3, 0.5],
    )
    sat = solve_saturation_kl(model, [0.0, 1.0])
    _assert_certified_radius(sat)
    expected_kl = float(-np.log(0.3))
    assert_allclose(sat.solutions["last"].policy, [0.0, 1.0, 0.0], atol=1e-8)
    assert_allclose(sat.diagnostics["saturation_kl"], expected_kl, atol=1e-8)
    assert sat.diagnostics["face_certificate"]["face_edges"] == 1
    assert sat.diagnostics["face_certificate"]["tight_budgets"] == [True, False]


def test_saturation_kl_zero_prior_regimes():
    # Zero-prior action strictly improves LP reward -> no finite saturation radius.
    no_sat_model = make_model(
        [0, 0],
        [0, 1],
        np.zeros((2, 1)),
        [0.2, 0.9],
        [[0.0, 0.0], [0.0, 0.0]],
        [1.0],
        [1.0, 0.0],
    )
    _, sat_summary, _, no_sat = solve_kl_radii(
        no_sat_model, [1.0, 1.0], doctor_reward=0.2, lp_reward=0.9, lp_kl=np.inf
    )
    assert sat_summary["trajectory_kl"] == "Infinity"
    assert no_sat.status == "no_finite_saturation"
    assert no_sat.diagnostics["reason"] == "support_cannot_attain_lp_optimum"
    assert np.isposinf(no_sat.diagnostics["saturation_kl"])
    assert no_sat.diagnostics["support_lp_dual_objective"] < 0.9 - 0.5
    assert not no_sat.solutions

    # Zero-prior action ties with positive-prior optimal action -> finite saturation radius exists.
    tied_model = make_model(
        [0, 0, 0],
        [0, 1, 2],
        np.zeros((3, 1)),
        [0.1, 1.0, 1.0],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [1.0],
        [0.4, 0.6, 0.0],
    )
    sat = solve_saturation_kl(tied_model, [1.0, 1.0])
    _assert_certified_radius(sat)
    assert_allclose(sat.diagnostics["saturation_kl"], -np.log(0.6), atol=1e-8)
    assert_allclose(sat.solutions["last"].policy, [0.0, 1.0, 0.0], atol=1e-8)

    # Full LP feasible only via zero-prior edge -> support clinically infeasible.
    support_infeas_model = make_model(
        [0, 0],
        [0, 1],
        np.zeros((2, 1)),
        [0.5, 0.5],
        [[1.0, 0.0], [0.0, 0.0]],
        [1.0],
        [1.0, 0.0],
    )
    assert solve_min_kl(support_infeas_model, [0.5, 1.0]).status == "infeasible"
    sat_infeas = solve_saturation_kl(support_infeas_model, [0.5, 1.0])
    assert sat_infeas.status == "no_finite_saturation"
    assert sat_infeas.diagnostics["reason"] == "support_clinically_infeasible"
    assert np.isposinf(sat_infeas.diagnostics["saturation_kl"])


def test_radii_unreachable_states_and_guards(one_step_model):
    doctor = evaluate(one_step_model, one_step_model.expert)
    budgets = np.array([0.2, 0.3])
    lp = lp_solvers.solve_exact(one_step_model, budgets)
    assert lp.status == "optimal"
    lp_eval = evaluate(one_step_model, lp.solutions["last"].policy)
    lp_kl = trajectory_kl(one_step_model, lp_eval.edge_occupancy)

    min_sum, sat_sum, min_res, sat_res = solve_kl_radii(
        one_step_model,
        budgets,
        doctor_reward=doctor.reward_return,
        lp_reward=lp_eval.reward_return,
        lp_kl=lp_kl,
    )
    _assert_certified_radius(min_res)
    _assert_certified_radius(sat_res)
    assert 0.0 <= min_sum["trajectory_kl"] <= sat_sum["trajectory_kl"] + REFERENCE_TOL
    assert sat_sum["trajectory_kl"] <= lp_kl + REFERENCE_TOL
    # Unreachable state 1 stays at fallback expert policy.
    assert_allclose(sat_res.solutions["last"].policy[3:], one_step_model.expert[3:])

    # Input validation guards.
    discounted = replace(one_step_model, gamma=0.95)
    for fn in (solve_min_kl, solve_saturation_kl):
        with pytest.raises(ValueError, match="gamma=1"):
            fn(discounted, budgets)
        with pytest.raises(ValueError, match="finite"):
            fn(one_step_model, [np.nan, 0.3])


@settings(max_examples=20)
@given(feasible_lp_instances(max_states=3))
def test_kl_radii_ordering_and_phase_transitions(instance):
    model, budgets, _ = instance
    lp = lp_solvers.solve_exact(model, budgets)
    assert lp.status == "optimal"
    lp_eval = evaluate(model, lp.solutions["last"].policy)
    lp_reward = lp_eval.reward_return
    lp_kl = trajectory_kl(model, lp_eval.edge_occupancy)

    min_res = solve_min_kl(model, budgets)
    sat_res = solve_saturation_kl(model, budgets)
    _assert_certified_radius(min_res)
    _assert_certified_radius(sat_res)

    min_kl = float(min_res.diagnostics["min_kl"])
    sat_kl = float(sat_res.diagnostics["saturation_kl"])
    assert 0.0 <= min_kl <= sat_kl + REFERENCE_TOL
    assert sat_kl <= lp_kl + REFERENCE_TOL
    assert abs(sat_res.diagnostics["reward"] - lp_reward) <= REFERENCE_TOL

    def frontier_point(radius):
        row, _, _ = solve_kl_frontier_point(
            model,
            budgets,
            radius,
            lp_policy=lp.solutions["last"].policy,
            lp_eval=lp_eval,
            lp_kl=lp_kl,
            doctor_reward=evaluate(model, model.expert).reward_return,
        )
        assert row["status"] == "optimal", row
        return row

    # Phase transition across min_kl.
    if min_kl > 1e-3:
        below = exp_solvers.solve_exact(
            model, budgets, kl_budget=max(0.0, min_kl - 5e-4)
        )
        assert below.status == "infeasible", below.diagnostics
    frontier_point(min_kl + 1e-2)

    # Phase transition across sat_kl.
    at_sat = frontier_point(sat_kl + 1e-5)
    assert abs(at_sat["reward"] - lp_reward) <= REFERENCE_TOL

    if sat_kl - min_kl > 5e-3:
        mid_kl = 0.5 * (min_kl + sat_kl)
        mid = frontier_point(mid_kl)
        assert mid["reward"] < lp_reward


@settings(max_examples=20)
@given(
    feasible_exp_instances(max_states=3, allow_zero_prior=True, allow_unreachable=True)
)
def test_kl_radii_zero_prior_and_unreachable_properties(instance):
    model, budgets, kl_budget, _ = instance
    min_res = solve_min_kl(model, budgets)
    _assert_certified_radius(min_res)
    assert float(min_res.diagnostics["min_kl"]) <= kl_budget + REFERENCE_TOL

    sat_res = solve_saturation_kl(model, budgets)
    assert sat_res.status in ("optimal", "no_finite_saturation"), sat_res.diagnostics
    if sat_res.status == "optimal":
        _assert_certified_radius(sat_res)
        assert (
            float(min_res.diagnostics["min_kl"])
            <= float(sat_res.diagnostics["saturation_kl"]) + REFERENCE_TOL
        )
    else:
        assert np.isposinf(sat_res.diagnostics["saturation_kl"])
        assert (
            sat_res.diagnostics["support_lp_dual_objective"]
            < sat_res.diagnostics["lp_reward"] - REFERENCE_TOL
        )


@pytest.mark.parametrize("scale", [1.0, 0.001])
def test_saturation_redundant_budget_is_unit_invariant(scale):
    model = make_model(
        [0, 0],
        [0, 1],
        [[0], [0]],
        [0.6, 0.6],
        [[0, scale], [0, 0]],
        [1],
        [0.99, 0.01],
    )
    res = solve_saturation_kl(model, [scale, 1])
    _assert_certified_radius(res)
    assert_allclose(res.diagnostics["saturation_kl"], 0, atol=REFERENCE_TOL)
    assert res.diagnostics["face_certificate"]["tight_budgets"] == [False, False]


@pytest.mark.parametrize("prior", [[0.99, 0.01], [1, 0]])
def test_saturation_near_tie_requires_exact_optimal_action(prior):
    model = make_model(
        [0, 0],
        [0, 1],
        [[0], [0]],
        [0.6, 0.600000005],
        np.zeros((2, 2)),
        [1],
        prior,
    )
    res = solve_saturation_kl(model, [1, 1])
    if prior[1] == 0:
        assert res.status == "no_finite_saturation"
        assert np.isposinf(res.diagnostics["saturation_kl"])
    else:
        _assert_certified_radius(res)
        assert_allclose(
            res.diagnostics["saturation_kl"], -np.log(prior[1]), atol=REFERENCE_TOL
        )


def test_min_kl_budget_forces_zero_mass():
    model = make_model(
        [0, 0],
        [0, 1],
        [[0], [0]],
        [0, 1],
        [[1, 0], [0, 0]],
        [1],
        [0.5, 0.5],
    )
    res = solve_min_kl(model, [0, 1])
    _assert_certified_radius(res)
    assert_allclose(res.solutions["last"].policy, [0, 1])
    assert_allclose(res.diagnostics["min_kl"], np.log(2), atol=REFERENCE_TOL)


def test_saturation_duplicate_budget_rows_preserve_face_dimension():
    model = make_model(
        [0, 0, 0],
        [0, 1, 2],
        [[0], [0], [0]],
        [0, 1, 1],
        [[0, 1, 1], [0, 1, 1]],
        [1],
        [0.5, 0.25, 0.25],
    )
    res = solve_saturation_kl(model, [0.5, 0.5])
    _assert_certified_radius(res)
    face = res.diagnostics["face_certificate"]
    assert face["tight_budgets"] == [True, True]
    assert face["constraint_rank"] == 2
    assert face["constraint_excess_dof"] == 1


@pytest.mark.parametrize("status", ["infeasible_inaccurate", "infeasible"])
def test_unverified_support_infeasibility_preserves_uncertainty(
    binary_model, monkeypatch, status
):
    # The full LP witness already uses only positive-prior actions.
    from icu_sepsis_cmdp.solvers.exp import radii

    monkeypatch.setattr(
        radii,
        "_solve_support_lp",
        lambda *args: radii._SupportLpResult(raw_status=status),
    )
    res = solve_saturation_kl(binary_model, [1, 1])
    assert res.status == "inaccurate"
    assert "saturation_kl" not in res.diagnostics


@pytest.mark.parametrize("scale", [1e-6, 1e3])
def test_binding_budget_units_preserve_both_radii(binary_model, scale):
    # At p <= 1/4 both minimizing KL and maximizing reward select the boundary.
    binary_model.C[0, 1] = scale
    for solve in (solve_min_kl, solve_saturation_kl):
        result = solve(binary_model, [scale / 4, 1])
        _assert_certified_radius(result)
        assert_allclose(result.solutions["last"].policy, [0.75, 0.25], atol=1e-8)
        assert_allclose(result.budget_multipliers[0] * scale, np.log(3), atol=2e-5)


def test_forced_zero_removes_downstream_state_and_preserves_prior_mass():
    # The budget forbids the only action that reaches state 1.
    model = make_model(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [[0, 1], [0, 0], [0, 0], [0, 0]],
        [0, 1, 0, 1],
        [[1, 0, 0, 0], [0, 0, 0, 0]],
        [1, 0],
        [0.7, 0.3, 0.2, 0.8],
    )
    for solve in (solve_min_kl, solve_saturation_kl):
        result = solve(model, [0, 1])
        _assert_certified_radius(result)
        arrays = result.certificate_arrays
        assert_allclose(arrays["support_edges"], [1])
        assert_allclose(arrays["face_witness"][:4], [0, 1, 0, 0])
        assert_allclose(arrays["bellman_policy"], [0, 1, 0.2, 0.8])
        assert_allclose(result.diagnostics["trajectory_kl"], -np.log(0.3), atol=1e-8)


def test_unverified_face_stops_frontier(binary_model, monkeypatch):
    from icu_sepsis_cmdp.solvers.exp import radii

    monkeypatch.setattr(radii, "_feasible_face", lambda *args: "inaccurate")
    with pytest.raises(RuntimeError, match="Unverified saturation KL"):
        solve_kl_radii(
            binary_model, [1, 1], doctor_reward=0.5, lp_reward=1, lp_kl=np.log(2)
        )


def test_frontier_rejects_decreasing_reward_and_infeasible_relaxation():
    first = dict(status="optimal", kl_budget=0.5, trajectory_kl=0.5, reward=0.8)
    second = dict(status="optimal", kl_budget=1, trajectory_kl=1, reward=0.7)
    with pytest.raises(ValueError, match="decreased"):
        check_kl_frontier([first, second], 0.1, 2, 0.9)
    with pytest.raises(ValueError, match="infeasibility"):
        check_kl_frontier([first, dict(status="infeasible", kl_budget=1)], 0.1, 2, 0.9)
