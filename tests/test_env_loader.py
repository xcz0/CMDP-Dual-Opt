"""Tests for ICU-Sepsis table loading, safe-edge filtering, and dose encoding."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

from icu_sepsis_cmdp.core import action_levels, evaluate, trajectory_kl
from icu_sepsis_cmdp.data import build_model, load_model, load_tables
from icu_sepsis_cmdp.solvers import exp as exp_solvers
from icu_sepsis_cmdp.solvers import lp as lp_solvers


@given(st.integers(0, 24))
def test_action_levels_bijection(action):
    iv, vp = action_levels(action)
    assert 0 <= iv < 5
    assert 0 <= vp < 5
    assert 5 * iv + vp == action

    vec_iv, vec_vp = action_levels(np.array([action, 24 - action]))
    assert_allclose(vec_iv, [iv, (24 - action) // 5])
    assert_allclose(vec_vp, [vp, (24 - action) % 5])


def test_loader_masks_forbidden_actions_and_decodes_doses(make_loader_dir):
    root, tx = make_loader_dir()
    loaded = load_model(root, with_audit=True)
    model = loaded.model
    assert_allclose(model.edge_states, [0, 0, 1])
    assert_allclose(model.edge_actions, [3, 15, 15])
    assert_allclose(model.reference_policy, [0.4, 0.6, 1.0])
    assert_allclose(model.costs, [[1, 1, 0], [1, 0.5, 0.5]])
    assert_allclose(model.reward, [1, 1, 1])
    assert loaded.raw_metrics is not None
    assert loaded.raw_metrics[0] == pytest.approx(0.6 * 0.5 + 0.4 * 0.015)

    # A safe self-loop without an exit invalidates the undiscounted model.
    tx[0, 3, [0, 3]] = [1.0, 0.0]
    np.savetxt(root / "transitionFunction.csv", tx.reshape(-1, 5), delimiter=",")
    tables = load_tables(root)
    build_model(tables, tau_hard=0.25)  # Excludes the self-loop.
    with pytest.raises(ValueError, match="nonabsorbing"):
        build_model(tables, tau_hard=0.01)
    assert load_model(root, gamma=0.9).model.discount_factor == 0.9


def test_safe_model_build_skips_a_singular_raw_clinician(make_loader_dir):
    root, tx = make_loader_dir()
    # The clinician always chooses a forbidden self-loop in state 0.
    clinician = np.loadtxt(root / "expertPolicy.csv", delimiter=",")
    clinician[0] = 0.0
    clinician[0, 24] = 1.0
    tx[0, 24, [0, 2]] = [1.0, 0.0]
    np.savetxt(root / "expertPolicy.csv", clinician, delimiter=",")
    np.savetxt(root / "transitionFunction.csv", tx.reshape(-1, 5), delimiter=",")

    loaded = load_model(root)
    assert_allclose(loaded.model.edge_actions, [0, 15])
    assert_allclose(loaded.model.reference_policy, [1.0, 1.0])
    assert loaded.raw_metrics is loaded.audit is None


def test_loader_falls_back_when_admissible_actions_have_zero_clinician_mass(
    make_loader_dir,
):
    root, _ = make_loader_dir(second_state_probabilities=(1.0, 0.0, 0.0))
    loaded = load_model(root, tau_hard=0.0, with_audit=True)
    model = loaded.model

    # Both actions pass the zero threshold; only the first admissible argmax gets mass.
    second_state = model.edge_states == 1
    assert_allclose(model.edge_actions[second_state], [3, 15])
    assert_allclose(model.reference_policy[second_state], [1.0, 0.0])
    assert loaded.audit["argmax_fallback_states"] == 0
    assert loaded.audit["raw_clinician_unsafe_action_fraction"] == pytest.approx(
        0.6 * 0.495 + 0.4
    )


def test_loader_audits_safe_edges_and_weighted_dose_grid(make_loader_dir):
    root, _ = make_loader_dir()
    audit = load_model(root, w_iv=0.8, w_vp=1.5, with_audit=True).audit
    assert audit["safe_pairs"] == 3
    assert audit["admissible_pairs"] == 5
    assert (audit["safe_actions_min"], audit["safe_actions_max"]) == (1, 2)
    assert audit["argmax_fallback_states"] == 1
    assert audit["high_sofa_states"] == 1
    # Dose levels (IV, VP) immediately below and at each high-dose threshold.
    exposure = {row["action"]: row["weighted_exposure"] for row in audit["action_grid"]}
    assert_allclose([exposure[a] for a in (12, 13, 17, 18)], [0, 1.5, 0.8, 2.3])


def test_loaded_model_clinical_and_trajectory_optima(make_loader_dir):
    root, transitions = make_loader_dir()
    transitions[0, 15, [2, 3]] = [0.5, 0.5]  # Equal death and survival probability.
    np.savetxt(
        root / "transitionFunction.csv", transitions.reshape(-1, 5), delimiter=","
    )
    model = load_model(root).model
    budgets = np.array([0.7, 0.75])
    radius = 0.05
    lp = lp_solvers.solve_exact(model, budgets)
    exp = exp_solvers.solve_exact(model, budgets, kl_budget=radius)

    # For p = policy(3 | 0), reward = 0.7 + 0.3p and dose = 0.5 + 0.3p.
    for result, reward, dose in ((lp, 0.95, 0.75), (exp, 0.88082299, 0.68082299)):
        assert result.status == "optimal", result.diagnostics
        ev = evaluate(model, result.last_solution.policy)
        assert_allclose(ev.returns, [reward, 0.6, dose], atol=1e-8, rtol=0)
        assert np.all(ev.cost_returns <= budgets + 1e-8)
        assert_allclose(
            ev.edge_occupancy, result.last_solution.edge_occupancy, atol=1e-8
        )
        assert_allclose(
            model.flow @ ev.edge_occupancy, model.initial_distribution, atol=1e-8
        )
        kl = trajectory_kl(model, ev.edge_occupancy)
        if result is exp:
            assert_allclose(kl, radius, atol=1e-8, rtol=0)
        else:
            assert kl > radius
