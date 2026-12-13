"""Tests for ICU-Sepsis table loading, safe-edge filtering, and dose encoding."""

import numpy as np
import pytest
from hypothesis import given, strategies as st
from numpy.testing import assert_allclose

from icu_sepsis_cmdp.core import action_levels
from icu_sepsis_cmdp.data import build_model, load_model
from icu_sepsis_cmdp.data import load_tables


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
    assert_allclose(model.states, [0, 0, 1])
    assert_allclose(model.actions, [3, 15, 15])
    assert_allclose(model.expert, [0.4, 0.6, 1.0])
    assert_allclose(model.C, [[1, 1, 0], [1, 0.5, 0.5]])
    assert_allclose(model.r, [1, 1, 1])
    assert loaded.raw_metrics is not None
    assert loaded.raw_metrics[0] == pytest.approx(0.6 * 0.5 + 0.4 * 0.015)

    # A safe self-loop without an exit invalidates the undiscounted model.
    tx[0, 3, [0, 3]] = [1.0, 0.0]
    np.savetxt(root / "transitionFunction.csv", tx.reshape(-1, 5), delimiter=",")
    tables = load_tables(root)
    build_model(tables, tau_hard=0.25)  # Excludes the self-loop.
    with pytest.raises(ValueError, match="nonabsorbing"):
        build_model(tables, tau_hard=0.01)
    assert load_model(root, gamma=0.9).model.gamma == 0.9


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
    assert_allclose(loaded.model.actions, [0, 15])
    assert_allclose(loaded.model.expert, [1.0, 1.0])
    assert loaded.raw_metrics is loaded.audit is None


def test_loader_falls_back_when_admissible_actions_have_zero_clinician_mass(
    make_loader_dir,
):
    root, _ = make_loader_dir(second_state_probabilities=(1.0, 0.0, 0.0))
    loaded = load_model(root, tau_hard=0.0, with_audit=True)
    model = loaded.model

    # Both actions pass the zero threshold; only the first admissible argmax gets mass.
    second_state = model.states == 1
    assert_allclose(model.actions[second_state], [3, 15])
    assert_allclose(model.expert[second_state], [1.0, 0.0])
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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"gamma": 0.0}, "gamma"),
        ({"gamma": 1.1}, "gamma"),
        ({"tau_hard": -0.1}, "tau_hard"),
        ({"tau_hard": 1.1}, "tau_hard"),
        ({"w_vp": -0.5}, "nonnegative weights"),
        ({"w_iv": np.nan}, "finite"),
    ],
)
def test_loader_rejects_invalid_hyperparameters(make_loader_dir, kwargs, match):
    root, _ = make_loader_dir()
    with pytest.raises(ValueError, match=match):
        load_model(root, **kwargs)


def test_load_tables_and_build_model_reuse_matches_load_model(make_loader_dir):
    root, _ = make_loader_dir()
    tables = load_tables(root)
    for kwargs in (
        {},
        {"tau_hard": 0.0},
        {"w_vp": 1.5, "w_iv": 0.0},
        {"gamma": 0.9, "tau_sofa": 15.0},
    ):
        direct = load_model(root, **kwargs)
        reused = build_model(tables, **kwargs)
        assert_allclose(reused.model.states, direct.model.states)
        assert_allclose(reused.model.actions, direct.model.actions)
        assert_allclose(reused.model.r, direct.model.r)
        assert_allclose(reused.model.C, direct.model.C)
        assert_allclose(reused.model.d0, direct.model.d0)
        assert_allclose(reused.model.expert, direct.model.expert)
        assert reused.audit is direct.audit is None
        assert reused.raw_metrics is direct.raw_metrics is None
