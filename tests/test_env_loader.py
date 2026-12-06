"""Tests for ICU-Sepsis table loading, safe-edge filtering, and dose encoding."""

from hypothesis import given, strategies as st
import numpy as np
from numpy.testing import assert_allclose
import pytest

from icu_sepsis_cmdp import load_model
from icu_sepsis_cmdp.core import action_levels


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
    model = load_model(root)
    assert_allclose(model.states, [0, 0, 1])
    assert_allclose(model.actions, [3, 15, 15])
    assert_allclose(model.expert, [0.4, 0.6, 1.0])
    assert_allclose(model.C, [[1, 1, 0], [1, 0.5, 0.5]])
    assert_allclose(model.r, [1, 1, 1])
    assert model.raw_metrics is not None
    assert model.raw_metrics[0] == pytest.approx(0.6 * 0.5 + 0.4 * 0.015)

    # A safe self-loop without an exit invalidates the undiscounted model.
    tx[0, 3, [0, 3]] = [1.0, 0.0]
    np.savetxt(root / "transitionFunction.csv", tx.reshape(-1, 5), delimiter=",")
    with pytest.raises(ValueError, match="nonabsorbing"):
        load_model(root)
    assert load_model(root, gamma=0.9).gamma == 0.9


def test_loader_falls_back_when_admissible_actions_have_zero_clinician_mass(
    make_loader_dir,
):
    root, _ = make_loader_dir(second_state_probabilities=(1.0, 0.0, 0.0))
    model = load_model(root, tau_hard=0.0)

    # Both actions pass the zero threshold; only the first admissible argmax gets mass.
    second_state = model.states == 1
    assert_allclose(model.actions[second_state], [3, 15])
    assert_allclose(model.expert[second_state], [1.0, 0.0])
    assert model.audit["argmax_fallback_states"] == 0
    assert model.audit["raw_clinician_unsafe_action_fraction"] == pytest.approx(
        0.6 * 0.495 + 0.4
    )


def test_loader_audits_safe_edges_and_weighted_dose_grid(make_loader_dir):
    root, _ = make_loader_dir()
    audit = load_model(root, w_iv=0.8, w_vp=1.5).audit
    assert audit["model_matrix_s"] >= 0
    assert audit["safe_pairs"] == 3
    assert audit["admissible_pairs"] == 5
    assert (audit["safe_actions_min"], audit["safe_actions_max"]) == (1, 2)
    assert audit["argmax_fallback_states"] == 1
    assert audit["high_sofa_states"] == 1
    assert audit["action_grid"] == [
        {
            "action": 5 * iv + vp,
            "iv_level": iv,
            "vp_level": vp,
            "weighted_exposure": 0.8 * (iv >= 3) + 1.5 * (vp >= 3),
        }
        for iv in range(5)
        for vp in range(5)
    ]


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
