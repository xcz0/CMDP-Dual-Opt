"""Tests for solver trace certification and reusable CMDP analysis helpers."""

from hypothesis import given, settings
import numpy as np
from numpy.testing import assert_allclose
import pytest

from icu_sepsis_cmdp import evaluate
from icu_sepsis_cmdp.analysis import (
    chord_knee,
    clinical_baselines,
    lp_policy_metrics,
    mixing_state_profiles,
    solve_kl_frontier_point,
    solve_local_action_caps,
    solve_lp_budget_point,
    state_action_profiles,
    verify_lp_reference,
)
from icu_sepsis_cmdp.solvers.exp import (
    admm as admm_exp,
    cone_exact as exp_cone_solver,
    npg_pd as npg_pd_exp,
)
from icu_sepsis_cmdp.solvers.lp import exact as lp_exact, npg_pd
from icu_sepsis_cmdp.solvers.trace import (
    TRACE_COLUMNS,
    archive_label,
    certify_trace,
    final_window_summary,
    normalize_clinical_trace,
    verify_checkpoint_policy,
)
from tests.strategies import feasible_exp_instances, feasible_lp_instances


@settings(max_examples=15)
@given(feasible_lp_instances(max_states=3))
def test_lp_reference_baselines_and_trace_certification(instance):
    model, budgets, _ = instance
    ref, reference, lp_summary = verify_lp_reference(model, budgets)
    assert ref.status == "optimal"
    assert lp_summary["feasible"]
    assert lp_summary["extra_actions"] <= 2

    baselines = {row["name"]: row for row in clinical_baselines(model)}
    assert set(baselines) == {"Safe expert", "Safe uniform", "Reward optimum"}
    assert baselines["Reward optimum"]["reward"] >= reference["reward"] - 1e-8

    point = solve_lp_budget_point(model, budgets)
    assert point["status"] == "optimal"
    assert_allclose(point["reward"], reference["reward"], atol=1e-8)

    run = npg_pd.solve(model, budgets, max_iter=4, log_every=2, checkpoints=(2, 4))
    certified = certify_trace(
        model,
        run,
        problem="LP",
        method="NPG-PD",
        limits=budgets,
        optimum=reference["reward"],
        include_diagnostic_time=True,
    )
    assert len(certified) == 9  # steps 0, 2, 4 across last/avg/tail
    for row in certified:
        assert set(row).issubset(TRACE_COLUMNS)
        assert row["dual_suboptimality"] >= -1e-9

    assert run.policy is not None
    last_row = next(r for r in reversed(certified) if r["variant"] == "last")
    verify_checkpoint_policy(model, run.policy, last_row, problem="LP")
    metrics = lp_policy_metrics(model, run.policy, ref, budgets)
    assert metrics["flow_residual"] <= 1e-10

    window = final_window_summary(certified, problem="LP", fraction=0.5)
    assert window["checkpoints"] == 2
    assert window["max_excess"].shape == (2,)


@settings(max_examples=12)
@given(feasible_exp_instances(allow_zero_prior=False, allow_unreachable=False))
def test_exp_trace_certification_and_window_summary(instance):
    model, budgets, kl_budget, _ = instance
    ref = exp_cone_solver.solve(model, budgets, kl_budget=kl_budget)
    assert ref.status == "optimal" and ref.policy is not None
    optimum = evaluate(model, ref.policy).reward_return
    limits = np.r_[budgets, kl_budget]

    for name, solver in (("NPG-PD", npg_pd_exp), ("ADMM", admm_exp)):
        run = solver.solve(model, budgets, kl_budget=kl_budget, max_iter=4, log_every=2)
        rows = certify_trace(
            model,
            run,
            problem="EXP",
            method=name,
            limits=limits,
            optimum=optimum,
        )
        assert rows
        assert run.policy is not None
        last_row = next(r for r in reversed(rows) if r["variant"] == "last")
        verify_checkpoint_policy(model, run.policy, last_row, problem="EXP")
        window = final_window_summary(rows, problem="EXP")
        assert window["peak_to_peak"].shape == (3,)


def test_mixing_profiles_chord_knee_and_legacy_trace_normalization(one_step_model):
    res = lp_exact.solve(one_step_model, [0.2, 0.3])
    profiles = mixing_state_profiles(
        one_step_model, res, sofa=[11.0, 5.0], mean_bp=[-0.5, 0.1], lactate=[1.2, -0.2]
    )
    assert [row["action"] for row in profiles] == [0, 3, 15]
    assert all(row["state"] == 0 for row in profiles)
    assert_allclose([row["q_adjusted"] for row in profiles], profiles[0]["q_adjusted"])

    # Concave piecewise curve with clear interior maximum chord offset at x = 2.
    curve = [
        {"status": "optimal", "kl_budget": 0.0, "trajectory_kl": 0.0, "reward": 0.50},
        {"status": "optimal", "kl_budget": 2.0, "trajectory_kl": 2.0, "reward": 0.85},
        {"status": "optimal", "kl_budget": 10.0, "trajectory_kl": 10.0, "reward": 0.90},
    ]
    knee = chord_knee(curve)
    assert knee is not None
    assert knee["kl_budget"] == 2.0
    assert knee["neighbors"] == [0.0, 10.0]
    assert knee["slope_left_pp_per_nat"] > knee["slope_right_pp_per_nat"]

    legacy = normalize_clinical_trace(
        [
            {"algorithm": "NPG-PD normalized mean", "iteration": "50"},
            {"algorithm": "ADMM", "iteration": "100"},
        ]
    )
    assert legacy[0]["method"] == "NPG-PD normalized" and legacy[0]["variant"] == "avg"
    assert legacy[1]["method"] == "ADMM" and legacy[1]["variant"] == "last"
    assert archive_label("NPG-PD", "tail") == "NPG-PD tail"
    with pytest.raises(ValueError, match="variant"):
        archive_label("NPG-PD", "invalid")


def test_frontier_point_and_local_action_caps_inclusion(two_state_model):
    budgets = 0.9 * evaluate(two_state_model, two_state_model.expert).cost_returns
    doctor = evaluate(two_state_model, two_state_model.expert)
    lp = lp_exact.solve(two_state_model, budgets)
    assert lp.status == "optimal" and lp.policy is not None
    lp_eval = evaluate(two_state_model, lp.policy)
    lp_kl = float(
        solve_kl_frontier_point(
            two_state_model,
            budgets,
            100.0,
            lp_policy=lp.policy,
            lp_eval=lp_eval,
            lp_kl=0.5,
            doctor_reward=doctor.reward_return,
        )[0]["trajectory_kl"]
    )

    row, policy, ev = solve_kl_frontier_point(
        two_state_model,
        budgets,
        0.05,
        lp_policy=lp.policy,
        lp_eval=lp_eval,
        lp_kl=lp_kl,
        doctor_reward=doctor.reward_return,
    )
    assert row["status"] == "optimal" and policy is not None and ev is not None
    profiles = state_action_profiles(
        two_state_model, [0, 1], policy, ev, source="frontier", kl_budget=0.05
    )
    caps = {(r["state"], r["action"]): r["probability"] for r in profiles}
    local = solve_local_action_caps(
        two_state_model,
        budgets,
        [(0, 3), (1, 3)],
        caps,
        doctor_reward=doctor.reward_return,
        lp_reward=lp_eval.reward_return,
        exp_reward=float(row["reward"]),
    )
    assert [r["limited_states"] for r in local] == ["0", "1", "0+1"]
    assert local[2]["reward"] <= min(local[0]["reward"], local[1]["reward"]) + 1e-8
    assert row["reward"] <= local[2]["reward"] + 1e-8
