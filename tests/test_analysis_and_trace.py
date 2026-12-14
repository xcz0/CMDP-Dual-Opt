"""Tests for solver trace certification and reusable CMDP analysis helpers."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from numpy.testing import assert_allclose

from experiments import clinical
from experiments.pareto import check_monotonicity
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
from icu_sepsis_cmdp.core import evaluate, trajectory_kl
from icu_sepsis_cmdp.solvers import (
    certify_trace,
    final_window_summary,
    verify_checkpoint_policy,
)
from icu_sepsis_cmdp.solvers import exp as exp_solvers
from icu_sepsis_cmdp.solvers import lp as lp_solvers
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

    run = lp_solvers.solve_npg_pd(
        model, budgets, max_iter=4, log_every=2, checkpoints=(2, 4)
    )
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
        assert row["dual_suboptimality"] >= -1e-9

    assert "last" in run.solutions
    last_row = next(r for r in reversed(certified) if r["variant"] == "last")
    evaluated = verify_checkpoint_policy(
        model, run.last_solution.policy, last_row, problem="LP"
    )
    metrics = lp_policy_metrics(
        model, run.last_solution.policy, evaluated, ref.last_solution, budgets
    )
    assert metrics["flow_residual"] <= 1e-10

    window = final_window_summary(certified, problem="LP", fraction=0.5)
    assert window["checkpoints"] == 2
    last = [row for row in certified if row["variant"] == "last"][-2:]
    excess = [[r["violation1"], r["violation2"]] for r in last]
    assert_allclose(window["max_excess"], np.maximum(0, np.max(excess, axis=0)))
    assert_allclose(window["peak_to_peak"], np.ptp(excess, axis=0))


@settings(max_examples=12)
@given(feasible_exp_instances())
def test_exp_trace_certification_and_window_summary(instance):
    model, budgets, kl_budget, _ = instance
    ref = exp_solvers.solve_exact(model, budgets, kl_budget=kl_budget)
    assert ref.status == "optimal" and "last" in ref.solutions
    optimum = evaluate(model, ref.last_solution.policy).reward_return
    limits = np.r_[budgets, kl_budget]

    for name, solver in (
        ("NPG-PD", exp_solvers.solve_npg_pd),
        ("ADMM", exp_solvers.solve_admm),
    ):
        run = solver(model, budgets, kl_budget=kl_budget, max_iter=4, log_every=2)
        rows = certify_trace(
            model,
            run,
            problem="EXP",
            method=name,
            limits=limits,
            optimum=optimum,
        )
        assert rows
        for row in rows:
            assert row["violation_kl"] == pytest.approx(
                row["trajectory_kl"] - kl_budget
            )
        assert "last" in run.solutions
        last_row = next(r for r in reversed(rows) if r["variant"] == "last")
        verify_checkpoint_policy(
            model, run.last_solution.policy, last_row, problem="EXP"
        )
        window = final_window_summary(rows, problem="EXP")
        assert window["peak_to_peak"].shape == (3,)


def test_mixing_profiles_and_chord_knee(one_step_model):
    res = lp_solvers.solve_exact(one_step_model, [0.2, 0.3])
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


def test_frontier_point_and_local_action_caps_inclusion(two_state_model):
    doctor = evaluate(two_state_model, two_state_model.reference_policy)
    budgets = 0.9 * doctor.cost_returns
    lp = lp_solvers.solve_exact(two_state_model, budgets)
    assert lp.status == "optimal" and "last" in lp.solutions
    lp_eval = evaluate(two_state_model, lp.last_solution.policy)
    row, policy, ev = solve_kl_frontier_point(
        two_state_model,
        budgets,
        0.05,
        lp_policy=lp.last_solution.policy,
        lp_eval=lp_eval,
        lp_kl=trajectory_kl(two_state_model, lp_eval.edge_occupancy),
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


def test_matched_methods_count_actual_evaluations(sequential_model, monkeypatch):
    from unittest.mock import Mock

    from icu_sepsis_cmdp.core import evaluation

    # Count one joint value/occupancy solve per exact policy evaluation.
    counter = Mock(wraps=evaluation.solve_values_and_visits)
    monkeypatch.setattr(evaluation, "solve_values_and_visits", counter)
    for name, solve, params in clinical.evaluation_methods(31, 12, inner_steps=3):
        counter.reset_mock()
        result = solve(sequential_model, [0.4, 0.5], **params)
        assert counter.call_count == result.trace[-1].evaluations == 31, name
        assert [point.evaluations for point in result.trace] == [1, 13, 25, 31]


@pytest.mark.parametrize(
    "relaxed", [{"status": "optimal", "reward": 0.8}, {"status": "infeasible"}]
)
def test_pareto_rejects_worse_outcome_after_budget_relaxation(relaxed):
    rows = [
        dict(d1=0.5, d2=1.0, status="optimal", reward=0.85),
        dict(d1=0.7, d2=1.5, **relaxed),
    ]
    with pytest.raises(ValueError, match="monotonicity"):
        check_monotonicity(pd.DataFrame(rows))


@pytest.mark.parametrize("problem", ["LP", "EXP"])
def test_sparse_checkpoints_share_one_price_evaluation(
    sequential_model, problem, monkeypatch
):
    from unittest.mock import Mock

    from icu_sepsis_cmdp.solvers import trace

    model = sequential_model
    budgets = np.array([1.0, 1.0])
    options = dict(max_iter=7, log_every=4, checkpoints=(3, 6))
    if problem == "LP":
        solver = lp_solvers.solve_npg_pd
        limits = budgets
        dual_name = "fixed_price_dual"
    else:
        solver = exp_solvers.solve_npg_pd
        options["kl_budget"] = 0.5
        limits = np.r_[budgets, 0.5]
        dual_name = "trajectory_kl_dual"

    result = solver(model, budgets, **options)
    dense = solver(model, budgets, **(options | dict(checkpoints=range(8))))
    assert [point.iteration for point in result.trace] == [0, 3, 4, 6, 7]
    for point in result.trace:
        if point.iteration in (0, 4):
            assert not point.solutions
            continue
        masses = [
            step.solutions["last"].edge_occupancy
            for step in dense.trace[1 : point.iteration + 1]
        ]
        for variant, start in (("avg", 0), ("tail", point.iteration // 2)):
            assert_allclose(
                point.solutions[variant].edge_occupancy,
                np.mean(masses[start:], axis=0),
                atol=1e-12,
            )

    counter = Mock(wraps=getattr(trace, dual_name))
    monkeypatch.setattr(trace, dual_name, counter)
    rows = certify_trace(
        model, result, problem=problem, method="NPG-PD", limits=limits, optimum=0.0
    )
    assert counter.call_count == len(result.trace)
    assert len(rows) == 3 * len(result.trace)


def test_missing_last_solution_reports_status():
    from icu_sepsis_cmdp.solvers import SolverResult

    with pytest.raises(ValueError, match="infeasible"):
        _ = SolverResult(status="infeasible").last_solution
