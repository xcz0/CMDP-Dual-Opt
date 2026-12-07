"""Regression tests for pandas CSV I/O, legacy --plot-only schemas, and academic figures."""

import csv
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

from experiments import read_csv, to_dataframe, write_csv, write_trace
from experiments.pareto import check_monotonicity
from icu_sepsis_cmdp.plotting import (
    SAVE_DPI,
    bool_column,
    float_column,
    format_action_tick,
    plot_benchmark,
    plot_exp_benchmark,
    plot_kl_frontier,
    plot_pareto,
    prepare_clinical_trace,
    prepare_exp_trace,
    prepare_frontier_frame,
    prepare_pareto_grid,
    prepare_profiles_frame,
    resolve_series_style,
)
from icu_sepsis_cmdp.plotting.clinical import (
    _budget_figure,
    _convergence_figure,
    _gap_figure,
    _phase_figure,
)
from icu_sepsis_cmdp.plotting.frontier import _frontier_figure, _state_actions_figure
from icu_sepsis_cmdp.plotting.trajectory import (
    _EXP_PANEL_SPECS,
    _render_exp_benchmark_figure,
)
from icu_sepsis_cmdp.solvers import TRACE_COLUMNS


def _sample_trace_rows() -> list[dict[str, Any]]:
    """Build synthetic LP trace rows with non-monotonic phase coordinates."""
    return [
        {
            "problem": "LP",
            "method": "NPG-PD",
            "variant": "last",
            "iteration": 10,
            "updates": 10,
            "evaluations": 11,
            "reward": 0.84,
            "reward_error": -0.02,
            "cost1": 0.65,
            "cost2": 1.70,
            "violation1": -0.01,
            "violation2": -0.05,
            "feasible": True,
            "lambda1": 0.25,
            "lambda2": 0.15,
            "dual_lambda1": 0.25,
            "dual_lambda2": 0.15,
            "dual_value": 0.87,
            "duality_gap": 0.03,
            "dual_suboptimality": 0.01,
            "bellman_residual": 1e-13,
            "elapsed_s": 0.2,
            "init_s": 0.01,
            "core_s": 0.15,
            "diagnostic_s": 0.04,
        },
        {
            "problem": "LP",
            "method": "NPG-PD",
            "variant": "last",
            "iteration": 0,
            "updates": 0,
            "evaluations": 1,
            "reward": 0.78,
            "reward_error": -0.08,
            "cost1": 0.73,
            "cost2": 1.95,
            "violation1": 0.07,
            "violation2": 0.19,
            "feasible": False,
            "lambda1": 0.0,
            "lambda2": 0.0,
            "dual_lambda1": 0.0,
            "dual_lambda2": 0.0,
            "dual_value": 0.88,
            "duality_gap": 0.10,
            "dual_suboptimality": 0.02,
            "bellman_residual": 1e-13,
            "elapsed_s": 0.05,
            "init_s": 0.01,
            "core_s": 0.01,
            "diagnostic_s": 0.03,
        },
        {
            "problem": "LP",
            "method": "NPG-PD",
            "variant": "last",
            "iteration": 5,
            "updates": 5,
            "evaluations": 6,
            "reward": 0.81,
            "reward_error": -0.05,
            "cost1": 0.68,
            "cost2": 1.80,
            "violation1": 0.02,
            "violation2": 0.04,
            "feasible": False,
            "lambda1": 0.40,
            "lambda2": 0.05,
            "dual_lambda1": 0.40,
            "dual_lambda2": 0.05,
            "dual_value": 0.875,
            "duality_gap": 0.065,
            "dual_suboptimality": 0.015,
            "bellman_residual": 1e-13,
            "elapsed_s": 0.12,
            "init_s": 0.01,
            "core_s": 0.08,
            "diagnostic_s": 0.03,
        },
        {
            "problem": "LP",
            "method": "NPG-PD normalized",
            "variant": "avg",
            "iteration": 0,
            "updates": 0,
            "evaluations": 1,
            "reward": 0.78,
            "reward_error": -0.08,
            "cost1": 0.73,
            "cost2": 1.95,
            "violation1": 0.07,
            "violation2": 0.19,
            "feasible": False,
            "lambda1": 0.0,
            "lambda2": 0.0,
            "dual_lambda1": 0.0,
            "dual_lambda2": 0.0,
            "dual_value": 0.88,
            "duality_gap": 0.10,
            "dual_suboptimality": 0.02,
            "bellman_residual": 1e-13,
            "elapsed_s": 0.05,
            "init_s": 0.01,
            "core_s": 0.01,
            "diagnostic_s": 0.03,
        },
        {
            "problem": "LP",
            "method": "NPG-PD normalized",
            "variant": "avg",
            "iteration": 10,
            "updates": 10,
            "evaluations": 11,
            "reward": 0.85,
            "reward_error": -0.01,
            "cost1": 0.65,
            "cost2": 1.72,
            "violation1": -0.01,
            "violation2": -0.03,
            "feasible": True,
            "lambda1": 0.20,
            "lambda2": 0.12,
            "dual_lambda1": 0.20,
            "dual_lambda2": 0.12,
            "dual_value": 0.868,
            "duality_gap": 0.018,
            "dual_suboptimality": 0.008,
            "bellman_residual": 1e-13,
            "elapsed_s": 0.21,
            "init_s": 0.01,
            "core_s": 0.16,
            "diagnostic_s": 0.04,
        },
    ]


def _write_legacy_dict_csv(
    path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...]
) -> None:
    """Write a CSV using stdlib csv.DictWriter to simulate pre-refactor artifacts."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def test_trace_csv_roundtrip_schema_missing_and_booleans(tmp_path):
    rows = _sample_trace_rows()
    trace_path = tmp_path / "trace.csv"
    write_trace(trace_path, rows)

    df = read_csv(trace_path)
    assert tuple(df.columns) == TRACE_COLUMNS
    assert len(df) == len(rows)
    assert df["tau"].isna().all()
    assert df["rho"].isna().all()
    assert df["feasible"].dtype == np.dtype(bool)
    assert df["feasible"].tolist() == [True, False, False, False, True]

    empty_path = tmp_path / "empty.csv"
    write_csv(empty_path, [], columns=("limited_states", "status"))
    empty_df = read_csv(empty_path)
    assert list(empty_df.columns) == ["limited_states", "status"]
    assert empty_df.empty

    with pytest.raises(ValueError, match="Unexpected columns"):
        to_dataframe([{"a": 1, "bad": 2}], columns=("a",))


def test_column_extractors_and_legacy_schema_adapters():
    legacy_rows = [
        {"x": "1.5", "feasible": "True"},
        {"x": "-2.25", "feasible": "False"},
        {"x": "0", "feasible": "true"},
    ]
    np.testing.assert_allclose(float_column(legacy_rows, "x"), [1.5, -2.25, 0.0])
    np.testing.assert_array_equal(
        bool_column(legacy_rows, "feasible"), [True, False, True]
    )

    frame = pd.DataFrame({"x": [1.5, -2.25], "feasible": [True, False]})
    np.testing.assert_allclose(float_column(frame, "x"), [1.5, -2.25])
    np.testing.assert_array_equal(bool_column(frame, "feasible"), [True, False])

    # Historical clinical trace with single `algorithm` column and no `method`/`variant`.
    legacy_clinical = [
        {
            "iteration": 0,
            "updates": 0,
            "core_s": 0.01,
            "reward": 0.78,
            "violation1": 0.07,
            "violation2": 0.19,
            "lambda1": 0.0,
            "lambda2": 0.0,
            "duality_gap": 0.09,
            "dual_suboptimality": 0.01,
            "algorithm": "NPG-PD normalized mean",
            "feasible": "False",
        },
        {
            "iteration": 50,
            "updates": 50,
            "core_s": 0.25,
            "reward": 0.86,
            "violation1": -1e-6,
            "violation2": -2e-6,
            "lambda1": 0.008,
            "lambda2": 0.010,
            "duality_gap": 1e-4,
            "dual_suboptimality": 5e-5,
            "algorithm": "ADMM rho=4",
            "feasible": "True",
        },
    ]
    prepared = prepare_clinical_trace(legacy_clinical)
    assert prepared.policy_order == ("NPG-PD normalized mean",)
    assert prepared.occupancy_order == ("ADMM rho=4",)
    assert len(prepared.paradigms) == 2

    # Overlapping ADMM relaxed vs adaptive variants must have distinct dash patterns.
    relaxed_style = resolve_series_style("ADMM relaxed")
    adaptive_style = resolve_series_style("ADMM adaptive")
    assert relaxed_style.dashes != adaptive_style.dashes
    assert relaxed_style.color != adaptive_style.color


def test_clinical_benchmark_stratification_symlog_bounds_and_rc_isolation(tmp_path):
    assert SAVE_DPI == 300
    before_rc = dict(mpl.rcParams)

    rows = _sample_trace_rows()
    # Add duplicate x-value at iteration 15 with same lambda1=0.25 to verify no aggregation.
    rows.append({**rows[0], "iteration": 15, "updates": 15, "lambda2": 0.30})
    trace_path = tmp_path / "legacy_trace.csv"
    _write_legacy_dict_csv(trace_path, rows, TRACE_COLUMNS)

    df = read_csv(trace_path)
    ref = {"reward": 0.86, "lambda1": 0.22, "lambda2": 0.14}

    # Single-paradigm input renders 1x2 compact layouts and exports multi-format outputs.
    outputs = plot_benchmark(df, ref, tmp_path / "figs", formats=("png", "pdf"))
    assert len(outputs) == 4
    assert all(path.is_file() and path.suffix == ".png" for path in outputs)
    assert all(path.with_suffix(".pdf").is_file() for path in outputs)

    # Global rcParams must remain untouched after publication_context exits.
    assert dict(mpl.rcParams) == before_rc

    single_trace = prepare_clinical_trace(df)
    assert len(single_trace.paradigms) == 1
    conv_single = _convergence_figure(single_trace, ref["reward"])
    assert len(conv_single.axes) == 2
    assert conv_single.axes[0].get_xlim()[0] >= 0.0

    # Adding ADMM rows triggers 2x2 paradigm stratification without negative symlog domain.
    mixed_rows = [
        *rows,
        {
            **rows[0],
            "method": "ADMM",
            "variant": "last",
            "iteration": 500,
            "updates": 500,
            "core_s": 0.4,
            "reward": 0.859999,
            "violation1": 1e-8,
            "violation2": -1e-7,
        },
    ]
    mixed_trace = prepare_clinical_trace(mixed_rows)
    assert len(mixed_trace.paradigms) == 2
    conv_mixed = _convergence_figure(mixed_trace, ref["reward"])
    bud_mixed = _budget_figure(mixed_trace)
    assert len(conv_mixed.axes) == 4
    assert len(bud_mixed.axes) == 4
    for ax in bud_mixed.axes:
        assert ax.get_xlim()[0] >= 0.0

    # Verify phase trajectory preserves exact iteration order (0 -> 5 -> 10 -> 15).
    fig = _phase_figure(single_trace, ref)
    dual_ax = fig.axes[0]
    assert dual_ax.get_legend() is None
    assert len(fig.legends) == 1
    legend_labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "NPG-PD" in legend_labels
    assert "LP reference" in legend_labels

    line = dual_ax.lines[0]
    np.testing.assert_allclose(line.get_xdata(), [0.0, 0.40, 0.25, 0.25])
    np.testing.assert_allclose(line.get_ydata(), [0.0, 0.05, 0.15, 0.30])


def test_gap_figure_handles_zero_feasible_checkpoints():
    infeasible_rows = [
        {**row, "violation1": 0.2, "violation2": 0.3, "feasible": False}
        for row in _sample_trace_rows()
    ]
    trace = prepare_clinical_trace(infeasible_rows)
    fig = _gap_figure(trace)
    policy_gap_ax, dual_error_ax = fig.axes
    assert any(
        text.get_text() == "No feasible checkpoint" for text in policy_gap_ax.texts
    )
    assert policy_gap_ax.get_xlim()[0] >= 0.0
    assert dual_error_ax.get_xlim()[0] >= 0.0
    assert len(fig.legends) == 1


def test_pareto_plotting_percentage_scale_and_tight_grid_bounds(tmp_path):
    pareto_rows = [
        {"factor1": 0.6, "factor2": 0.6, "d1": 0.5, "d2": 1.0, "status": "infeasible"},
        {
            "factor1": 0.6,
            "factor2": 0.9,
            "d1": 0.5,
            "d2": 1.5,
            "status": "optimal",
            "reward": 0.80,
        },
        {
            "factor1": 0.9,
            "factor2": 0.6,
            "d1": 0.7,
            "d2": 1.0,
            "status": "optimal",
            "reward": 0.82,
        },
        {
            "factor1": 0.9,
            "factor2": 0.9,
            "d1": 0.7,
            "d2": 1.5,
            "status": "optimal",
            "reward": 0.869,
        },
    ]
    baselines = [
        {"name": "Safe expert", "reward": 0.782, "cost1": 0.6, "cost2": 1.3},
        {"name": "Reward optimum", "reward": 0.875, "cost1": 0.88, "cost2": 3.32},
    ]
    check_monotonicity(to_dataframe(pareto_rows))
    grid = prepare_pareto_grid(pareto_rows, baselines)
    assert grid.primary_point is not None
    assert np.isclose(grid.primary_point[2], 86.9)

    (out_path,) = plot_pareto(pareto_rows, baselines, tmp_path / "mixed")
    assert out_path.is_file()

    all_infeasible = [
        {"d1": 0.5, "d2": 1.0, "status": "infeasible"},
        {"d1": 0.7, "d2": 1.5, "status": "infeasible"},
    ]
    check_monotonicity(to_dataframe(all_infeasible))
    (infeas_path,) = plot_pareto(all_infeasible, baselines, tmp_path / "infeas")
    assert infeas_path.is_file()

    bad_rows = [
        {"d1": 0.5, "d2": 1.0, "status": "optimal", "reward": 0.85},
        {"d1": 0.7, "d2": 1.5, "status": "optimal", "reward": 0.80},
    ]
    with pytest.raises(ValueError, match="monotonicity"):
        check_monotonicity(to_dataframe(bad_rows))

    bad_infeas = [
        {"d1": 0.5, "d2": 1.0, "status": "optimal", "reward": 0.85},
        {"d1": 0.7, "d2": 1.5, "status": "infeasible"},
    ]
    with pytest.raises(ValueError, match="monotonicity"):
        check_monotonicity(to_dataframe(bad_infeas))


def test_exp_benchmark_asymmetric_axes_and_legacy_missing_updates(tmp_path):
    # Legacy trajectory CSV without `updates` column (uses `iteration` only).
    legacy_traj_rows = [
        {
            "problem": "LP",
            "method": "NPG-PD",
            "variant": "last",
            "iteration": 0,
            "duality_gap": 0.09,
            "violation1": 0.07,
            "violation2": 0.19,
            "violation_kl": "",
            "lambda1": 0.0,
            "lambda2": 0.0,
            "tau": "",
            "feasible": "False",
        },
        {
            "problem": "LP",
            "method": "NPG-PD",
            "variant": "last",
            "iteration": 100,
            "duality_gap": 0.01,
            "violation1": -1e-4,
            "violation2": 1e-4,
            "violation_kl": "",
            "lambda1": 0.008,
            "lambda2": 0.010,
            "tau": "",
            "feasible": "False",
        },
        {
            "problem": "EXP",
            "method": "NPG-PD",
            "variant": "last",
            "iteration": 100,
            "duality_gap": 1e-9,
            "violation1": -1e-10,
            "violation2": -1e-10,
            "violation_kl": 5e-11,
            "lambda1": 0.005,
            "lambda2": 0.004,
            "tau": 0.017,
            "feasible": "True",
        },
    ]
    legacy_cols = tuple(legacy_traj_rows[0].keys())
    exp_trace_path = tmp_path / "exp_trace.csv"
    _write_legacy_dict_csv(exp_trace_path, legacy_traj_rows, legacy_cols)
    refs = {
        "LP": {"status": "optimal", "prices": [0.0083, 0.0101]},
        "EXP": {"status": "optimal", "prices": [0.0054, 0.0046, 0.0171]},
    }
    exp_df = read_csv(exp_trace_path)
    out_paths = plot_exp_benchmark(exp_df, refs, tmp_path / "exp_figs")
    assert len(out_paths) == 3
    assert all(p.is_file() for p in out_paths)

    prepared_exp = prepare_exp_trace(exp_df)
    assert "updates" in prepared_exp.columns
    mult_fig = _render_exp_benchmark_figure(_EXP_PANEL_SPECS[2], prepared_exp, refs)
    # 5 active panels (LP row 0/1, EXP row 0/1/2), no phantom off-axis subplot.
    assert len(mult_fig.axes) == 5
    lp_bottom_ax = mult_fig.axes[2]
    exp_kl_ax = mult_fig.axes[4]
    assert lp_bottom_ax.get_xlabel() == "Updates"
    assert lp_bottom_ax.xaxis.get_ticklabels() or lp_bottom_ax.get_xticks().size > 0
    assert "KL temperature" in exp_kl_ax.get_ylabel()
    assert exp_kl_ax.yaxis.get_tick_params()["labelleft"] is True

    mult_labels = [t.get_text() for t in mult_fig.legends[0].get_texts()]
    assert "NPG-PD" in mult_labels
    assert "Reference price" in mult_labels


def test_frontier_deduplication_inset_and_action_dose_labels(tmp_path):
    assert format_action_tick(20, is_focus=True) == "a=20*\n(IV 4, VP 0)"
    assert format_action_tick(1, is_focus=False) == "a=1\n(IV 0, VP 1)"

    frontier_rows = [
        {"kl_budget": 0.0, "status": "infeasible"},
        {
            "kl_budget": 0.05,
            "status": "optimal",
            "trajectory_kl": 0.05,
            "reward": 0.787,
        },
        {"kl_budget": 0.1, "status": "optimal", "trajectory_kl": 0.1, "reward": 0.794},
        {"kl_budget": 0.5, "status": "optimal", "trajectory_kl": 0.5, "reward": 0.811},
        {"kl_budget": 1.0, "status": "optimal", "trajectory_kl": 1.0, "reward": 0.822},
        {"kl_budget": 3.0, "status": "optimal", "trajectory_kl": 3.0, "reward": 0.843},
        {
            "kl_budget": 12.68,
            "status": "optimal",
            "trajectory_kl": 12.68,
            "reward": 0.869,
        },
        # Duplicate LP saturation plateau point should be deduplicated.
        {
            "kl_budget": 13.95,
            "status": "optimal",
            "trajectory_kl": 12.68,
            "reward": 0.869,
        },
    ]
    profile_rows = [
        {
            "source": "safe_doctor",
            "kl_budget": "",
            "state": 0,
            "action": 0,
            "probability": 0.4,
        },
        {
            "source": "safe_doctor",
            "kl_budget": "",
            "state": 0,
            "action": 3,
            "probability": 0.6,
        },
        {
            "source": "clinical_lp",
            "kl_budget": "",
            "state": 0,
            "action": 0,
            "probability": 0.1,
        },
        {
            "source": "clinical_lp",
            "kl_budget": "",
            "state": 0,
            "action": 3,
            "probability": 0.9,
        },
        {
            "source": "frontier",
            "kl_budget": 1.0,
            "state": 0,
            "action": 0,
            "probability": 0.25,
        },
        {
            "source": "frontier",
            "kl_budget": 1.0,
            "state": 0,
            "action": 3,
            "probability": 0.75,
        },
        {
            "source": "frontier",
            "kl_budget": 3.0,
            "state": 0,
            "action": 3,
            "probability": 0.82,
        },
        {
            "source": "safe_doctor",
            "kl_budget": "",
            "state": 1,
            "action": 15,
            "probability": 1.0,
        },
        {
            "source": "frontier",
            "kl_budget": 1.0,
            "state": 1,
            "action": 15,
            "probability": 0.8,
        },
    ]
    f_path = tmp_path / "frontier.csv"
    p_path = tmp_path / "state_profiles.csv"
    _write_legacy_dict_csv(
        f_path, frontier_rows, ("kl_budget", "status", "trajectory_kl", "reward")
    )
    _write_legacy_dict_csv(
        p_path,
        profile_rows,
        ("source", "kl_budget", "state", "action", "probability"),
    )
    summary = {
        "targets": [[0, 3], [1, 15]],
        "safe_doctor": {"trajectory_kl": 0.0, "reward": 0.782},
        "clinical_lp": {"trajectory_kl": 12.68, "reward": 0.869},
        "knee_refined": {"kl_budget": 3.0, "trajectory_kl": 3.0},
    }
    f_df = read_csv(f_path)
    p_df = read_csv(p_path)
    prep_f = prepare_frontier_frame(f_df)
    assert len(prep_f) == 6

    frontier_fig_path, actions_fig_path = plot_kl_frontier(
        f_df, p_df, summary, tmp_path / "kl_figs"
    )
    assert frontier_fig_path.is_file()
    assert actions_fig_path.is_file()

    # Dense low-KL scan + wide range triggers embedded low-KL zoom inset.
    front_fig = _frontier_figure(prep_f, summary)
    assert len(front_fig.axes[0].child_axes) == 1

    actions_fig = _state_actions_figure(prep_f, prepare_profiles_frame(p_df), summary)
    tick_texts = [t.get_text() for t in actions_fig.axes[0].get_xticklabels()]
    assert "a=3*\n(IV 0, VP 3)" in tick_texts
    assert len(actions_fig.legends) == 1
