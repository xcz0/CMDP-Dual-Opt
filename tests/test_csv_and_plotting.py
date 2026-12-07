"""Regression tests for pandas CSV I/O, historical --plot-only inputs, and Seaborn figures."""

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from experiments import read_csv, to_dataframe, write_csv, write_trace
from experiments.pareto import check_monotonicity
from icu_sepsis_cmdp.plotting import (
    bool_column,
    float_column,
    plot_benchmark,
    plot_exp_benchmark,
    plot_kl_frontier,
    plot_pareto,
    prepare_clinical_trace,
)
from icu_sepsis_cmdp.plotting.clinical import _gap_figure, _phase_figure
from icu_sepsis_cmdp.plotting.trajectory import (
    _prepare_exp_trace,
    _prepare_frontier_frame,
    _prepare_profiles_frame,
    _render_exp_benchmark_figure,
    _EXP_PANEL_SPECS,
    _state_actions_figure,
)
from icu_sepsis_cmdp.solvers import TRACE_COLUMNS


def _sample_trace_rows() -> list[dict[str, Any]]:
    """Build synthetic LP and EXP trace rows with non-monotonic phase coordinates."""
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
    """Write a CSV using stdlib csv.DictWriter to simulate pre-Stage-1 artifacts."""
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

    # Empty table with explicit columns must round-trip cleanly.
    empty_path = tmp_path / "empty.csv"
    write_csv(empty_path, [], columns=("limited_states", "status"))
    empty_df = read_csv(empty_path)
    assert list(empty_df.columns) == ["limited_states", "status"]
    assert empty_df.empty

    # Unexpected columns raise ValueError when explicit columns are provided.
    with pytest.raises(ValueError, match="Unexpected columns"):
        to_dataframe([{"a": 1, "bad": 2}], columns=("a",))


def test_column_extractors_handle_native_and_legacy_string_inputs():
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


def test_legacy_csv_plot_only_and_phase_order_without_aggregation(tmp_path):
    rows = _sample_trace_rows()
    # Add duplicate x-value at iteration 15 with same lambda1=0.25 to verify estimator=None.
    rows.append({**rows[0], "iteration": 15, "updates": 15, "lambda2": 0.30})
    trace_path = tmp_path / "legacy_trace.csv"
    _write_legacy_dict_csv(trace_path, rows, TRACE_COLUMNS)

    df = read_csv(trace_path)
    ref = {"reward": 0.86, "lambda1": 0.22, "lambda2": 0.14}
    outputs = plot_benchmark(df, ref, tmp_path / "figs")
    assert len(outputs) == 4
    assert all(path.is_file() for path in outputs)

    # Verify phase trajectory preserves exact iteration order (0 -> 5 -> 10 -> 15),
    # without sorting along lambda1 (0.0 -> 0.40 -> 0.25 -> 0.25) or aggregating.
    trace = prepare_clinical_trace(df)
    fig = _phase_figure(trace, ref)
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
    assert policy_gap_ax.get_legend() is None
    assert dual_error_ax.get_legend() is None
    assert len(fig.legends) == 1


def test_pareto_plotting_and_monotonicity_with_infeasible_points(tmp_path):
    pareto_rows = [
        {"d1": 0.5, "d2": 1.0, "status": "infeasible"},
        {"d1": 0.5, "d2": 1.5, "status": "optimal", "reward": 0.80},
        {"d1": 0.7, "d2": 1.0, "status": "optimal", "reward": 0.82},
        {"d1": 0.7, "d2": 1.5, "status": "optimal", "reward": 0.86},
    ]
    baselines = [
        {"name": "Safe expert", "reward": 0.78, "cost1": 0.6, "cost2": 1.3},
    ]
    check_monotonicity(to_dataframe(pareto_rows))

    # Plot mixed feasible/infeasible and all-infeasible grids.
    (out_path,) = plot_pareto(pareto_rows, baselines, tmp_path / "mixed")
    assert out_path.is_file()

    all_infeasible = [
        {"d1": 0.5, "d2": 1.0, "status": "infeasible"},
        {"d1": 0.7, "d2": 1.5, "status": "infeasible"},
    ]
    check_monotonicity(to_dataframe(all_infeasible))
    (infeas_path,) = plot_pareto(all_infeasible, baselines, tmp_path / "infeas")
    assert infeas_path.is_file()

    # Decreasing reward on relaxation must raise ValueError.
    bad_rows = [
        {"d1": 0.5, "d2": 1.0, "status": "optimal", "reward": 0.85},
        {"d1": 0.7, "d2": 1.5, "status": "optimal", "reward": 0.80},
    ]
    with pytest.raises(ValueError, match="monotonicity"):
        check_monotonicity(to_dataframe(bad_rows))

    # Optimal -> infeasible on relaxation must raise ValueError.
    bad_infeas = [
        {"d1": 0.5, "d2": 1.0, "status": "optimal", "reward": 0.85},
        {"d1": 0.7, "d2": 1.5, "status": "infeasible"},
    ]
    with pytest.raises(ValueError, match="monotonicity"):
        check_monotonicity(to_dataframe(bad_infeas))


def test_exp_benchmark_and_frontier_plots_from_legacy_csvs(tmp_path):
    # EXP benchmark with LP iterates and empty EXP iterates (infeasible EXP case).
    lp_rows = [
        row
        for row in _sample_trace_rows()
        if row["method"] == "NPG-PD" and row["variant"] == "last"
    ]
    exp_trace_path = tmp_path / "exp_trace.csv"
    _write_legacy_dict_csv(exp_trace_path, lp_rows, TRACE_COLUMNS)
    refs = {
        "LP": {"status": "optimal", "prices": [0.22, 0.14]},
        "EXP": {"status": "infeasible", "prices": None},
    }
    exp_df = read_csv(exp_trace_path)
    out_paths = plot_exp_benchmark(exp_df, refs, tmp_path / "exp_figs")
    assert len(out_paths) == 3
    assert all(p.is_file() for p in out_paths)

    mult_fig = _render_exp_benchmark_figure(
        _EXP_PANEL_SPECS[2], _prepare_exp_trace(exp_df), refs
    )
    assert all(ax.get_legend() is None for ax in mult_fig.axes)
    assert len(mult_fig.legends) == 1
    mult_labels = [t.get_text() for t in mult_fig.legends[0].get_texts()]
    assert "NPG-PD" in mult_labels
    assert "Reference price" in mult_labels

    # Frontier + state_profiles with legacy empty kl_budget cells on baseline rows.
    frontier_rows = [
        {"kl_budget": 0.0, "status": "infeasible"},
        {"kl_budget": 1.0, "status": "optimal", "trajectory_kl": 1.0, "reward": 0.82},
        {"kl_budget": 4.0, "status": "optimal", "trajectory_kl": 3.5, "reward": 0.86},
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
            "kl_budget": 4.0,
            "state": 0,
            "action": 0,
            "probability": 0.15,
        },
        {
            "source": "frontier",
            "kl_budget": 4.0,
            "state": 0,
            "action": 3,
            "probability": 0.85,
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
        "safe_doctor": {"trajectory_kl": 0.0, "reward": 0.78},
        "clinical_lp": {"trajectory_kl": 4.0, "reward": 0.87},
        "knee_refined": {"kl_budget": 1.0, "trajectory_kl": 1.0},
    }
    f_df = read_csv(f_path)
    p_df = read_csv(p_path)
    frontier_fig_path, actions_fig_path = plot_kl_frontier(
        f_df, p_df, summary, tmp_path / "kl_figs"
    )
    assert frontier_fig_path.is_file()
    assert actions_fig_path.is_file()

    actions_fig = _state_actions_figure(
        _prepare_frontier_frame(f_df), _prepare_profiles_frame(p_df), summary
    )
    assert all(ax.get_legend() is None for ax in actions_fig.axes)
    assert len(actions_fig.legends) == 1
    assert [t.get_text() for t in actions_fig.legends[0].get_texts()] == [
        "Safe clinician",
        "KL-constrained policy",
        "Clinical LP",
    ]
