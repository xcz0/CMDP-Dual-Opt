"""Functional checks for current experiment tables and figures."""

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

from experiments.common import read_csv, read_trace, trace_frame, write_csv, write_trace
from experiments.pareto import check_monotonicity
from icu_sepsis_cmdp.plotting import (
    plot_benchmark,
    plot_exp_race,
    plot_pareto,
    prepare_clinical_trace,
    prepare_exp_trace,
    prepare_frontier_frame,
    prepare_pareto_table,
)
from icu_sepsis_cmdp.solvers import TRACE_COLUMNS


def test_trace_csv_roundtrip(tmp_path):
    path = tmp_path / "trace.csv"
    rows = [
        dict(
            problem="LP",
            method="NPG-PD",
            variant="last",
            iteration=0,
            updates=0,
            evaluations=1,
            feasible=True,
        ),
        dict(
            problem="EXP",
            method="ADMM",
            variant="last",
            iteration=1,
            updates=1,
            evaluations=2,
            feasible=False,
            tau=0.25,
        ),
    ]
    write_trace(path, rows)
    frame = read_trace(path)
    assert tuple(frame.columns) == TRACE_COLUMNS
    pd.testing.assert_frame_equal(frame, trace_frame(rows))
    assert frame["problem"].tolist() == ["LP", "EXP"]
    assert frame["feasible"].dtype == bool
    assert frame["feasible"].tolist() == [True, False]
    np.testing.assert_allclose(frame["tau"], [np.nan, 0.25])

    frame["feasible"] = ["True", "invalid"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        read_trace(path)

    with pytest.raises(ValueError, match="Unexpected trace columns"):
        write_trace(path, [{"unexpected": 1}])


def test_empty_csv_retains_header(tmp_path):
    path = tmp_path / "caps.csv"
    write_csv(path, pd.DataFrame(columns=["limited_states", "status"]))
    frame = read_csv(path)
    assert list(frame.columns) == ["limited_states", "status"]
    assert frame.empty


def test_benchmark_exports_gap_without_feasible_checkpoints(tmp_path):
    row = dict(
        method="NPG-PD",
        variant="last",
        iteration=5,
        updates=5,
        core_s=0.1,
        reward=0.8,
        violation1=0.1,
        violation2=0.2,
        feasible=False,
        lambda1=0.2,
        lambda2=0.1,
        duality_gap=0.08,
        dual_suboptimality=0.02,
    )
    outputs = plot_benchmark(
        pd.DataFrame([row]),
        {"reward": 0.86, "lambda1": 0.22, "lambda2": 0.14},
        tmp_path,
    )
    gap = tmp_path / "duality_gap.png"
    assert gap in outputs and gap.stat().st_size > 0


def _empty_baselines():
    return pd.DataFrame(columns=["name", "cost1", "cost2", "reward"])


def test_pareto_table_uses_percentage_survival():
    rows = [
        dict(d1=0.5, d2=1.5, status="infeasible"),
        dict(d1=0.7, d2=1.5, factor1=0.9, factor2=0.9, status="optimal", reward=0.869),
    ]
    table = prepare_pareto_table(pd.DataFrame(rows))
    assert list(table.index) == [1.5]
    assert list(table.columns) == [0.5, 0.7]
    np.testing.assert_allclose(table.to_numpy(dtype=float), [[np.nan, 86.9]])


def test_plotting_rejects_duplicate_run_rows(tmp_path):
    dup_trace = pd.DataFrame(
        [
            dict(problem="LP", method="NPG-PD", variant="last", iteration=0),
            dict(problem="LP", method="NPG-PD", variant="last", iteration=0),
        ]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_clinical_trace(dup_trace)
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_exp_trace(dup_trace)

    dup_pareto = pd.DataFrame(
        [
            dict(d1=0.5, d2=1.0, status="optimal", reward=0.8),
            dict(d1=0.5, d2=1.0, status="optimal", reward=0.82),
        ]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_pareto_table(dup_pareto)

    dup_race = pd.DataFrame(
        [
            dict(
                radius=1.0,
                method="Newton",
                first_core_s=0.4,
                duality_gap=1e-9,
                max_excess=0.0,
            ),
            dict(
                radius=1.0,
                method="Newton",
                first_core_s=0.5,
                duality_gap=1e-9,
                max_excess=0.0,
            ),
        ]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        plot_exp_race(dup_race, tmp_path)


def test_infeasible_pareto_grid_exports_both_formats_and_restores_rc(tmp_path):
    rows = [
        dict(
            d1=0.5, d2=1.0, factor1=0.6, factor2=0.6, status="infeasible", reward=np.nan
        ),
        dict(
            d1=0.7, d2=1.5, factor1=0.9, factor2=0.9, status="infeasible", reward=np.nan
        ),
    ]
    before = dict(mpl.rcParams)
    (png,) = plot_pareto(
        pd.DataFrame(rows), _empty_baselines(), tmp_path, formats=("png", "pdf")
    )
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert png.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    assert dict(mpl.rcParams) == before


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


def test_frontier_keeps_first_budget_on_lp_plateau():
    rows = [
        dict(kl_budget=0.0, status="infeasible"),
        dict(kl_budget=0.1, trajectory_kl=0.1, reward=0.794, status="optimal"),
        dict(kl_budget=2.0, trajectory_kl=0.8, reward=0.85, status="optimal"),
        dict(kl_budget=1.0, trajectory_kl=0.8, reward=0.85, status="optimal"),
    ]
    assert prepare_frontier_frame(pd.DataFrame(rows))["kl_budget"].tolist() == [
        0.1,
        1.0,
    ]
