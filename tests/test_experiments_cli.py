"""End-to-end CLI smoke tests for unified `python -m experiments` subcommands."""

import os

import numpy as np
import pandas as pd
import pytest

from typer.testing import CliRunner

from experiments import clinical, pareto
from experiments.__main__ import app
from experiments.common import read_json, read_trace
from icu_sepsis_cmdp.solvers import TRACE_COLUMNS


@pytest.fixture
def data_dir(make_loader_dir):
    root, tx = make_loader_dir(second_state_probabilities=(0.4, 0.2, 0.4))
    (root / "extras/admissibleActions.txt").write_text(
        "3 3 1 1 1\n0 3 15\n0 3 15\n0\n0\n0\n"
    )
    expert = np.zeros((5, 25))
    expert[0, [0, 3, 15]] = [0.3, 0.2, 0.5]
    expert[1, [0, 3, 15]] = [0.4, 0.2, 0.4]
    # Action 0: low survival, zero dose, exits directly (zero SOFA).
    # Action 3: high survival, high VP dose, exits directly.
    # Action 15: medium survival, visits high-SOFA state 1 with probability 0.6.
    tx[:] = 0.0
    tx[:2, :, 2] = 1.0
    tx[:2, 0, [2, 3]] = [0.6, 0.4]
    tx[:2, 3, [2, 3]] = [0.05, 0.95]
    tx[0, 15, [1, 2, 3]] = [0.6, 0.0, 0.4]
    tx[1, 15, [2, 3]] = [0.3, 0.7]
    tx[2:, :, 4] = 1.0
    np.savetxt(root / "expertPolicy.csv", expert, delimiter=",")
    np.savetxt(root / "transitionFunction.csv", tx.reshape(-1, 5), delimiter=",")
    np.savetxt(root / "extras/sofaScores.csv", [[5, 12, 0, 0, 0]], delimiter=",")
    return root


def _run(command, data_dir, out_dir, *args):
    result = CliRunner().invoke(
        app,
        ["--data-dir", str(data_dir), command, "--out-dir", str(out_dir), *args],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output


def _check_redraw(command, out_dir, *filenames):
    for filename in filenames:
        (out_dir / filename).unlink()
    _run(command, out_dir / "absent", out_dir, "--plot-only")
    for filename in filenames:
        assert (out_dir / filename).stat().st_size > 0


def test_audit_cli(data_dir, tmp_path):
    _run("audit", data_dir, tmp_path)
    report = read_json(tmp_path / "audit.json")
    assert report["safe_pairs"] == 6
    assert report["config"]["data_dir"] == str(data_dir)
    assert report["config"]["out_dir"] == str(tmp_path)
    assert (tmp_path / "baselines.csv").is_file()
    assert (tmp_path / "budget_probe.csv").is_file()


def test_sensitivity_cli(data_dir, tmp_path):
    _run("sensitivity", data_dir, tmp_path)
    assert len(pd.read_csv(tmp_path / "sensitivity.csv")) == 11
    assert (tmp_path / "state_profiles.csv").is_file()
    assert (tmp_path / "sensitivity_config.json").is_file()


def test_reference_cli(data_dir, tmp_path):
    _run("reference", data_dir, tmp_path, "--kl-budget", "0.05")
    assert read_json(tmp_path / "exp_reference.json")["exp"]["status"] == "optimal"
    assert (tmp_path / "exp_reference.npz").is_file()


def test_clinical_cli(data_dir, tmp_path):
    _run(
        "clinical",
        data_dir,
        tmp_path,
        "--iterations",
        "10",
        "--admm-iterations",
        "20",
        "--log-every",
        "5",
        "--admm-log-every",
        "10",
        "--repeats",
        "2",
    )
    trace = read_trace(tmp_path / "trace.csv")
    assert tuple(trace.columns) == TRACE_COLUMNS
    audit = read_json(tmp_path / "benchmark.json")
    for method, data in audit["methods"].items():
        last = trace.loc[(trace.method == method) & (trace.variant == "last")].iloc[-1]
        runs = pd.DataFrame(data["runs"])
        for phase in ("init_s", "core_s", "diagnostic_s"):
            assert last[phase] == pytest.approx(runs[phase].median())
    _check_redraw(
        "clinical",
        tmp_path,
        "convergence.png",
        "budget_deviations.png",
        "dual_phase.png",
        "duality_gap.png",
    )


def test_clinical_penalty_scan(data_dir, tmp_path):
    _run(
        "clinical", data_dir, tmp_path, "--admm-iterations", "15", "--admm-penalty-scan"
    )
    assert len(pd.read_csv(tmp_path / "admm_penalty_probe.csv")) == 6


def test_trajectory_cli(data_dir, tmp_path):
    _run(
        "trajectory",
        data_dir,
        tmp_path,
        "--kl-budget",
        "0.05",
        "--iterations",
        "10",
        "--admm-iterations",
        "20",
        "--log-every",
        "5",
    )
    trace = read_trace(tmp_path / "trace.csv")
    np.testing.assert_allclose(
        trace[["init_s", "core_s", "diagnostic_s"]].sum(axis=1),
        trace.elapsed_s,
        atol=1e-12,
    )
    _check_redraw(
        "trajectory",
        tmp_path,
        "duality_gap.png",
        "budget_deviations.png",
        "multipliers.png",
    )


def test_frontier_cli(data_dir, tmp_path):
    _run(
        "frontier",
        data_dir,
        tmp_path,
        "--radii",
        "0",
        "--radii",
        "0.03",
        "--radii",
        "1",
        "--target-a",
        "0",
        "3",
        "--target-b",
        "1",
        "15",
    )
    summary = read_json(tmp_path / "summary.json")
    assert summary["initial_radii"] == [0.0, 0.03, 1.0]
    assert summary["config"]["radii"] == summary["initial_radii"]
    assert summary["config"]["targets"] == [[0, 3], [1, 15]]
    assert summary["min_feasible_kl"]["status"] == "optimal"
    assert summary["saturation_kl"]["status"] == "optimal"
    assert (
        summary["min_feasible_kl"]["trajectory_kl"]
        <= summary["saturation_kl"]["trajectory_kl"] + 1e-8
    )
    assert (
        summary["saturation_kl"]["trajectory_kl"]
        <= summary["clinical_lp"]["trajectory_kl"] + 1e-8
    )
    assert (tmp_path / "local_caps.csv").is_file()
    assert (tmp_path / "kl_radii.npz").is_file()
    _check_redraw("frontier", tmp_path, "frontier.png", "state_actions.png")


def test_pareto_parallel_matches_serial_and_limits_blas_threads(
    data_dir, tmp_path, monkeypatch
):
    serial_out, parallel_out = tmp_path / "serial", tmp_path / "parallel"
    _run("pareto", data_dir, serial_out, "--jobs", "1")
    serial = pd.read_csv(serial_out / "pareto.csv")
    assert len(serial) == 49
    _check_redraw("pareto", serial_out, "pareto.png")

    thread_vars = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    for key in thread_vars:
        monkeypatch.setenv(key, "8")
    parent_pid = os.getpid()
    solve_point = pareto._solve_point

    def checked_solve_point(model, point):
        assert os.getpid() != parent_pid
        for key in thread_vars:
            assert os.environ.get(key) == "1", key
        return solve_point(model, point)

    monkeypatch.setattr(pareto, "_solve_point", checked_solve_point)
    _run("pareto", data_dir, parallel_out, "--jobs", "2")
    pd.testing.assert_frame_equal(serial, pd.read_csv(parallel_out / "pareto.csv"))


@pytest.mark.parametrize(
    "argv",
    [
        ["clinical", "--iterations", "0"],
        ["audit", "--budget-factor", "-0.2"],
        ["--gamma", "0.9", "reference"],
        ["reference", "--kl-budget", "nan"],
        ["frontier", "--target-a", "0"],
        ["frontier", "--radii", "-0.1"],
        ["pareto", "--jobs", "0"],
    ],
)
def test_cli_rejects_invalid_arguments(argv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 2, result.output


def test_stability_cli(data_dir, tmp_path):
    _run(
        "stability",
        data_dir,
        tmp_path,
        "--kl-budget",
        "0.05",
        "--iterations",
        "4",
        "--log-every",
        "2",
    )
    rows = read_trace(tmp_path / "trace.csv")
    assert tuple(rows.columns) == TRACE_COLUMNS
    tail = pd.read_csv(tmp_path / "tail.csv")
    assert set(tail.family) == {
        "lp",
        "entropy",
        "annealed",
        "exact_kl",
        "fixed_kl",
        "exp",
    }
    diag = pd.read_csv(tmp_path / "mechanisms.csv")
    assert len(diag) == len(tail) * 3
    spectrum = pd.read_csv(tmp_path / "spectrum.csv")
    assert set(spectrum.loc[spectrum.family == "annealed", "frozen_step"]) == {0, 2, 3}
    _check_redraw("stability", tmp_path, "spectrum.png")


def test_matched_clinical_cli(data_dir, tmp_path):
    args = ("--evaluation-budget", "201", "--log-every", "10", "--repeats", "1")
    _run("clinical", data_dir, tmp_path, *args)
    out = tmp_path / "equal_evaluations"
    summary = pd.read_csv(out / "summary.csv").set_index("method")
    trace = read_trace(out / "trace.csv")
    ref = read_json(out / "benchmark.json")["reference"]
    assert tuple(trace.columns) == TRACE_COLUMNS
    assert set(summary.index) == {
        "PD-PG",
        "NPG-PD",
        "NPG-PD normalized",
        "ALM-NPG",
        "ALM-NPG normalized",
        "Optimistic NPG-PD",
        "Optimistic NPG-PD normalized",
        "Fixed entropy NPG",
        "Annealed entropy NPG",
    }
    for method, rows in trace.groupby("method"):
        last = rows[rows.variant == "last"]
        assert last.evaluations.tolist() == list(range(1, 202, 10))
        final = last.iloc[-1]
        record = summary.loc[method]
        assert record.tail_checkpoints == 3
        np.testing.assert_allclose(
            [record.ptp1, record.ptp2],
            np.ptp(last[["violation1", "violation2"]].tail(3).to_numpy(), axis=0),
            atol=1e-15,
        )
        assert record.feasible == (max(final.violation1, final.violation2) <= 1e-8)
        assert record.price_distance == pytest.approx(
            np.hypot(final.lambda1 - ref["lambda1"], final.lambda2 - ref["lambda2"])
        )
        feasible = rows[rows.feasible]
        if feasible.empty:
            assert pd.isna(record.best_duality_gap)
        else:
            best = feasible.loc[feasible.reward.idxmax()]
            assert record.best_variant == best.variant
            assert record.best_evaluations == best.evaluations
            assert record.best_duality_gap == pytest.approx(
                best.dual_value - best.reward
            )
    assert summary.loc["Optimistic NPG-PD", "iteration"] == 100
    assert summary.loc["ALM-NPG", "iteration"] == 40
    assert summary.loc["PD-PG", "iteration"] == 200
    _check_redraw("clinical", out, "dual_phase.png")
    assert not (out / "convergence.png").exists()


@pytest.mark.parametrize("budget,interval", [("20", "10"), ("21", "5")])
def test_matched_clinical_rejects_incomplete_steps(tmp_path, budget, interval):
    result = CliRunner().invoke(
        app,
        [
            "--data-dir",
            str(tmp_path),
            "clinical",
            "--out-dir",
            str(tmp_path),
            "--evaluation-budget",
            budget,
            "--log-every",
            interval,
        ],
    )
    assert result.exit_code == 2, result.output


def test_matched_methods_count_actual_evaluations(sequential_model, monkeypatch):
    from unittest.mock import Mock

    from icu_sepsis_cmdp.core import evaluation

    # Count one joint value/occupancy solve per exact policy evaluation.
    counter = Mock(wraps=evaluation._solve_bellman_system)
    monkeypatch.setattr(evaluation, "_solve_bellman_system", counter)
    for name, solve, params in clinical.evaluation_methods(31, 12, inner_steps=3):
        counter.reset_mock()
        result = solve(sequential_model, [0.4, 0.5], **params)
        assert counter.call_count == result.trace[-1].evaluations == 31, name
        assert [point.evaluations for point in result.trace] == [1, 13, 25, 31]


def test_exp_race_uses_common_acceptance_and_redraws(data_dir, tmp_path):
    _run(
        "exp-race",
        data_dir,
        tmp_path,
        "--radii",
        "0.1",
        "--radii",
        "1.0",
        "--iterations",
        "2",
        "--admm-iterations",
        "2",
        "--log-every",
        "1",
    )
    report = pd.read_csv(tmp_path / "summary.csv")
    assert len(report) == 10
    expected = (report.max_excess <= 1e-8) & (report.duality_gap.abs() <= 1e-8)
    assert (report.accepted == expected).all()
    for r in (0.1, 1.0):
        trace = read_trace(tmp_path / f"radius_{r}" / "trace.csv")
        assert tuple(trace.columns) == TRACE_COLUMNS
        assert set(trace.method) == {"Clarabel", "L-BFGS-B", "Newton", "NPG-PD", "ADMM"}
    _check_redraw("exp-race", tmp_path, "exp_race.png")
