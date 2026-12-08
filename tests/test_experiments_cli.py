"""End-to-end CLI smoke tests for unified `python -m experiments` subcommands."""

import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from experiments import clinical, main, pareto, read_csv, read_json, run_standalone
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
    main([command, "--data-dir", str(data_dir), "--out-dir", str(out_dir), *args])


def _check_redraw(command, out_dir, *filenames):
    for filename in filenames:
        (out_dir / filename).unlink()
    _run(command, out_dir / "absent", out_dir, "--plot-only")
    for filename in filenames:
        assert (out_dir / filename).stat().st_size > 0


def test_audit_cli(data_dir, tmp_path):
    _run("audit", data_dir, tmp_path)
    assert read_json(tmp_path / "audit.json")["safe_pairs"] == 6
    assert (tmp_path / "baselines.csv").is_file()
    assert (tmp_path / "budget_probe.csv").is_file()


def test_sensitivity_cli(data_dir, tmp_path):
    _run("sensitivity", data_dir, tmp_path)
    assert len(read_csv(tmp_path / "sensitivity.csv")) == 11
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
        "1",
    )
    assert tuple(read_csv(tmp_path / "trace.csv").columns) == TRACE_COLUMNS
    _check_redraw(
        "clinical",
        tmp_path,
        "convergence.png",
        "budget_deviations.png",
        "dual_phase.png",
        "duality_gap.png",
    )


def test_standalone_clinical_penalty_scan(data_dir, tmp_path):
    run_standalone(
        clinical.run,
        [
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(tmp_path),
            "--admm-iterations",
            "15",
            "--admm-penalty-scan",
        ],
    )
    assert len(read_csv(tmp_path / "admm_penalty_probe.csv")) == 6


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
        "0.03",
        "--radii",
        "1",
        "--target",
        "0",
        "3",
        "--target",
        "1",
        "15",
    )
    summary = read_json(tmp_path / "summary.json")
    assert summary["initial_radii"] == [0.0, 0.03, 1.0]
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
    serial = read_csv(serial_out / "pareto.csv")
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
    pd.testing.assert_frame_equal(serial, read_csv(parallel_out / "pareto.csv"))


@pytest.mark.parametrize(
    "argv",
    [
        ["clinical", "--iterations", "0"],
        ["audit", "--budget-factor", "-0.2"],
        ["reference", "--gamma", "0.9"],
        ["reference", "--kl-budget", "nan"],
        ["frontier", "--target", "0", "3"],
        ["frontier", "--target", "0"],
        ["frontier", "--radii", "0", "-0.1"],
        ["pareto", "--jobs", "0"],
        ["clinical", "--out-dir", "--plot-only"],
    ],
)
def test_cli_rejects_invalid_arguments(argv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2


def test_explicit_option_like_path():
    paths = []

    def capture(opts):
        paths.append(opts.out_dir)

    run_standalone(capture, ["--out-dir=--plot-only"])
    assert paths == [Path("--plot-only")]


def test_help_preserves_host_exception_hook(monkeypatch, capsys):
    def host_hook(exc_type, value, traceback):
        pytest.fail("The CLI invoked the host exception hook")

    monkeypatch.setattr(sys, "excepthook", host_hook)
    with pytest.raises(SystemExit) as help_exit:
        main(["frontier", "-h"])
    assert help_exit.value.code == 0
    assert "--radii" in capsys.readouterr().out
    assert sys.excepthook is host_hook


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
    rows = read_csv(tmp_path / "trace.csv")
    assert tuple(rows.columns) == TRACE_COLUMNS
    tail = read_csv(tmp_path / "tail.csv")
    assert set(tail.family) == {
        "lp",
        "entropy",
        "annealed",
        "exact_kl",
        "fixed_kl",
        "exp",
    }
    diag = read_csv(tmp_path / "mechanisms.csv")
    assert len(diag) == len(tail) * 3
    spectrum = read_csv(tmp_path / "spectrum.csv")
    assert set(spectrum.loc[spectrum.family == "annealed", "frozen_step"]) == {0, 2, 3}
    _check_redraw("stability", tmp_path, "spectrum.png")
