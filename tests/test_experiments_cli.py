"""End-to-end CLI smoke tests for unified `python -m experiments` subcommands."""

import os

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
import pytest

from experiments import audit, main, read_csv, read_json, run_standalone, trajectory
from icu_sepsis_cmdp.solvers import TRACE_COLUMNS


def _worker_blas_env(_index: int) -> dict[str, str | None]:
    return {
        key: os.getenv(key)
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    }


def _prepare_nontrivial_fixture(make_loader_dir):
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


def test_audit_sensitivity_pareto_and_reference_cli(make_loader_dir, tmp_path):
    root = _prepare_nontrivial_fixture(make_loader_dir)

    audit_out = tmp_path / "audit"
    main(["audit", "--data-dir", str(root), "--out-dir", str(audit_out)])
    assert (audit_out / "baselines.csv").is_file()
    assert (audit_out / "budget_probe.csv").is_file()
    assert read_json(audit_out / "audit.json")["safe_pairs"] == 6

    sens_out = tmp_path / "sens"
    main(["sensitivity", "--data-dir", str(root), "--out-dir", str(sens_out)])
    assert len(read_csv(sens_out / "sensitivity.csv")) == 11
    assert (sens_out / "state_profiles.csv").is_file()
    assert (sens_out / "sensitivity_config.json").is_file()

    pareto_out = tmp_path / "pareto"
    main(
        ["pareto", "--data-dir", str(root), "--out-dir", str(pareto_out), "--jobs", "1"]
    )
    assert len(read_csv(pareto_out / "pareto.csv")) == 49
    assert (pareto_out / "pareto.png").is_file()
    (pareto_out / "pareto.png").unlink()
    main(["pareto", "--out-dir", str(pareto_out), "--plot-only"])
    assert (pareto_out / "pareto.png").is_file()

    ref_out = tmp_path / "ref"
    main(
        [
            "reference",
            "--data-dir",
            str(root),
            "--out-dir",
            str(ref_out),
            "--kl-budget",
            "0.05",
        ]
    )
    report = read_json(ref_out / "exp_reference.json")
    assert report["exp"]["status"] == "optimal"
    assert (ref_out / "exp_reference.npz").is_file()


def test_clinical_trajectory_and_frontier_cli_with_plot_only(make_loader_dir, tmp_path):
    root = _prepare_nontrivial_fixture(make_loader_dir)

    clin_out = tmp_path / "clinical"
    main(
        [
            "clinical",
            "--data-dir",
            str(root),
            "--out-dir",
            str(clin_out),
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
        ]
    )
    trace_df = read_csv(clin_out / "trace.csv")
    assert isinstance(trace_df, pd.DataFrame)
    assert tuple(trace_df.columns) == TRACE_COLUMNS
    for fig in (
        "convergence.png",
        "budget_deviations.png",
        "dual_phase.png",
        "duality_gap.png",
    ):
        assert (clin_out / fig).is_file()
        (clin_out / fig).unlink()
    main(["clinical", "--out-dir", str(clin_out), "--plot-only"])
    assert (clin_out / "duality_gap.png").is_file()

    probe_out = tmp_path / "probe"
    main(
        [
            "clinical",
            "--data-dir",
            str(root),
            "--out-dir",
            str(probe_out),
            "--admm-iterations",
            "15",
            "--admm-penalty-scan",
        ]
    )
    assert len(read_csv(probe_out / "admm_penalty_probe.csv")) == 6

    traj_out = tmp_path / "trajectory"
    main(
        [
            "trajectory",
            "--data-dir",
            str(root),
            "--out-dir",
            str(traj_out),
            "--kl-budget",
            "0.05",
            "--iterations",
            "10",
            "--admm-iterations",
            "20",
            "--log-every",
            "5",
        ]
    )
    for fig in ("duality_gap.png", "budget_deviations.png", "multipliers.png"):
        assert (traj_out / fig).is_file()
        (traj_out / fig).unlink()
    main(["trajectory", "--out-dir", str(traj_out), "--plot-only"])
    assert (traj_out / "multipliers.png").is_file()

    front_out = tmp_path / "frontier"
    main(
        [
            "frontier",
            "--data-dir",
            str(root),
            "--out-dir",
            str(front_out),
            "--radii",
            "0",
            "0.03",
            "0.08",
            "1",
            "--target",
            "0",
            "3",
            "--target",
            "1",
            "15",
        ]
    )
    assert (front_out / "local_caps.csv").is_file()
    for fig in ("frontier.png", "state_actions.png"):
        assert (front_out / fig).is_file()
        (front_out / fig).unlink()
    main(["frontier", "--out-dir", str(front_out), "--plot-only"])
    assert (front_out / "state_actions.png").is_file()


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["clinical", "--iterations", "0"],
        ["audit", "--budget-factor", "-0.2"],
        ["reference", "--gamma", "0.9"],
        ["frontier", "--target", "0", "3"],
        ["frontier", "--target", "0"],
        ["frontier", "--target", "0", "3", "1", "15"],
        [
            "frontier",
            "--target",
            "0",
            "--target",
            "3",
            "--target",
            "1",
            "--target",
            "15",
        ],
        ["frontier", "--radii", "0", "-0.1"],
        ["pareto", "--jobs", "0"],
        ["reference", "--kl-budget", "nan"],
        ["reference", "--kl-budget", "inf"],
    ],
)
def test_cli_rejects_invalid_arguments(bad_argv):
    with pytest.raises(SystemExit):
        main(bad_argv)


def test_pareto_joblib_parallel_matches_serial_and_limits_blas_threads(
    make_loader_dir, tmp_path, monkeypatch
):
    root = _prepare_nontrivial_fixture(make_loader_dir)
    serial_out = tmp_path / "pareto_j1"
    parallel_out = tmp_path / "pareto_j2"

    main(
        [
            "pareto",
            "--data-dir",
            str(root),
            "--out-dir",
            str(serial_out),
            "--jobs",
            "1",
        ]
    )
    main(
        [
            "pareto",
            "--data-dir",
            str(root),
            "--out-dir",
            str(parallel_out),
            "--jobs",
            "2",
        ]
    )
    pd.testing.assert_frame_equal(
        read_csv(serial_out / "pareto.csv"),
        read_csv(parallel_out / "pareto.csv"),
    )

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setenv("MKL_NUM_THREADS", "8")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        worker_envs = list(
            Parallel(n_jobs=2)(delayed(_worker_blas_env)(i) for i in range(4))
        )
    for env in worker_envs:
        assert env == {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }


def test_standalone_entrypoints_help_and_repeated_radii_flags(
    make_loader_dir, tmp_path, capsys
):
    root = _prepare_nontrivial_fixture(make_loader_dir)

    with pytest.raises(SystemExit) as top_help:
        main(["--help"])
    assert top_help.value.code == 0
    help_out = capsys.readouterr().out
    assert "frontier" in help_out
    assert "--install-completion" not in help_out

    with pytest.raises(SystemExit) as traj_help:
        run_standalone(
            trajectory.run,
            ["--help"],
            default_out_dir=trajectory.DEFAULT_OUT_DIR,
        )
    assert traj_help.value.code == 0
    assert "trajectory_benchmark" in capsys.readouterr().out

    standalone_out = tmp_path / "standalone_audit"
    run_standalone(
        audit.run,
        ["--data-dir", str(root), "--out-dir", str(standalone_out)],
    )
    assert read_json(standalone_out / "audit.json")["safe_pairs"] == 6

    front_out = tmp_path / "frontier_repeated"
    main(
        [
            "frontier",
            "--data-dir",
            str(root),
            "--out-dir",
            str(front_out),
            "--radii",
            "0",
            "--radii",
            "0.05",
            "--radii",
            "1",
            "--target",
            "0",
            "3",
            "--target",
            "1",
            "15",
        ]
    )
    summary = read_json(front_out / "summary.json")
    assert summary["initial_radii"] == [0.0, 0.05, 1.0]
    assert summary["config"]["targets"] == [[0, 3], [1, 15]]
