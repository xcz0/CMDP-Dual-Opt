"""Smoke-test the experiment dispatcher and redraw from fresh artifacts."""

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from experiments.__main__ import app
from experiments.common import read_json


@pytest.fixture
def data_dir(make_loader_dir):
    root, tx = make_loader_dir()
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


def test_audit_sensitivity_and_reference(data_dir, tmp_path):
    for command in ("audit", "sensitivity", "reference"):
        _run(command, data_dir, tmp_path)
    assert read_json(tmp_path / "audit.json")["safe_pairs"] == 6
    assert not pd.read_csv(tmp_path / "sensitivity.csv").empty
    assert read_json(tmp_path / "exp_reference.json")["exp"]["status"] == "optimal"


@pytest.mark.parametrize(
    "command, options, figures",
    [
        (
            "clinical",
            "--iterations 10 --admm-iterations 20 --repeats 2",
            "convergence.png budget_deviations.png dual_phase.png duality_gap.png",
        ),
        (
            "clinical",
            "--evaluation-budget 21 --log-every 10 --repeats 1",
            "equal_evaluations/dual_phase.png",
        ),
        (
            "trajectory",
            "--iterations 10 --admm-iterations 20 --kl-budget 0.05",
            "multipliers.png budget_deviations.png duality_gap.png",
        ),
        (
            "trajectory",
            "--iterations 2 --admm-iterations 2 --budget-factor 1 --kl-budget 0",
            "multipliers.png budget_deviations.png duality_gap.png",
        ),
        (
            "frontier",
            "--radii 0.03 --target-a 0 3 --target-b 1 15",
            "frontier.png state_actions.png",
        ),
        ("pareto", "", "pareto.png"),
        ("stability", "--iterations 4 --log-every 2 --kl-budget 0.05", "spectrum.png"),
        ("exp-race", "--radii 0.1 --iterations 2 --admm-iterations 2", "exp_race.png"),
    ],
)
def test_experiment_and_redraw(data_dir, tmp_path, command, options, figures):
    args = options.split()
    _run(command, data_dir, tmp_path, *args)
    if command in {"clinical", "trajectory"}:
        out = (
            tmp_path / "equal_evaluations"
            if "--evaluation-budget" in args
            else tmp_path
        )
        trace_path = out / "trace.csv"
        trace = pd.read_csv(trace_path)
        assert not trace.duplicated(["problem", "method", "variant", "iteration"]).any()
        trace.iloc[:, ::-1].to_csv(trace_path, index=False)
        if "--repeats" in args and args[args.index("--repeats") + 1] == "2":
            report = read_json(out / "benchmark.json")
            for name, entry in report["methods"].items():
                clocks = pd.DataFrame(entry["runs"])
                assert len(clocks) == 2
                assert set(clocks) == {"init_s", "core_s", "diagnostic_s", "elapsed_s"}
                endpoint = trace.loc[trace.method == name].iloc[-1]
                for k, median in clocks.median().items():
                    assert entry["diagnostics"][k] == pytest.approx(median)
                    if k != "elapsed_s":
                        assert endpoint[k] == pytest.approx(median)
    if command == "exp-race":
        rows = pd.read_csv(tmp_path / "summary.csv")
        passed = (rows.max_excess <= 1e-8) & (rows.duality_gap.abs() <= 1e-8)
        assert len(rows) == 5 and rows.accepted.equals(passed)
    paths = [tmp_path / name for name in figures.split()]
    for path in paths:
        assert path.stat().st_size > 0
        path.unlink()
    _run(command, tmp_path / "absent", tmp_path, *args, "--plot-only")
    assert all(path.stat().st_size > 0 for path in paths)
