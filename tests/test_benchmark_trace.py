"""Clinical benchmark command and migration of historical trace labels."""

import csv
import subprocess
import sys

from experiments.benchmark_trace import TRACE_COLUMNS, read_clinical_trace
from test_cmdp import write_loader_fixture


def test_clinical_command_records_outer_and_inner_steps(tmp_path):
    write_loader_fixture(tmp_path)
    out = tmp_path / "clinical"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.benchmark",
            "clinical",
            "--data-dir",
            str(tmp_path),
            "--out-dir",
            str(out),
            "--budget-factor",
            "1.1",
            "--iterations",
            "3",
            "--inner-steps",
            "3",
            "--admm-iterations",
            "2",
            "--log-every",
            "1",
            "--repeats",
            "1",
        ],
        check=True,
    )
    with (out / "trace.csv").open() as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == TRACE_COLUMNS
        rows = list(reader)
    assert {r["problem"] for r in rows} == {"LP"}
    assert all(r["trajectory_kl"] == "" for r in rows)
    assert {r["variant"] for r in rows if r["method"] == "NPG-PD"} == {
        "last",
        "avg",
        "tail",
    }
    last = next(r for r in rows if r["method"] == "ALM-NPG" and r["iteration"] == "1")
    assert last["updates"] == "3"


def test_read_legacy_clinical_trace(tmp_path):
    path = tmp_path / "trace.csv"
    path.write_text(
        "algorithm,iteration\nADMM,1\nNPG-PD normalized mean,0\nNPG-PD tail,2\n"
    )
    assert [(r["method"], r["variant"]) for r in read_clinical_trace(path)] == [
        ("ADMM", "last"),
        ("NPG-PD normalized", "avg"),
        ("NPG-PD", "tail"),
    ]
