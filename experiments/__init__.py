"""Reproducible CMDP dual-optimization experiments on tabular ICU-Sepsis."""

from collections.abc import Sequence
from pathlib import Path

from .common import (
    ModelOptions,
    TableInput,
    create_app,
    invoke_app,
    read_csv,
    read_json,
    read_model,
    register_command,
    require_undiscounted,
    run_config,
    run_standalone,
    to_dataframe,
    write_csv,
    write_json,
    write_npz,
    write_trace,
)
from . import (
    audit,
    clinical,
    exp_race,
    frontier,
    pareto,
    reference,
    sensitivity,
    stability,
    trajectory,
)

app = create_app(help=__doc__)
for _name, _module in (
    ("audit", audit),
    ("clinical", clinical),
    ("pareto", pareto),
    ("sensitivity", sensitivity),
    ("reference", reference),
    ("trajectory", trajectory),
    ("exp-race", exp_race),
    ("stability", stability),
    ("frontier", frontier),
):
    register_command(
        app,
        _module.run,
        name=_name,
        default_out_dir=getattr(_module, "DEFAULT_OUT_DIR", Path("results")),
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and run the selected experiment command."""
    invoke_app(app, argv, prog_name="python -m experiments")


__all__ = [
    "ModelOptions",
    "TableInput",
    "app",
    "audit",
    "clinical",
    "exp_race",
    "frontier",
    "main",
    "pareto",
    "read_csv",
    "read_json",
    "read_model",
    "reference",
    "require_undiscounted",
    "run_config",
    "run_standalone",
    "sensitivity",
    "stability",
    "to_dataframe",
    "trajectory",
    "write_csv",
    "write_json",
    "write_npz",
    "write_trace",
]
