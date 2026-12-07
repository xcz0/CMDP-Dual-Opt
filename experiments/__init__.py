"""Reproducible CMDP dual-optimization experiments on tabular ICU-Sepsis."""

import argparse
from collections.abc import Sequence

from .common import (
    CommandSpec,
    TableInput,
    add_budget_factor,
    add_model_arguments,
    build_standalone_parser,
    nonnegative_float,
    positive_int,
    read_csv,
    read_json,
    read_model,
    require_undiscounted,
    run_config,
    run_standalone,
    to_dataframe,
    write_csv,
    write_json,
    write_npz,
    write_trace,
)
from . import audit, clinical, frontier, pareto, reference, sensitivity, trajectory

COMMANDS: tuple[CommandSpec, ...] = (
    audit.SPEC,
    clinical.SPEC,
    pareto.SPEC,
    sensitivity.SPEC,
    reference.SPEC,
    trajectory.SPEC,
    frontier.SPEC,
)


def build_parser() -> tuple[
    argparse.ArgumentParser, dict[str, argparse.ArgumentParser]
]:
    """Build the top-level subcommand parser and per-command parser lookup."""
    parser = argparse.ArgumentParser(
        prog="python -m experiments",
        description=__doc__,
    )
    modes = parser.add_subparsers(dest="command", required=True)
    subparsers: dict[str, argparse.ArgumentParser] = {}
    for spec in COMMANDS:
        sub = modes.add_parser(spec.name, help=spec.help, description=spec.help)
        add_model_arguments(sub, out_dir=spec.default_out_dir)
        spec.add_arguments(sub)
        subparsers[spec.name] = sub
    return parser, subparsers


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and run the selected experiment command."""
    parser, subparsers = build_parser()
    args = parser.parse_args(argv)
    by_name = {spec.name: spec for spec in COMMANDS}
    by_name[args.command].run(args, subparsers[args.command])


__all__ = [
    "COMMANDS",
    "CommandSpec",
    "TableInput",
    "add_budget_factor",
    "add_model_arguments",
    "audit",
    "build_parser",
    "build_standalone_parser",
    "clinical",
    "frontier",
    "main",
    "nonnegative_float",
    "pareto",
    "positive_int",
    "read_csv",
    "read_json",
    "read_model",
    "reference",
    "require_undiscounted",
    "run_config",
    "run_standalone",
    "sensitivity",
    "to_dataframe",
    "trajectory",
    "write_csv",
    "write_json",
    "write_npz",
    "write_trace",
]
