"""Unified CLI entry point for all CMDP-Dual-Opt experiments."""

import argparse
from collections.abc import Sequence

from . import COMMANDS
from .common import add_model_arguments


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


if __name__ == "__main__":
    main()
