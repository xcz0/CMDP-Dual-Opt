"""Shared CLI options, argument validators, metadata builders, and artifact I/O."""

import argparse
import csv
import json
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from icu_sepsis_cmdp.data import LoadedSepsisModel, load_model
from icu_sepsis_cmdp.solvers import TRACE_COLUMNS


@dataclass(frozen=True)
class CommandSpec:
    """Declarative specification for one reproducible experiment subcommand."""

    name: str
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace, argparse.ArgumentParser], None]
    default_out_dir: Path = Path("results")


def positive_int(raw: str) -> int:
    """Parse a strictly positive integer CLI argument."""
    try:
        value = int(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def nonnegative_float(raw: str) -> float:
    """Parse a finite nonnegative floating-point CLI argument."""
    try:
        value = float(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not np.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return value


def require_undiscounted(
    args: argparse.Namespace, cli: argparse.ArgumentParser
) -> None:
    """Enforce gamma=1 for undiscounted trajectory-KL experiments."""
    if args.gamma != 1:
        cli.error("trajectory KL requires --gamma 1")


def add_model_arguments(
    cli: argparse.ArgumentParser, *, out_dir: Path = Path("results")
) -> None:
    """Attach shared data/output paths and tabular model hyperparameters."""
    cli.add_argument("--data-dir", type=Path, default=Path("data"))
    cli.add_argument("--out-dir", type=Path, default=out_dir)
    cli.add_argument("--gamma", type=float, default=1.0)
    cli.add_argument("--tau-hard", type=float, default=0.01)
    cli.add_argument("--tau-sofa", type=float, default=10.0)
    cli.add_argument("--w-vp", type=nonnegative_float, default=1.0)
    cli.add_argument("--w-iv", type=nonnegative_float, default=0.5)


def add_budget_factor(cli: argparse.ArgumentParser, default: float = 0.9) -> None:
    """Attach the relative safe-clinician clinical budget scale argument."""
    cli.add_argument("--budget-factor", type=nonnegative_float, default=default)


def read_model(args: argparse.Namespace) -> LoadedSepsisModel:
    """Load the validated ICU-Sepsis model configured by parsed CLI arguments."""
    return load_model(
        args.data_dir,
        gamma=args.gamma,
        tau_hard=args.tau_hard,
        tau_sofa=args.tau_sofa,
        w_vp=args.w_vp,
        w_iv=args.w_iv,
    )


def run_config(
    args: argparse.Namespace, *, with_clarabel: bool = False, **extra: Any
) -> dict[str, Any]:
    """Serialize CLI options and runtime library versions for reproducibility."""
    serialized = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "command"
    }
    metadata: dict[str, Any] = {
        **serialized,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    if with_clarabel:
        metadata["clarabel"] = package_version("clarabel")
    metadata.update(extra)
    return metadata


def build_standalone_parser(spec: CommandSpec) -> argparse.ArgumentParser:
    """Construct a standalone ArgumentParser for direct `python -m experiments.<mod>`."""
    cli = argparse.ArgumentParser(description=spec.help)
    add_model_arguments(cli, out_dir=spec.default_out_dir)
    spec.add_arguments(cli)
    return cli


def run_standalone(spec: CommandSpec, argv: Sequence[str] | None = None) -> None:
    """Parse arguments and execute a single experiment specification."""
    cli = build_standalone_parser(spec)
    args = cli.parse_args(argv)
    spec.run(args, cli)


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    columns: Sequence[str] | None = None,
) -> None:
    """Write dictionary rows to a UTF-8 CSV file, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        list(dict.fromkeys(k for row in rows for k in row))
        if columns is None
        else list(columns)
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_trace(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write unified 32-column LP/EXP checkpoint trace rows to CSV."""
    write_csv(path, rows, columns=TRACE_COLUMNS)


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV table into a list of string-keyed row dictionaries."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, data: Any) -> None:
    """Serialize experiment metadata and certificates to strict UTF-8 JSON."""

    def convert(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=convert)
        + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON report dictionary from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_npz(path: Path, arrays: Mapping[str, Any]) -> None:
    """Save compressed NumPy archive arrays, creating parent directories first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Archive keys are fixed experiment labels and never bind allow_pickle.
    np.savez_compressed(path, **arrays)  # pyright: ignore[reportArgumentType]
