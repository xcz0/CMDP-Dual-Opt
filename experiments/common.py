"""Shared Typer CLI options, validators, metadata builders, and artifact I/O."""

import json
import os
import platform
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import scipy
import typer

from icu_sepsis_cmdp.analysis import lp_policy_metrics
from icu_sepsis_cmdp.core import Model
from icu_sepsis_cmdp.data import LoadedSepsisModel, load_model
from icu_sepsis_cmdp.solvers import (
    Checkpoint,
    PolicySolution,
    SolverResult,
    certify_trace,
    verify_checkpoint_policy,
)


def finite_float(value: float) -> float:
    """Validate that a CLI floating-point option is finite."""
    if not np.isfinite(value):
        raise typer.BadParameter("must be finite")
    return float(value)


def nonnegative_float(value: float) -> float:
    """Validate that a CLI floating-point option is finite and nonnegative."""
    if not np.isfinite(value) or value < 0:
        raise typer.BadParameter("must be finite and nonnegative")
    return float(value)


def nonnegative_float_list(values: list[float] | None) -> list[float] | None:
    """Validate each occurrence of a repeated nonnegative option."""
    for value in values or ():
        nonnegative_float(value)
    return values


def require_undiscounted(gamma: float) -> None:
    """Enforce gamma=1 for undiscounted trajectory-KL experiments."""
    if gamma != 1:
        raise typer.BadParameter(
            "trajectory KL requires --gamma 1", param_hint="'--gamma'"
        )


PositiveIntOption = Annotated[int, typer.Option(min=1)]
FiniteFloatOption = Annotated[float, typer.Option(callback=finite_float)]
NonNegativeFloatOption = Annotated[float, typer.Option(callback=nonnegative_float)]
BudgetFactorOption = Annotated[
    float,
    typer.Option(
        callback=nonnegative_float,
        help="Clinical budget scale relative to the safe clinician.",
    ),
]
KlBudgetOption = Annotated[
    float,
    typer.Option(
        callback=nonnegative_float,
        help="Trajectory KL budget in nats per episode.",
    ),
]
PlotOnlyOption = Annotated[
    bool,
    typer.Option("--plot-only", help="Redraw figures from saved CSV/JSON outputs."),
]


@dataclass(frozen=True)
class ModelOptions:
    """Input directory and model parameters shared by all commands."""

    data_dir: Path
    gamma: float
    tau_hard: float
    tau_sofa: float
    w_vp: float
    w_iv: float


def read_model(opts: ModelOptions, *, with_audit: bool = False) -> LoadedSepsisModel:
    """Load the validated ICU-Sepsis model configured by parsed CLI options."""
    return load_model(**asdict(opts), with_audit=with_audit)


def run_config(opts: ModelOptions, **extra: Any) -> dict[str, Any]:
    """CLI inputs and runtime versions for reproducibility."""
    return {
        **asdict(opts),
        **extra,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "joblib": package_version("joblib"),
        "cvxpy": package_version("cvxpy"),
        "clarabel": package_version("clarabel"),
        "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS"),
    }


def write_json(path: Path, data: Any) -> None:
    """Serialize experiment metadata and certificates to strict UTF-8 JSON."""

    def convert(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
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


type Method = tuple[str, Callable[..., SolverResult], dict[str, Any]]


def run_benchmark_method(
    model: Model,
    limits: np.ndarray,
    problem: str,
    method: Method,
    optimum: float,
    *,
    clinical_reference: PolicySolution | None = None,
) -> tuple[SolverResult, list[dict[str, Any]], list[dict[str, Any]]]:
    """Solve, certify each price vector and independently evaluate saved policies."""
    name, solver, params = method
    result = solver(model, limits[:2], **params)
    snapshots = []

    def record(point: Checkpoint, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            variant = row["variant"]
            if variant not in point.solutions:
                continue
            policy = point.solutions[variant].policy
            evaluated = verify_checkpoint_policy(model, policy, row, problem=problem)
            if clinical_reference is not None:
                metrics = lp_policy_metrics(
                    model, policy, evaluated, clinical_reference, limits
                )
                metrics.update(
                    status=result.status,
                    duality_gap=row["dual_value"] - metrics["reward"],
                )
                snapshots.append(
                    dict(iteration=point.iteration, variant=variant, **metrics)
                )

    rows = certify_trace(
        model,
        result,
        problem=problem,
        method=name,
        limits=limits,
        optimum=optimum,
        on_checkpoint=record,
        include_diagnostic_time=True,
    )
    return result, rows, snapshots


def write_benchmark(
    out: Path,
    trace: pd.DataFrame,
    report: Mapping[str, Any],
    policies: Mapping[str, Any],
) -> None:
    """Save the trace, run metadata and final policies for either benchmark."""
    write_json(out / "benchmark.json", report)
    trace.to_csv(out / "trace.csv", index=False)
    np.savez_compressed(out / "policies.npz", **policies)  # pyright: ignore[reportArgumentType]
