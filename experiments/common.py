"""Shared Typer CLI options, validators, metadata builders, and artifact I/O."""

import json
import platform
from collections.abc import Callable, Hashable, Mapping, Sequence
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
    TRACE_COLUMNS,
    Checkpoint,
    PolicySolution,
    SolverResult,
    certify_trace,
    verify_checkpoint_policy,
)

type TableInput = pd.DataFrame | Sequence[Mapping[str, Any]]

TRACE_DTYPES: dict[Hashable, str] = {column: "float64" for column in TRACE_COLUMNS}
TRACE_DTYPES.update(
    problem="string",
    method="string",
    variant="string",
    iteration="int64",
    updates="int64",
    evaluations="int64",
    feasible="bool",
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
    return load_model(
        opts.data_dir,
        gamma=opts.gamma,
        tau_hard=opts.tau_hard,
        tau_sofa=opts.tau_sofa,
        w_vp=opts.w_vp,
        w_iv=opts.w_iv,
        with_audit=with_audit,
    )


def run_config(
    opts: ModelOptions, *, with_clarabel: bool = False, **extra: Any
) -> dict[str, Any]:
    """Serialize CLI options and runtime library versions for reproducibility."""
    options = asdict(opts) | extra
    serialized = {k: str(v) if isinstance(v, Path) else v for k, v in options.items()}
    metadata: dict[str, Any] = {
        **serialized,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "joblib": package_version("joblib"),
        "random_seed": None,  # The tabular solvers are deterministic.
        "cvxpy": package_version("cvxpy"),
    }
    if with_clarabel:
        metadata["clarabel"] = package_version("clarabel")
    return metadata


def write_csv(path: Path, rows: TableInput) -> None:
    """Write a DataFrame or row mappings to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def trace_frame(rows: TableInput) -> pd.DataFrame:
    """Build the typed checkpoint table, with NaN for inapplicable metrics."""
    frame = pd.DataFrame(rows)
    extra = frame.columns.difference(TRACE_COLUMNS)
    if len(extra):
        raise ValueError(f"Unexpected trace columns: {extra.tolist()}")
    frame = frame.reindex(columns=list(TRACE_COLUMNS))
    frame["feasible"] = frame["feasible"].astype("boolean").to_numpy(dtype=bool)
    return frame.astype(TRACE_DTYPES)


def write_trace(path: Path, rows: TableInput) -> None:
    """Write unified 32-column LP/EXP checkpoint trace rows to CSV."""
    write_csv(path, trace_frame(rows))


def read_trace(path: Path) -> pd.DataFrame:
    """Read a current checkpoint CSV with the same dtypes as the in-memory trace."""
    frame = pd.read_csv(path, dtype=TRACE_DTYPES)
    if tuple(frame.columns) != TRACE_COLUMNS:
        raise ValueError(f"{path} does not have the current checkpoint columns")
    return frame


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


def run_benchmark_method(
    model: Model,
    limits: np.ndarray,
    problem: str,
    name: str,
    solver: Callable[..., SolverResult],
    params: dict[str, Any],
    optimum: float,
    *,
    clinical_reference: PolicySolution | None = None,
) -> tuple[SolverResult, list[dict[str, Any]], list[dict[str, Any]]]:
    """Solve, certify each price vector and independently evaluate saved policies."""
    result = solver(model, limits[:2], **params)
    snapshots = []

    def record(point: Checkpoint, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            variant = row["variant"]
            if variant in point.solutions:
                policy = point.solutions[variant].policy
                evaluated = verify_checkpoint_policy(
                    model, policy, row, problem=problem
                )
                metrics = {}
                if clinical_reference is not None:
                    metrics = lp_policy_metrics(
                        model, policy, evaluated, clinical_reference, limits
                    )
                    metrics.update(
                        status=result.status,
                        duality_gap=row["dual_value"] - metrics["reward"],
                    )
                snapshots.append((row, metrics))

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
    # Timing is finalized after the snapshot diagnostics for each checkpoint.
    return result, rows, [row | metrics for row, metrics in snapshots]


def write_benchmark(
    out: Path,
    trace: pd.DataFrame,
    report: Mapping[str, Any],
    policies: Mapping[str, Any],
) -> None:
    """Save the trace, run metadata and final policies for either benchmark."""
    write_csv(out / "trace.csv", trace)
    write_json(out / "benchmark.json", report)
    np.savez_compressed(out / "policies.npz", **policies)  # pyright: ignore[reportArgumentType]
