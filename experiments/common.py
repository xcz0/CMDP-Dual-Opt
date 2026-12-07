"""Shared Typer CLI options, validators, metadata builders, and artifact I/O."""

import inspect
import json
import platform
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Annotated, Any, get_type_hints

import numpy as np
import pandas as pd
import scipy
import typer
from typer.main import get_command

from icu_sepsis_cmdp.data import LoadedSepsisModel, load_model
from icu_sepsis_cmdp.solvers import TRACE_COLUMNS

type TableInput = pd.DataFrame | Sequence[Mapping[str, Any]]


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
    """Normalize an optional multi-value float option and enforce nonnegativity."""
    return [nonnegative_float(v) for v in values] if values else None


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


def _model_options_template(
    data_dir: Annotated[
        Path, typer.Option(help="ICU-Sepsis CSV tables directory.")
    ] = Path("data"),
    out_dir: Annotated[
        Path, typer.Option(help="Output directory for artifacts.")
    ] = Path("results"),
    gamma: FiniteFloatOption = 1.0,
    tau_hard: FiniteFloatOption = 0.01,
    tau_sofa: FiniteFloatOption = 10.0,
    w_vp: NonNegativeFloatOption = 1.0,
    w_iv: NonNegativeFloatOption = 0.5,
) -> None: ...


_MODEL_SIGNATURE = inspect.signature(_model_options_template)
_MODEL_HINTS = get_type_hints(_model_options_template, include_extras=True)
_MODEL_KEYS = tuple(_MODEL_SIGNATURE.parameters)


@dataclass(frozen=True)
class ModelOptions:
    """Shared CLI data/output paths and tabular ICU-Sepsis hyperparameters."""

    data_dir: Path = Path("data")
    out_dir: Path = Path("results")
    gamma: float = 1.0
    tau_hard: float = 0.01
    tau_sofa: float = 10.0
    w_vp: float = 1.0
    w_iv: float = 0.5
    params: Mapping[str, Any] = field(default_factory=dict)


def create_app(*, help: str | None = None) -> typer.Typer:
    """Construct a CLI with the shared help flags and experiment options."""
    return typer.Typer(
        help=help,
        context_settings={"help_option_names": ["-h", "--help"]},
        add_completion=False,
        pretty_exceptions_enable=False,
    )


def register_command(
    app: typer.Typer,
    fn: Callable[..., None],
    *,
    name: str | None = None,
    default_out_dir: Path = Path("results"),
) -> None:
    """Bind shared ModelOptions flags onto `fn` and register it on `app`."""
    cmd_sig = inspect.signature(fn)
    cmd_hints = get_type_hints(fn, include_extras=True)
    extra_names = tuple(cmd_sig.parameters)[1:]
    model_params = [
        param.replace(default=default_out_dir) if key == "out_dir" else param
        for key, param in _MODEL_SIGNATURE.parameters.items()
    ]

    def cli_entry(**kwargs: Any) -> None:
        opts = ModelOptions(
            **{key: kwargs[key] for key in _MODEL_KEYS},
            params=dict(kwargs),
        )
        fn(opts, **{key: kwargs[key] for key in extra_names})
        setattr(app, "_cmd_completed", True)

    cli_entry.__name__ = fn.__name__
    cli_entry.__doc__ = fn.__doc__
    cli_entry.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [*model_params, *(cmd_sig.parameters[k] for k in extra_names)],
        return_annotation=None,
    )
    cli_entry.__annotations__ = {
        **{k: _MODEL_HINTS[k] for k in _MODEL_KEYS},
        **{k: cmd_hints[k] for k in extra_names},
        "return": None,
    }
    (app.command() if name is None else app.command(name))(cli_entry)


def _is_value_token(token: str) -> bool:
    if token == "--":
        return False
    if not token.startswith("-") or token == "-":
        return True
    try:
        float(token)
        return True
    except ValueError:
        return False


def _normalize_argv(argv: Sequence[str]) -> list[str]:
    """Preserve path argument boundaries and frontier's multi-value option syntax."""
    tokens, out, i = list(argv), [], 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--":
            out.extend(tokens[i:])
            break
        if (
            tok in ("--data-dir", "--out-dir")
            and i + 1 < len(tokens)
            and not _is_value_token(tokens[i + 1])
        ):
            # Leave the option bare so Typer emits its usual missing-argument error.
            out.append(tok)
            break
        if tok == "--radii":
            j = i + 1
            while j < len(tokens) and _is_value_token(tokens[j]):
                j += 1
            if j > i + 2:
                for val in tokens[i + 1 : j]:
                    out.extend((tok, val))
                i = j
                continue
        elif (
            tok == "--target"
            and i + 2 < len(tokens)
            and _is_value_token(tokens[i + 1])
            and _is_value_token(tokens[i + 2])
        ):
            out.extend((tok, f"{tokens[i + 1]} {tokens[i + 2]}"))
            i += 3
            continue
        out.append(tok)
        i += 1
    return out


def invoke_app(
    app: typer.Typer,
    argv: Sequence[str] | None = None,
    *,
    prog_name: str | None = None,
) -> None:
    """Execute a Typer app, returning normally on completion and exiting on errors/help."""
    args = _normalize_argv(sys.argv[1:] if argv is None else argv)
    setattr(app, "_cmd_completed", False)
    try:
        # Typer.__call__ installs a process-wide exception hook, even for help.
        get_command(app).main(args=args, prog_name=prog_name)
    except SystemExit as exc:
        if exc.code in (None, 0) and getattr(app, "_cmd_completed", False):
            return
        raise


def run_standalone(
    fn: Callable[..., None],
    argv: Sequence[str] | None = None,
    *,
    default_out_dir: Path = Path("results"),
) -> None:
    """Run a single experiment command as a standalone `python -m experiments.<mod>` CLI."""
    standalone = create_app()
    register_command(standalone, fn, default_out_dir=default_out_dir)
    invoke_app(standalone, argv)


def read_model(opts: ModelOptions) -> LoadedSepsisModel:
    """Load the validated ICU-Sepsis model configured by parsed CLI options."""
    return load_model(
        opts.data_dir,
        gamma=opts.gamma,
        tau_hard=opts.tau_hard,
        tau_sofa=opts.tau_sofa,
        w_vp=opts.w_vp,
        w_iv=opts.w_iv,
    )


def run_config(
    opts: ModelOptions, *, with_clarabel: bool = False, **extra: Any
) -> dict[str, Any]:
    """Serialize CLI options and runtime library versions for reproducibility."""
    raw = opts.params or {key: getattr(opts, key) for key in _MODEL_KEYS}
    serialized = {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}
    metadata: dict[str, Any] = {
        **serialized,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cvxpy": package_version("cvxpy"),
    }
    if with_clarabel:
        metadata["clarabel"] = package_version("clarabel")
    metadata.update(extra)
    return metadata


def to_dataframe(
    rows: TableInput,
    *,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Convert a DataFrame or sequence of row mappings into a DataFrame."""
    if columns is None:
        return rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    col_list = list(columns)
    allowed = set(col_list)
    if isinstance(rows, pd.DataFrame):
        extra = set(rows.columns) - allowed
        if extra:
            raise ValueError(f"Unexpected columns: {sorted(extra)}")
        return rows.reindex(columns=col_list)
    extra = {k for row in rows for k in row if k not in allowed}
    if extra:
        raise ValueError(f"Unexpected columns: {sorted(extra)}")
    return pd.DataFrame(rows, columns=col_list)


def write_csv(
    path: Path,
    rows: TableInput,
    *,
    columns: Sequence[str] | None = None,
) -> None:
    """Write a DataFrame or row mappings to a UTF-8 CSV file, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    to_dataframe(rows, columns=columns).to_csv(path, index=False, encoding="utf-8")


def write_trace(path: Path, rows: TableInput) -> None:
    """Write unified 32-column LP/EXP checkpoint trace rows to CSV."""
    write_csv(path, rows, columns=TRACE_COLUMNS)


def read_csv(path: Path) -> pd.DataFrame:
    """Read a UTF-8 CSV table into a pandas DataFrame."""
    return pd.read_csv(path, encoding="utf-8")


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
