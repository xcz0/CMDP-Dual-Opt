"""Shared plotting constants, DataFrame helpers, and Seaborn trace styling."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .._types import BoolArray, FloatArray, PathLike
from ..solvers import archive_label

SAVE_DPI = 160
GRID_ALPHA = 0.2
LOG_FLOOR = 1e-15

type TableInput = pd.DataFrame | Iterable[Mapping[str, Any]]

_CLINICAL_NUMERIC_COLUMNS = (
    "iteration",
    "updates",
    "core_s",
    "reward",
    "violation1",
    "violation2",
    "lambda1",
    "lambda2",
    "duality_gap",
    "dual_suboptimality",
)


def save_figure(fig: Figure, out_dir: PathLike, name: str) -> Path:
    """Save a Matplotlib figure at uniform publication DPI on a white background."""
    path = Path(out_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    return path


def as_dataframe(data: TableInput) -> pd.DataFrame:
    """Normalize a DataFrame or iterable of row mappings into a DataFrame copy."""
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.DataFrame(list(data))


def float_column(data: TableInput, key: str) -> FloatArray:
    """Extract a numeric column as a float64 NumPy array."""
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(list(data))
    if frame.empty:
        return np.empty(0, dtype=float)
    return np.asarray(pd.to_numeric(frame[key], errors="raise"), dtype=float)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def bool_column(data: TableInput, key: str) -> BoolArray:
    """Extract a boolean column, handling native bools and CSV string flags."""
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(list(data))
    if frame.empty:
        return np.empty(0, dtype=bool)
    column = frame[key]
    if pd.api.types.is_bool_dtype(column):
        return column.fillna(False).to_numpy(dtype=bool)
    return column.map(_parse_bool).to_numpy(dtype=bool)


def bottom_legend(
    fig: Figure,
    ax: Axes,
    *,
    ncols: int = 3,
    frameon: bool = False,
) -> None:
    """Place a clean shared legend below the subplot grid, merging Seaborn and Matplotlib handles."""
    handles: list[Artist] = []
    labels: list[str] = []
    seen: set[str] = set()

    if (axes_legend := ax.get_legend()) is not None:
        for handle, text in zip(
            axes_legend.legend_handles, axes_legend.get_texts(), strict=False
        ):
            label = text.get_text()
            if handle is not None and label and label not in seen:
                handles.append(handle)
                labels.append(label)
                seen.add(label)
        axes_legend.remove()

    extra_handles, extra_labels = ax.get_legend_handles_labels()
    for handle, label in zip(extra_handles, extra_labels, strict=True):
        if label and label not in seen:
            handles.append(handle)
            labels.append(label)
            seen.add(label)

    if labels:
        fig.legend(
            handles, labels, loc="outside lower center", ncols=ncols, frameon=frameon
        )


@dataclass(frozen=True)
class ClinicalTrace:
    """Prepared clinical benchmark trace table with consistent Seaborn palette and dashes."""

    frame: pd.DataFrame
    order: tuple[str, ...]
    palette: dict[str, tuple[float, float, float]]
    dashes: dict[str, tuple[int, ...]]


def prepare_clinical_trace(trace_rows: TableInput) -> ClinicalTrace:
    """Coerce numeric trace columns, label method variants, and sort by iteration."""
    frame = as_dataframe(trace_rows)
    if frame.empty:
        raise ValueError("Benchmark plots require at least one trace row.")

    for column in _CLINICAL_NUMERIC_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="raise")

    frame["series"] = [
        archive_label(str(method), str(variant))
        for method, variant in zip(frame["method"], frame["variant"], strict=True)
    ]
    frame["averaged"] = frame["variant"].astype(str) != "last"

    order = tuple(dict.fromkeys(frame["series"].tolist()))
    frame = frame.sort_values("iteration", kind="mergesort", ignore_index=True)

    tab10 = sns.color_palette("tab10", 10)
    families: dict[str, int] = {}
    palette: dict[str, tuple[float, float, float]] = {}
    dashes: dict[str, tuple[int, ...]] = {}
    for name in order:
        family = name.replace(" normalized", "")
        index = families.setdefault(family, len(families))
        rgb = tab10[index % 10]
        palette[name] = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
        dashes[name] = (4, 2) if "normalized" in name else ()

    return ClinicalTrace(frame=frame, order=order, palette=palette, dashes=dashes)


def trace_lineplot(
    ax: Axes,
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    trace: ClinicalTrace,
    legend: bool = False,
    **kwargs: Any,
) -> None:
    """Plot clinical trace series via Seaborn without aggregation or x-axis sorting."""
    if data.empty:
        return
    present = set(data["series"].tolist())
    order = [name for name in trace.order if name in present]
    if not order:
        return
    sns.lineplot(
        data=data,
        x=x,
        y=y,
        hue="series",
        style="series",
        hue_order=order,
        style_order=order,
        palette={name: trace.palette[name] for name in order},
        dashes={name: trace.dashes[name] for name in order},
        sort=False,
        estimator=None,
        errorbar=None,
        legend="auto" if legend else False,
        ax=ax,
        **kwargs,
    )
