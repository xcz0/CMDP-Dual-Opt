"""Shared plotting constants, CSV row extractors, and trace grouping helpers."""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .._types import BoolArray, FloatArray, PathLike

SAVE_DPI = 160
GRID_ALPHA = 0.2
FEASIBILITY_TOL = 1e-8
LOG_FLOOR = 1e-15


def save_figure(fig: Figure, out_dir: PathLike, name: str) -> Path:
    """Save a Matplotlib figure at uniform publication DPI on a white background."""
    path = Path(out_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    return path


def float_column(rows: Sequence[Mapping[str, Any]], key: str) -> FloatArray:
    """Extract a numeric column from recorded experiment row mappings."""
    return np.asarray([float(row[key]) for row in rows], dtype=float)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def bool_column(rows: Sequence[Mapping[str, Any]], key: str) -> BoolArray:
    """Extract a boolean column, handling native bools and CSV string flags."""
    return np.asarray([_parse_bool(row[key]) for row in rows], dtype=bool)


def bottom_legend(fig: Figure, ax: Axes, *, ncols: int = 3) -> None:
    """Place a clean shared legend below the subplot grid."""
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        fig.legend(
            handles, labels, loc="outside lower center", ncols=ncols, frameon=False
        )


@dataclass
class TraceSeries:
    """One grouped solver trace curve with consistent color and line style."""

    name: str
    variant: str
    rows: list[dict[str, Any]]
    steps: FloatArray
    seconds: FloatArray
    color: tuple[float, ...]
    linestyle: str

    @property
    def style(self) -> dict[str, Any]:
        return {"label": self.name, "color": self.color, "ls": self.linestyle}

    @property
    def averaged(self) -> bool:
        return self.variant != "last"


def group_trace_series(
    trace_rows: Iterable[dict[str, Any]],
) -> tuple[list[TraceSeries], bool]:
    """Group trace rows by (method, variant) and detect modern dual-timing schema."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in trace_rows:
        groups[(row["method"], row["variant"])].append(row)
    if not groups:
        raise ValueError("Benchmark plots require at least one trace row.")

    # Historic CSVs record elapsed time and outer iterations only.
    modern = "core_s" in next(iter(groups.values()))[0]
    step_column, time_column = (
        ("updates", "core_s") if modern else ("iteration", "elapsed_s")
    )
    palette: dict[str, int] = {}
    series: list[TraceSeries] = []
    variant_suffix = {"last": "", "avg": " mean", "tail": " tail"}
    for (method, variant), rows in groups.items():
        name = method + variant_suffix[variant]
        rows.sort(key=lambda row: int(row["iteration"]))
        family = name.replace(" normalized", "")
        index = palette.setdefault(family, len(palette))
        series.append(
            TraceSeries(
                name,
                variant,
                rows,
                float_column(rows, step_column),
                float_column(rows, time_column),
                colormaps["tab10"](index % 10),
                "--" if "normalized" in name else "-",
            )
        )
    return series, modern
