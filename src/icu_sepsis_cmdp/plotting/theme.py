"""Academic STIX typography context, Okabe-Ito palettes, and Matplotlib axis helpers."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib as mpl
import numpy as np
from matplotlib import ticker
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .._types import FloatArray, PathLike
from ..solvers import FEASIBILITY_TOL

SAVE_DPI = 300
GRID_ALPHA = 0.22
LOG_FLOOR = 1e-15

PALETTE: dict[str, str] = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "magenta": "#CC79A7",
    "slate": "#475569",
    "charcoal": "#1E293B",
    "violet": "#5B21B6",
    "doctor": "#B45309",
    "frontier": "#0F766E",
}

_FALLBACK_COLORS: tuple[str, ...] = (
    PALETTE["blue"],
    PALETTE["vermilion"],
    PALETTE["teal"],
    PALETTE["magenta"],
    PALETTE["amber"],
    PALETTE["sky"],
    PALETTE["violet"],
    PALETTE["slate"],
)

_FALLBACK_DASHES: tuple[tuple[float, ...], ...] = (
    (),
    (4.2, 1.8),
    (1.4, 1.6),
    (4.5, 1.6, 1.2, 1.6),
)

PUBLICATION_RC: dict[str, Any] = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.titlepad": 6.0,
    "axes.labelsize": 9.6,
    "axes.labelpad": 4.0,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#262626",
    "axes.labelcolor": "#1A1A1A",
    "axes.unicode_minus": True,
    "axes.axisbelow": True,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "xtick.color": "#262626",
    "ytick.color": "#262626",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.size": 3.4,
    "ytick.major.size": 3.4,
    "xtick.minor.size": 1.9,
    "ytick.minor.size": 1.9,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "grid.color": "#94A3B8",
    "grid.linewidth": 0.55,
    "grid.alpha": GRID_ALPHA,
    "legend.fontsize": 8.6,
    "legend.title_fontsize": 8.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


@dataclass(frozen=True)
class SeriesStyle:
    """Visual encoding for a deterministic solver or policy curve."""

    label: str
    color: str
    dashes: tuple[float, ...] = ()
    lw: float = 1.45
    alpha: float = 0.92
    zorder: int = 3


_KNOWN_SERIES_STYLES: dict[str, SeriesStyle] = {
    "PD-PG": SeriesStyle(
        label="PD-PG",
        color=PALETTE["slate"],
        lw=1.6,
        alpha=0.95,
        zorder=4,
    ),
    "NPG-PD": SeriesStyle(
        label="NPG-PD",
        color=PALETTE["blue"],
        lw=1.45,
        zorder=3,
    ),
    "NPG-PD mean": SeriesStyle(
        label="NPG-PD (mean)",
        color=PALETTE["sky"],
        lw=1.45,
        zorder=3,
    ),
    "NPG-PD tail": SeriesStyle(
        label="NPG-PD (tail)",
        color=PALETTE["teal"],
        lw=1.45,
        zorder=4,
    ),
    "ALM-NPG": SeriesStyle(
        label="ALM-NPG",
        color=PALETTE["vermilion"],
        lw=1.5,
        zorder=4,
    ),
    "NPG-PD normalized": SeriesStyle(
        label="NPG-PD normalized",
        color=PALETTE["blue"],
        dashes=(4.2, 1.8),
        lw=1.35,
        zorder=3,
    ),
    "NPG-PD normalized mean": SeriesStyle(
        label="NPG-PD normalized (mean)",
        color=PALETTE["sky"],
        dashes=(4.2, 1.8),
        lw=1.35,
        zorder=3,
    ),
    "NPG-PD normalized tail": SeriesStyle(
        label="NPG-PD normalized (tail)",
        color=PALETTE["teal"],
        dashes=(4.2, 1.8),
        lw=1.35,
        zorder=4,
    ),
    "ALM-NPG normalized": SeriesStyle(
        label="ALM-NPG normalized",
        color=PALETTE["vermilion"],
        dashes=(4.2, 1.8),
        lw=1.4,
        zorder=4,
    ),
    "Optimistic NPG-PD": SeriesStyle("Optimistic NPG-PD", PALETTE["teal"], zorder=5),
    "Optimistic NPG-PD normalized": SeriesStyle(
        "Optimistic NPG-PD normalized", PALETTE["teal"], dashes=(4.2, 1.8), zorder=5
    ),
    "Fixed entropy NPG": SeriesStyle("Fixed entropy NPG", PALETTE["magenta"]),
    "Annealed entropy NPG": SeriesStyle(
        "Annealed entropy NPG", PALETTE["violet"], dashes=(2, 1.5)
    ),
    "ADMM": SeriesStyle(
        label=r"ADMM ($\rho=1$)",
        color=PALETTE["blue"],
        lw=1.1,
        alpha=0.84,
        zorder=3,
    ),
    "ADMM rho=4": SeriesStyle(
        label=r"ADMM ($\rho=4$)",
        color=PALETTE["teal"],
        lw=1.1,
        alpha=0.86,
        zorder=4,
    ),
    "ADMM relaxed": SeriesStyle(
        label=r"ADMM ($\alpha=1.6$)",
        color=PALETTE["vermilion"],
        lw=1.55,
        alpha=0.88,
        zorder=2,
    ),
    "ADMM adaptive": SeriesStyle(
        label=r"ADMM ($\alpha=1.6$, adaptive $\rho$)",
        color=PALETTE["violet"],
        dashes=(3.2, 2.4),
        lw=1.2,
        alpha=0.96,
        zorder=5,
    ),
}


@contextmanager
def publication_context() -> Iterator[None]:
    """Apply isolated STIX publication typography without mutating global rcParams."""
    with mpl.rc_context(cast(Any, PUBLICATION_RC)):
        yield


def resolve_series_style(series_name: str, fallback_index: int = 0) -> SeriesStyle:
    """Look up or deterministically synthesize a colorblind-safe style for a series."""
    if series_name in _KNOWN_SERIES_STYLES:
        return _KNOWN_SERIES_STYLES[series_name]
    color = _FALLBACK_COLORS[fallback_index % len(_FALLBACK_COLORS)]
    dashes = (
        (4.2, 1.8)
        if "normalized" in series_name
        else _FALLBACK_DASHES[
            (fallback_index // len(_FALLBACK_COLORS)) % len(_FALLBACK_DASHES)
        ]
    )
    is_admm = series_name.upper().startswith("ADMM")
    return SeriesStyle(
        label=series_name,
        color=color,
        dashes=dashes,
        lw=1.15 if is_admm else 1.4,
        alpha=0.86 if is_admm else 0.92,
        zorder=3,
    )


def style_axes(
    ax: Axes,
    *,
    keep_box: bool = False,
    grid_axis: Literal["both", "x", "y"] | None = "both",
) -> None:
    """Apply clean academic spine and grid styling to a 2D Cartesian Axes."""
    if not keep_box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, alpha=GRID_ALPHA)
    ax.set_axisbelow(True)


def set_panel_title(ax: Axes, title: str, *, panel_index: int | None = None) -> None:
    """Set a left-aligned academic subplot title with an optional (a), (b) tag."""
    if panel_index is None:
        ax.set_title(title, loc="left")
    else:
        tag = chr(ord("a") + panel_index)
        ax.set_title(f"({tag})  {title}", loc="left")


def _format_power_of_ten(value: float, _pos: int | None = None) -> str:
    if value == 0.0:
        return "0"
    sign = "-" if value < 0 else ""
    exponent = int(np.round(np.log10(abs(value))))
    return rf"${sign}10^{{{exponent}}}$"


def configure_symlog_x(
    ax: Axes,
    max_x: float,
    *,
    linthresh: float = 10.0,
) -> None:
    """Configure a non-negative symlog update axis without negative padding artifacts."""
    finite_max = float(max_x) if np.isfinite(max_x) and max_x > 0 else linthresh
    upper = max(finite_max * 1.08, 1.0)
    if upper <= linthresh * 1.5:
        ax.set_xscale("linear")
        ax.set_xlim(0.0, upper)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, integer=True))
        return

    ax.set_xscale("symlog", linthresh=linthresh, linscale=0.6)
    ax.set_xlim(0.0, upper)

    start_exp = int(np.ceil(np.log10(linthresh) - 1e-12))
    end_exp = int(np.floor(np.log10(upper) + 1e-12))
    major_ticks = [0.0] + [10.0**k for k in range(start_exp, end_exp + 1)]
    ax.xaxis.set_major_locator(ticker.FixedLocator(major_ticks))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_format_power_of_ten))

    minor_ticks = [
        sub * (10.0**k)
        for k in range(start_exp, end_exp + 1)
        for sub in range(2, 10)
        if linthresh < sub * (10.0**k) <= upper
    ]
    ax.xaxis.set_minor_locator(ticker.FixedLocator(minor_ticks))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())


def configure_symlog_y(
    ax: Axes,
    values: FloatArray,
    *,
    linthresh: float = 1e-8,
    min_bound: float | None = None,
) -> None:
    """Configure a symmetric log y-axis with sparse decade ticks to prevent label pileup."""
    ax.set_yscale("symlog", linthresh=linthresh, linscale=1.05)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        max_pos = linthresh * 100.0
        max_neg = linthresh * 100.0
    else:
        pos = finite[finite > 0]
        neg = -finite[finite < 0]
        floor = linthresh * 10.0 if min_bound is None else max(min_bound, linthresh)
        max_pos = max(float(pos.max()) if pos.size else 0.0, floor)
        max_neg = max(float(neg.max()) if neg.size else 0.0, floor if neg.size else 0.0)

    upper = max_pos * 1.6 if max_pos > 0 else linthresh * 10.0
    lower = -max_neg * 1.6 if max_neg > 0 else -linthresh * 2.0
    ax.set_ylim(lower, upper)

    min_exp = int(np.round(np.log10(linthresh)))
    max_exp = int(np.ceil(np.log10(max(upper, abs(lower)))))
    span = max(max_exp - min_exp, 1)
    step = 1 if span <= 3 else (2 if span <= 9 else 3)
    exponents = list(range(min_exp, max_exp + 1, step))

    neg_ticks = [-(10.0**e) for e in reversed(exponents) if -(10.0**e) >= lower * 1.05]
    pos_ticks = [10.0**e for e in exponents if 10.0**e <= upper * 1.05]
    ticks = [*neg_ticks, 0.0, *pos_ticks]
    ax.yaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(_format_power_of_ten))


def shade_feasibility_region(
    ax: Axes,
    *,
    tol: float = FEASIBILITY_TOL,
) -> None:
    """Highlight the numerical budget feasibility threshold (violation <= tol)."""
    y_low, _ = ax.get_ylim()
    ax.axhspan(
        y_low,
        tol,
        color=PALETTE["teal"],
        alpha=0.06,
        lw=0,
        zorder=0,
    )
    ax.axhline(0.0, color="#475569", lw=0.75, ls="-", alpha=0.7, zorder=1)
    ax.axhline(tol, color=PALETTE["teal"], lw=0.9, ls="--", alpha=0.85, zorder=1)


def figure_legend(
    fig: Figure,
    handles: Sequence[Artist],
    labels: Sequence[str],
    *,
    ncols: int = 4,
    frameon: bool = False,
) -> None:
    """Place a deduplicated shared legend centered beneath the figure."""
    unique_handles: list[Artist] = []
    unique_labels: list[str] = []
    seen: set[str] = set()
    for handle, label in zip(handles, labels, strict=True):
        if label and label not in seen:
            unique_handles.append(handle)
            unique_labels.append(label)
            seen.add(label)
    if not unique_labels:
        return
    legend = fig.legend(
        unique_handles,
        unique_labels,
        loc="outside lower center",
        ncols=min(ncols, len(unique_labels)),
        frameon=frameon,
        columnspacing=1.4,
        handlelength=2.2,
        handletextpad=0.6,
    )
    if frameon:
        frame = legend.get_frame()
        frame.set_edgecolor("#CBD5E1")
        frame.set_linewidth(0.65)
        frame.set_facecolor("#F8FAFC")


def save_figure(
    fig: Figure,
    out_dir: PathLike,
    name: str,
    *,
    formats: Sequence[str] = ("png",),
    dpi: int = SAVE_DPI,
) -> Path:
    """Save a figure in one or more publication formats (300 DPI PNG and/or vector PDF)."""
    normalized = tuple(
        dict.fromkeys(fmt.strip().lstrip(".").lower() for fmt in formats if fmt.strip())
    )
    if not normalized:
        raise ValueError("At least one output format must be specified.")

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem

    written: dict[str, Path] = {}
    for fmt in normalized:
        target = (
            root / name
            if fmt == Path(name).suffix.lstrip(".").lower()
            else root / f"{stem}.{fmt}"
        )
        fig.savefig(
            target,
            format=fmt,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.06,
            facecolor="white",
        )
        written[fmt] = target

    primary_ext = Path(name).suffix.lstrip(".").lower()
    if primary_ext in written:
        return written[primary_ext]
    return written[normalized[0]]
