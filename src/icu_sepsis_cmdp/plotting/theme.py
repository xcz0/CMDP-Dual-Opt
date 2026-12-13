"""Seaborn STIX publication theme, palette lookup, and Matplotlib axis helpers."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import ticker
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .._types import FloatArray, PathLike
from ..solvers import FEASIBILITY_TOL

SAVE_DPI = 300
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

OKABE_ITO: tuple[str, ...] = tuple(
    PALETTE[k]
    for k in ("blue", "vermilion", "teal", "magenta", "amber", "sky", "violet", "slate")
)

THEME_RC: dict[str, Any] = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.titlepad": 6.0,
    "axes.labelsize": 9.6,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#262626",
    "axes.labelcolor": "#1A1A1A",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#94A3B8",
    "grid.linewidth": 0.55,
    "grid.alpha": 0.22,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

SERIES_LABELS: dict[str, str] = {
    "NPG-PD mean": "NPG-PD (mean)",
    "NPG-PD tail": "NPG-PD (tail)",
    "NPG-PD normalized mean": "NPG-PD normalized (mean)",
    "NPG-PD normalized tail": "NPG-PD normalized (tail)",
    "ADMM": r"ADMM ($\rho=1$)",
    "ADMM rho=4": r"ADMM ($\rho=4$)",
    "ADMM relaxed": r"ADMM ($\alpha=1.6$)",
    "ADMM adaptive": r"ADMM ($\alpha=1.6$, adaptive $\rho$)",
}

_SERIES_COLORS: dict[str, str] = {
    "PD-PG": PALETTE["slate"],
    "NPG-PD": PALETTE["blue"],
    "NPG-PD (mean)": PALETTE["sky"],
    "NPG-PD (tail)": PALETTE["teal"],
    "ALM-NPG": PALETTE["vermilion"],
    "NPG-PD normalized": PALETTE["blue"],
    "NPG-PD normalized (mean)": PALETTE["sky"],
    "NPG-PD normalized (tail)": PALETTE["teal"],
    "ALM-NPG normalized": PALETTE["vermilion"],
    "Optimistic NPG-PD": PALETTE["teal"],
    "Optimistic NPG-PD normalized": PALETTE["teal"],
    "Fixed entropy NPG": PALETTE["magenta"],
    "Annealed entropy NPG": PALETTE["violet"],
    r"ADMM ($\rho=1$)": PALETTE["blue"],
    r"ADMM ($\rho=4$)": PALETTE["teal"],
    r"ADMM ($\alpha=1.6$)": PALETTE["vermilion"],
    r"ADMM ($\alpha=1.6$, adaptive $\rho$)": PALETTE["violet"],
}

_FALLBACK_DASHES: tuple[tuple[float, ...], ...] = (
    (),
    (4.2, 1.8),
    (1.4, 1.6),
    (4.5, 1.6, 1.2, 1.6),
)


@contextmanager
def publication_context() -> Iterator[None]:
    """Apply isolated STIX Seaborn theme without mutating global rcParams."""
    with mpl.rc_context():
        sns.set_theme(style="ticks", palette=OKABE_ITO, rc=THEME_RC)
        yield


def series_style_maps(
    labels: Sequence[str],
) -> tuple[dict[str, str], dict[str, tuple[float, ...]]]:
    """Build deterministic color and dash dicts for Seaborn hue/style mappings."""
    palette: dict[str, str] = {}
    dashes: dict[str, tuple[float, ...]] = {}
    for idx, label in enumerate(labels):
        palette[label] = _SERIES_COLORS.get(label, OKABE_ITO[idx % len(OKABE_ITO)])
        if "normalized" in label:
            dashes[label] = (4.2, 1.8)
        elif "adaptive" in label:
            dashes[label] = (3.2, 2.4)
        elif "Annealed" in label:
            dashes[label] = (2.0, 1.5)
        elif label in _SERIES_COLORS:
            dashes[label] = ()
        else:
            dashes[label] = _FALLBACK_DASHES[
                (idx // len(OKABE_ITO)) % len(_FALLBACK_DASHES)
            ]
    return palette, dashes


def set_panel_title(ax: Axes, title: str, *, panel_index: int | None = None) -> None:
    """Set a left-aligned academic subplot title with an optional (a), (b) tag."""
    ax.set_title("")
    prefix = f"({chr(ord('a') + panel_index)})  " if panel_index is not None else ""
    ax.set_title(f"{prefix}{title}", loc="left")


def _format_power_of_ten(value: float, _pos: int | None = None) -> str:
    if value == 0.0:
        return "0"
    sign = "-" if value < 0 else ""
    return rf"${sign}10^{{{int(np.round(np.log10(abs(value))))}}}$"


def configure_symlog_x(ax: Axes, max_x: float, *, linthresh: float = 10.0) -> None:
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
    start = int(np.ceil(np.log10(linthresh) - 1e-12))
    end = int(np.floor(np.log10(upper) + 1e-12))
    major = [0.0, *(10.0**k for k in range(start, end + 1))]
    minor = [
        s * (10.0**k)
        for k in range(start, end + 1)
        for s in range(2, 10)
        if linthresh < s * (10.0**k) <= upper
    ]
    ax.xaxis.set_major_locator(ticker.FixedLocator(major))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_format_power_of_ten))
    ax.xaxis.set_minor_locator(ticker.FixedLocator(minor))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())


def configure_symlog_y(
    ax: Axes, values: FloatArray, *, linthresh: float = FEASIBILITY_TOL
) -> None:
    """Configure a symmetric log y-axis with sparse decade ticks."""
    ax.set_yscale("symlog", linthresh=linthresh, linscale=1.05)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        max_pos = max_neg = linthresh * 100.0
    else:
        pos, neg = finite[finite > 0], -finite[finite < 0]
        floor = linthresh * 10.0
        max_pos = max(float(pos.max()) if pos.size else 0.0, floor)
        max_neg = max(float(neg.max()) if neg.size else 0.0, floor if neg.size else 0.0)

    upper = max_pos * 1.6 if max_pos > 0 else linthresh * 10.0
    lower = -max_neg * 1.6 if max_neg > 0 else -linthresh * 2.0
    ax.set_ylim(lower, upper)

    min_exp = int(np.round(np.log10(linthresh)))
    max_exp = int(np.ceil(np.log10(max(upper, abs(lower)))))
    span = max(max_exp - min_exp, 1)
    step = 1 if span <= 3 else (2 if span <= 9 else 3)
    exps = range(min_exp, max_exp + 1, step)
    ticks = [
        *(e for e in (-(10.0**k) for k in reversed(exps)) if e >= lower * 1.05),
        0.0,
        *(e for e in (10.0**k for k in exps) if e <= upper * 1.05),
    ]
    ax.yaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(_format_power_of_ten))


def shade_feasibility_region(ax: Axes, *, tol: float = FEASIBILITY_TOL) -> None:
    """Highlight the numerical budget feasibility threshold (violation <= tol)."""
    y_low, _ = ax.get_ylim()
    ax.axhspan(y_low, tol, color=PALETTE["teal"], alpha=0.06, lw=0, zorder=0)
    ax.axhline(0.0, color="#475569", lw=0.75, ls="-", alpha=0.7, zorder=1)
    ax.axhline(tol, color=PALETTE["teal"], lw=0.9, ls="--", alpha=0.85, zorder=1)


def figure_legend(
    fig: Figure, handles: Sequence[Artist], labels: Sequence[str], *, ncols: int = 4
) -> None:
    """Place a deduplicated shared legend centered beneath the figure."""
    seen: dict[str, Artist] = {}
    for handle, label in zip(handles, labels, strict=True):
        if label and not label.startswith("_") and label not in seen:
            seen[label] = handle
    if seen:
        fig.legend(
            list(seen.values()),
            list(seen),
            loc="outside lower center",
            ncols=min(ncols, len(seen)),
            frameon=False,
            columnspacing=1.4,
            handlelength=2.2,
            handletextpad=0.6,
        )


def finalize_grid_legend(
    grid: sns.FacetGrid, *, extra: Sequence[tuple[Artist, str]] = (), ncols: int = 4
) -> Figure:
    """Move a FacetGrid legend below the figure under constrained layout."""
    handles: list[Artist] = []
    labels: list[str] = []
    if grid.legend is not None:
        handles.extend(grid.legend.legend_handles)  # type: ignore[arg-type]
        labels.extend(t.get_text() for t in grid.legend.get_texts())
        grid.legend.remove()
    for handle, label in extra:
        handles.append(handle)
        labels.append(label)
    grid.figure.set_layout_engine("constrained")
    figure_legend(grid.figure, handles, labels, ncols=ncols)
    return grid.figure


def save_figure(
    fig: Figure,
    out_dir: PathLike,
    name: str,
    *,
    formats: Sequence[str] = ("png",),
    dpi: int = SAVE_DPI,
) -> Path:
    """Save a figure in one or more formats (300 DPI PNG and/or vector PDF)."""
    normalized = tuple(
        dict.fromkeys(f.strip().lstrip(".").lower() for f in formats if f.strip())
    )
    if not normalized:
        raise ValueError("At least one output format must be specified.")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    stem, primary = Path(name).stem, Path(name).suffix.lstrip(".").lower()
    written: dict[str, Path] = {}
    try:
        for fmt in normalized:
            target = root / name if fmt == primary else root / f"{stem}.{fmt}"
            fig.savefig(
                target,
                format=fmt,
                dpi=dpi,
                bbox_inches="tight",
                pad_inches=0.06,
                facecolor="white",
            )
            written[fmt] = target
    finally:
        plt.close(fig)
    return written.get(primary, written[normalized[0]])
