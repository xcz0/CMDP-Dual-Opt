"""Shared Matplotlib settings and PNG output."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure

style = sns.axes_style(
    "whitegrid",
    rc={
        "grid.color": "0.92",
        "axes.spines.top": False,
        "axes.spines.right": False,
    },
)


def save(fig: Figure, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
