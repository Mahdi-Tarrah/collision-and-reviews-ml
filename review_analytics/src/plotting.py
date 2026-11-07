"""One consistent figure style for every notebook; figures are also saved for the README."""
from __future__ import annotations

import matplotlib.pyplot as plt

from common import OUT

BLUE, ORANGE, AQUA, GREY, RED, INK = "#2a78d6", "#eb6834", "#1baf7a", "#b9c0cb", "#d03b3b", "#0f172a"
SENT = {"negative": "#e34948", "neutral": "#8a96a8", "positive": "#2a78d6"}


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10.5, "axes.titlesize": 12.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#cbd5e1", "axes.labelcolor": "#475569",
        "xtick.color": "#475569", "ytick.color": "#475569", "axes.grid": True, "grid.color": "#edf1f6",
        "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white",
    })


def save(fig, name: str):
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"{name}.png", bbox_inches="tight", facecolor="white")
