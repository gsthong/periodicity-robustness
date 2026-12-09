"""
plotting.py — Shared Publication Matplotlib Styling
===================================================

Provides consistent ApJ/MNRAS-inspired figure aesthetics, colorblind-safe
palettes, and deterministic high-DPI saving helpers.
"""

from pathlib import Path
import matplotlib.pyplot as plt

PALETTE = {
    "blue": "#1976D2",
    "navy": "#1565C0",
    "red": "#D32F2F",
    "orange": "#E65100",
    "green": "#2E7D32",
    "purple": "#7B1FA2",
    "teal": "#00838F",
    "slate": "#37474F",
}


def apply_pub_style() -> None:
    """Apply clean publication rcParams across all benchmark figures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CFD8DC",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 240,
        "savefig.bbox": "tight",
    })


def save_pub_figure(fig: plt.Figure, path: Path) -> None:
    """Save figure and close cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
