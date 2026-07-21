"""Publication-grade figure helpers for CMAME/Elsevier plots."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt

OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
    "gray": "#6B6B6B",
}


def setup_elsevier_style() -> None:
    """Set compact, color-blind-safe matplotlib defaults for Elsevier figures."""

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.025,
            "axes.linewidth": 0.7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "figure.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "lines.linewidth": 1.25,
            "lines.markersize": 4,
            "patch.linewidth": 0.6,
            "axes.prop_cycle": mpl.cycler(
                color=[
                    OKABE_ITO["blue"],
                    OKABE_ITO["vermillion"],
                    OKABE_ITO["green"],
                    OKABE_ITO["purple"],
                    OKABE_ITO["orange"],
                    OKABE_ITO["sky"],
                    OKABE_ITO["gray"],
                ]
            ),
        }
    )


def setup_jcp_style(font_scale: float = 1.0) -> None:
    """Set a Times/STIX JCP/CMAME style for full-width manuscript figures."""

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "axes.linewidth": 0.8,
            "axes.labelsize": 10 * font_scale,
            "axes.titlesize": 10 * font_scale,
            "figure.titlesize": 10 * font_scale,
            "xtick.labelsize": 9 * font_scale,
            "ytick.labelsize": 9 * font_scale,
            "legend.fontsize": 9 * font_scale,
            "legend.frameon": False,
            "lines.linewidth": 1.6,
            "lines.markersize": 5.5,
            "patch.linewidth": 0.6,
        }
    )


def clean_axis(ax: plt.Axes, grid: bool = False) -> None:
    """Apply a restrained journal style to a Cartesian axis."""

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.6, pad=2)
    if grid:
        ax.grid(True, color="0.88", linewidth=0.45, linestyle="-", zorder=0)


def clean_jcp_axis(ax: plt.Axes) -> None:
    """Apply a boxed, grid-free axis with inward ticks on all four sides."""

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
    ax.tick_params(direction="in", top=True, right=True, length=3.5, width=0.7, pad=3)
    ax.grid(False)


def label_panel(ax: plt.Axes, label: str, fontsize: float = 8) -> None:
    """Add an Elsevier-style panel label inside the upper-left corner."""

    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=fontsize,
        fontweight="bold",
        color="0.05",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.2},
        zorder=20,
    )


def label_panels(
    axes: Iterable[plt.Axes],
    labels: Sequence[str] | None = None,
    fontsize: float = 8,
) -> None:
    """Label multiple panels as (A), (B), ..."""

    axes_list = list(axes)
    if labels is None:
        labels = [f"({chr(ord('A') + i)})" for i in range(len(axes_list))]
    for ax, lab in zip(axes_list, labels):
        label_panel(ax, lab, fontsize=fontsize)


def add_colorbar(fig: plt.Figure, mappable, ax, label: str | None = None, **kwargs):
    """Add a compact colorbar with consistent tick and label sizes."""

    cb = fig.colorbar(mappable, ax=ax, fraction=kwargs.pop("fraction", 0.046), pad=kwargs.pop("pad", 0.02), **kwargs)
    cb.ax.tick_params(labelsize=6.5, length=2.5, width=0.5)
    if label:
        cb.set_label(label, fontsize=7)
    return cb


def save_figure(fig: plt.Figure, figdir: str | os.PathLike[str], filename: str, dpi: int = 300) -> tuple[str, str]:
    """Save PNG and PDF versions of a figure and return their paths."""

    figdir_path = Path(figdir)
    figdir_path.mkdir(parents=True, exist_ok=True)
    base = figdir_path / Path(filename).with_suffix("").name
    png_path = str(base.with_suffix(".png"))
    pdf_path = str(base.with_suffix(".pdf"))
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(pdf_path)
    return png_path, pdf_path


setup_elsevier_style()
