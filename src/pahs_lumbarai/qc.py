"""Contact sheets for manual review by the PI.

Two kinds, both PNG:

* crop sheets: one row per study, one column per level, centre slice of each
  crop with the annotated point marked (a red cross; crops are centred on it);
* context sheets: the whole annotated slice with the point and the crop square
  for every margin drawn on it, so the margins can be compared on anatomy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MARGIN_COLOURS = ["#00e5ff", "#ffd600", "#ff3d00", "#76ff03", "#e040fb"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def crop_sheet(grid, row_labels, col_labels, path, title: str = "", cell_in: float = 1.6):
    """grid: list of rows, each a list of 2-D arrays (or None for a blank cell)."""
    plt = _plt()
    nr, nc = len(grid), len(col_labels)
    fig, axes = plt.subplots(nr, nc, figsize=(nc * cell_in, nr * cell_in + 0.6), squeeze=False)
    for i in range(nr):
        for j in range(nc):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            img = grid[i][j] if j < len(grid[i]) else None
            if img is None:
                ax.set_facecolor("#222")
                ax.text(0.5, 0.5, "no crop", color="w", ha="center", va="center",
                        fontsize=7, transform=ax.transAxes)
            else:
                ax.imshow(img, cmap="gray", vmin=0, vmax=255 if img.dtype == np.uint8 else 1)
                h, w = img.shape
                ax.plot([w / 2], [h / 2], "+", color="red", ms=9, mew=1.2)
            if i == 0:
                ax.set_title(col_labels[j], fontsize=8)
            if j == 0:
                ax.set_ylabel(row_labels[i], fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return Path(path)


def context_sheet(panels, margins, path, title: str = "", ncols: int = 4, cell_in: float = 3.2):
    """panels: list of dicts with ``image`` (2-D), ``label``, ``spacing`` (row mm, col mm)
    and ``points``: list of (x, y, text). Every margin's square is drawn on every point."""
    plt = _plt()
    from matplotlib.patches import Rectangle

    n = len(panels)
    nr = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nr, ncols, figsize=(ncols * cell_in, nr * cell_in + 0.7),
                             squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        ax.set_xticks([]), ax.set_yticks([])
        if k >= n:
            ax.axis("off")
            continue
        p = panels[k]
        ax.imshow(p["image"], cmap="gray")
        dr, dc = p["spacing"]
        for x, y, text in p["points"]:
            ax.plot([x], [y], "+", color="red", ms=7, mew=1)
            for m, col in zip(margins, MARGIN_COLOURS):
                ax.add_patch(Rectangle((x - m / dc, y - m / dr), 2 * m / dc, 2 * m / dr,
                                       fill=False, ec=col, lw=0.7))
            if text:
                ax.text(x + 3, y - 3, text, color="red", fontsize=5)
        ax.set_title(p["label"], fontsize=7)
    handles = [Rectangle((0, 0), 1, 1, fill=False, ec=c) for c in MARGIN_COLOURS[:len(margins)]]
    fig.legend(handles, [f"+/-{m:g} mm" for m in margins], loc="lower center",
               ncol=len(margins), fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)


def points_sheet(panels, path, title: str = "", ncols: int = 4, cell_in: float = 3.2):
    """Task 6: the RSNA coordinate and the nnU-Net crop centre on one slice.

    panels: dicts with ``image``, ``label`` and ``points``: list of (x, y, text, kind),
    kind "coord" (green circle) or "nnunet" (red cross)."""
    plt = _plt()
    n = len(panels)
    nr = max(int(np.ceil(n / ncols)), 1)
    fig, axes = plt.subplots(nr, ncols, figsize=(ncols * cell_in, nr * cell_in + 0.7),
                             squeeze=False)
    style = {"coord": dict(marker="o", mfc="none", color="#00e676", ms=6, mew=1.2),
             "nnunet": dict(marker="+", color="red", ms=8, mew=1.2)}
    for k, ax in enumerate(axes.ravel()):
        ax.set_xticks([]), ax.set_yticks([])
        if k >= n:
            ax.axis("off")
            continue
        p = panels[k]
        ax.imshow(p["image"], cmap="gray")
        for x, y, text, kind in p["points"]:
            ax.plot([x], [y], ls="none", **style[kind])
            if text:
                ax.text(x + 4, y, text, color=style[kind]["color"], fontsize=5, va="center")
        ax.set_title(p["label"], fontsize=7)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], ls="none", **style["coord"]), Line2D([], [], ls="none", **style["nnunet"])],
               ["RSNA coordinate", "nnU-Net centre"], loc="lower center", ncol=2, fontsize=8,
               frameon=False)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)
