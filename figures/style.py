"""Shared style of the ground-truth figures: the paper's colour scheme, the
layered line styles, the rc settings, shaded tubes and zoom insets.

Imported by figures/gt_panels.py (the panel code of the per-case
ground-truth figures), figures/fig_results.py and figures/fig_audit.py.
This module draws nothing by itself.

Layering rule for overlapping curves: the exact solution is drawn first,
thick, solid and dark; every method curve is drawn on top of it, thinner,
dashed or semi-transparent, so the curves behind stay visible where they
coincide.  Bands are shaded with thin edge lines, so a band narrower than a
line width still leaves two visible edges; where it is narrower than that,
a zoom inset shows it.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

# ---- paper colour scheme -------------------------------------------------
C_SA = "#2E8B57"       # SA-CPITR (solver-assisted)
C_BASE = "#0F7C8A"     # CPITR, the certified solver-free method (budget 0)
C_BASE_LIGHT = "#4AA8CB"   # CPITR in the main-text figures (separates from C_SA)
C_FROZEN = "#9aa3ad"   # frozen offline surrogate
C_TRUTH = "#444444"    # exact / reference solution
C_TUBE = "#D9781E"     # certificates / certified bands
C_ANCHOR = "#C0392B"   # solver / anchor events
C_BOX = "#3B528B"      # training box of the surrogate
C_TOL = "#6c757d"      # tolerance line

# ---- layered line styles -------------------------------------------------
# truth underneath, methods on top (thinner / dashed / transparent)
STY = {
    # above the shaded bands (zorder 3-4), below every method curve
    "truth":  dict(color=C_TRUTH, lw=2.4, ls="-", alpha=0.9, zorder=4.5),
    "frozen": dict(color=C_FROZEN, lw=1.3, ls=(0, (5, 1.6, 1, 1.6)),
                   alpha=0.95, zorder=4),
    "cpitr":  dict(color=C_BASE, lw=1.6, ls="-", alpha=0.55, zorder=5),
    "sa":     dict(color=C_SA, lw=1.1, ls=(0, (4, 2)), alpha=1.0, zorder=6),
}
# the same in insets: everything thinner, truth still underneath
STY_IN = {k: dict(v, lw=max(0.7, 0.55 * v["lw"])) for k, v in STY.items()}
# in a zoom inset the bands fill the frame, so the exact curve goes on top,
# thin and solid, where it can be checked against the band edges
STY_IN["truth"] = dict(STY["truth"], lw=0.9, alpha=1.0, zorder=8)


def rc():
    """Font sizes of the ground-truth figures (Computer Modern mathtext)."""
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9,
                         "axes.labelsize": 8.5, "legend.fontsize": 7.0,
                         "mathtext.fontset": "cm"})


def tube(ax, x, center, hw, color=C_TUBE, alpha=0.35, edge=True,
         label=None, zorder=3):
    """Shaded band center +- hw with thin edge lines."""
    lo, hi = center - hw, center + hw
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0,
                    zorder=zorder, label=label)
    if edge:
        ax.plot(x, lo, color=color, lw=0.45, alpha=0.9, zorder=zorder)
        ax.plot(x, hi, color=color, lw=0.45, alpha=0.9, zorder=zorder)


def zoom(ax, rect, xlim, ylim, draw, logy=False, ticks=True):
    """Zoom inset: `draw(axi)` re-draws the content, then the window is set.

    rect  : inset position in axes fraction [x0, y0, w, h]
    ticks : False removes the inset's tick marks and labels
    """
    axi = ax.inset_axes(rect)
    draw(axi)
    if logy:
        axi.set_yscale("log")
    axi.set_xlim(*xlim)
    axi.set_ylim(*ylim)
    axi.tick_params(labelsize=6, length=2, pad=1)
    if not ticks:
        axi.set_xticks([]); axi.set_yticks([])
    for s in axi.spines.values():
        s.set_edgecolor("#777777"); s.set_linewidth(0.7)
    ax.indicate_inset_zoom(axi, edgecolor="#777777", alpha=0.8, lw=0.7)
    return axi


def window_for_curves(x, curves, x0, dx, pad=0.25, min_half=1e-12):
    """Zoom window around x0 that just contains the given curves."""
    m = (x >= x0 - dx) & (x <= x0 + dx)
    vals = np.concatenate([np.asarray(c)[m] for c in curves])
    lo, hi = float(vals.min()), float(vals.max())
    half = max(0.5 * (hi - lo) * (1 + 2 * pad), min_half)
    mid = 0.5 * (hi + lo)
    return (x0 - dx, x0 + dx), (mid - half, mid + half)


def clamp_window(ax_lim, lim, min_frac=0.02, margin=0.05):
    """Intersect a proposed zoom window with the parent axes' own view
    limits (plus a small margin), so an inset can only zoom in, never out.

    Without this, a window larger than the parent view would make
    indicate_inset_zoom draw its connector lines to a rectangle outside the
    parent axes, i.e. across neighbouring panels.  `min_frac` is a floor on
    the window height as a fraction of the parent's y-span."""
    alo, ahi = ax_lim
    lo, hi = lim
    if not (np.isfinite(alo) and np.isfinite(ahi)) or ahi <= alo:
        return lim
    span = ahi - alo
    lo = max(lo, alo - margin * span)
    hi = min(hi, ahi + margin * span)
    if hi <= lo:
        mid = 0.5 * (alo + ahi)
        half = 0.5 * min_frac * span
        return mid - half, mid + half
    if hi - lo < min_frac * span:
        mid = 0.5 * (lo + hi)
        half = 0.5 * min_frac * span
        lo, hi = mid - half, mid + half
        lo, hi = max(lo, alo - margin * span), min(hi, ahi + margin * span)
    return lo, hi
