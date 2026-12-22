#!/usr/bin/env python3
"""Results figure of the main text (three panels).

  (a) certified bound chi_theta + eta_g at the returned control, per case
      and arm (frozen surrogate, CPITR, SA-CPITR): bar = seed 0, whisker =
      range over the seeds, number above the SA-CPITR bar = solve events of
      seed 0; dotted line = tolerance.  C6 is an extension (its bar is the
      diagnostic on the inner set) and is set apart by a dotted separator.
  (b) C4: returned controls against the reference optimal control;
  (c) C4: predicted states with their certified pointwise error bands and a
      zoom inset (panels (c) and (d) of the C4 ground-truth figure, drawn by
      figures/gt_panels.py at main-text size).
CPITR is drawn in the lighter blue style.C_BASE_LIGHT.

Inputs (read-only):
    <data>/ablation/ablation_runs.csv          (studies "seeds" and "frozen")
    <data>/derived/ground_truth/case4.json, case4_bands.json
Output: <out>/fig_results.pdf

Usage, from the root of the supplement:
    python figures/fig_results.py
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gt_panels as P
from style import C_BASE_LIGHT, C_FROZEN, C_SA, C_TRUTH, C_ANCHOR, C_TOL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TOL = 1e-4          # certification tolerance of the campaign
CASES = ["case1_poisson2d_scalarA", "case2_heat1d_twoparam", "case3_semilinear1d",
         "case4_wave_spline", "case5_burgers_budget_gap", "case6_state_constraint"]
CL = ["C1", "C2", "C3", "C4", "C5", "C6"]

RC = {"font.family": "serif", "font.size": 8, "axes.labelsize": 8,
      "axes.titlesize": 8.5, "legend.fontsize": 6.8, "xtick.labelsize": 7,
      "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
      "lines.linewidth": 1.2}


def arm_of(tag):
    """Arm of an ablation run from its tag (None for other runs)."""
    if tag.startswith("sa_"): return "SA"
    if tag.startswith("base_"): return "base"
    if tag.startswith("frozen_s"): return "frozen"
    return None


def load_seed_runs(path):
    """The seed study and the frozen-surrogate runs of the ablation table."""
    D = pd.read_csv(path)
    S = D[D.study.isin(["seeds", "frozen"])].copy()
    S["arm"] = S.tag.map(arm_of)
    return S[S.arm.notna()]


def stats(S, a, case):
    """(seed-0 bound, min over seeds, max over seeds, seed-0 solve events)."""
    g = S[(S.arm == a) & (S.case == case)]
    b0 = float(g[g.seed == 0].returned_bound.iloc[0])
    return b0, float(g.returned_bound.min()), float(g.returned_bound.max()), int(g[g.seed == 0].solves.iloc[0])


def shrink_legend(ax, fs, **kw):
    """Re-create the legend of ax with a smaller font and tighter spacing."""
    leg = ax.get_legend()
    h, lab = leg.legend_handles, [t.get_text() for t in leg.get_texts()]
    leg.remove()
    return ax.legend(h, lab, fontsize=fs, handlelength=1.6, labelspacing=0.25,
                     borderpad=0.3, handletextpad=0.4, framealpha=0.9, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"),
                    help="output folder")
    A = ap.parse_args(argv)
    S = load_seed_runs(os.path.join(A.data, "ablation", "ablation_runs.csv"))
    gt = os.path.join(A.data, "derived", "ground_truth")
    with open(os.path.join(gt, "case4.json")) as f:
        D = json.load(f)
    with open(os.path.join(gt, "case4_bands.json")) as f:
        D["bands"] = json.load(f)
    D["ctrl_label"] = r"$z(1/2,t)$"   # the load z(x,t) = g(t) sin(pi x) at x = 1/2

    plt.rcParams.update(RC)
    P.set_cpitr_colour(C_BASE_LIGHT, 0.85)
    fig = plt.figure(figsize=(7.0, 2.5))
    Y0, H = 0.17, 0.70
    ax_a = fig.add_axes([0.07, Y0, 0.27, H])
    ax_b = fig.add_axes([0.405, Y0, 0.26, H])
    ax_c = fig.add_axes([0.735, Y0, 0.26, H])

    # ---------------- (a) certified bound at the returned control ----------
    ax = ax_a
    xx = np.arange(len(CASES)); w = 0.26
    spec = [("frozen", -w, C_FROZEN, "frozen\nsurrogate"),
            ("base", 0.0, C_BASE_LIGHT, "CPITR"),
            ("SA", w, C_SA, "SA-CPITR")]
    for a, off, col, lab in spec:
        for i, case in enumerate(CASES):
            b0, lo, hi, ns = stats(S, a, case)
            ax.bar(xx[i] + off, b0, width=w * 0.92, color=col, edgecolor="none",
                   label=lab if i == 0 else None)
            ax.plot([xx[i] + off] * 2, [lo, hi], "-", color=C_TRUTH, lw=0.6, alpha=0.8)
            if a == "SA" and ns > 0:
                ax.text(xx[i] + off, hi * 2.0, f"{ns}", ha="center", va="bottom",
                        fontsize=6.2, color=C_ANCHOR)
    ax.axhline(TOL, color=C_TOL, lw=0.9, ls=":")
    ax.text(xx[-1] + 0.5, TOL * 1.3, "tol", color=C_TOL, fontsize=6.4, ha="right",
            va="bottom")
    ax.set_yscale("log"); ax.set_ylim(3e-6, 6e0)
    ax.set_xticks(xx); ax.set_xticklabels(CL[:-1] + ["C6\n(ext.)"])
    ax.set_ylabel(r"certified bound $\chi_\theta+\eta_g$ at return", fontsize=7.5)
    ax.set_title("(a) returned control", fontsize=8)
    leg = ax.legend(loc="upper center", ncol=3, frameon=False, handlelength=1.0,
                    handletextpad=0.35, columnspacing=0.8, borderpad=0.1, fontsize=6.2)
    fig.canvas.draw()                   # the C6 separator ends below the legend
    y_leg = leg.get_window_extent().transformed(ax.transAxes.inverted()).y0
    ax.axvline(len(CASES) - 1.5, ymin=0.0, ymax=y_leg - 0.04, color=C_TOL, lw=0.6, ls=":")
    ax.grid(True, axis="y", lw=0.3, alpha=0.45)

    # ---------------- (b), (c): C4 against the exact optimum ----------------
    P.panel_c(ax_b, D, inset=False)
    ax_b.set_title("(b) C4: returned controls", fontsize=8)
    shrink_legend(ax_b, 5.9, loc="lower center")

    P.panel_d(ax_c, D, ylim=(0.1075, 0.1105), rect=(0.63, 0.44, 0.35, 0.36),
              legend_loc="lower center", legend_fs=5.7)
    ax_c.set_title("(c) C4: returned states", fontsize=8)
    lo, hi = ax_c.get_ylim(); ax_c.set_ylim(lo - 0.12 * (hi - lo), hi)   # room for the legend
    for t in ax_c.get_legend().get_texts():        # shorter label, narrower box
        if t.get_text() == "exact state, returned control":
            t.set_text("exact state at return")
    for a in (ax_b, ax_c):
        a.tick_params(labelsize=7)
        a.xaxis.label.set_size(8); a.yaxis.label.set_size(8)
    for a in ax_c.child_axes:                      # the zoom inset
        a.tick_params(labelsize=5.6, length=1.5, pad=0.8)
        a.set_xticks([0.47, 0.50, 0.53])
        a.yaxis.get_offset_text().set_fontsize(5.6)

    os.makedirs(A.out, exist_ok=True)
    out = os.path.join(A.out, "fig_results.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
