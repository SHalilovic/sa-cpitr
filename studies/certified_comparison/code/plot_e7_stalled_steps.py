#!/usr/bin/env python3
"""Figure E7: accepted steps with and without an exhausted refinement budget.

Reads results/e7_stalled_steps.csv (run e7_gate_stall_audit.py first) and
writes figures/e7_stalled_steps.pdf: for every accepted step of the
SA-CPITR and CPITR runs (C1-C6), the certified ratio rho_hat used by the
acceptance test against the true ratio rho_true of the audit.  Filled
markers: the gradient gate held at the center; open markers: it stalled
(refinement budget exhausted).  The descent theorem asks rho_true >= eta_1
(dotted line) at every accepted step; it does not use the gate.
"""
import csv
import os

import numpy as np

import common
import plot_style as ps
from plot_style import plt


def main():
    ps.setup()
    rows = [r for r in csv.DictReader(open(os.path.join(common.RESULTS, "e7_stalled_steps.csv")))
            if r["accepted"] == "True" and r["rho_true"] not in ("", "None")]
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    cases = ["C1", "C2", "C3", "C4", "C5", "C6"]
    cols = [ps.BLUE, ps.ORANGE, ps.AQUA, ps.YELLOW, ps.MAGENTA, ps.GREEN]
    from matplotlib.lines import Line2D
    handles, labels = [], []
    for c, col, mk in zip(cases, cols, ps.MARKERS):
        for stall in (False, True):
            sel = [r for r in rows if r["case"] == c and (r["stall"] == "True") == stall]
            if not sel:
                continue
            xs = [float(r["rho_certified"]) for r in sel]
            ys = [float(r["rho_true"]) for r in sel]
            ax.scatter(xs, ys, s=28, marker=mk, zorder=3,
                       facecolor="white" if stall else col, edgecolor=col, linewidth=1.1)
        handles.append(Line2D([], [], marker=mk, ls="", markerfacecolor=col, markeredgecolor=col, markersize=5))
        labels.append(c)
    ax.plot([0, 1.1], [0, 1.1], color=ps.GREY, lw=0.8, zorder=1)
    ax.text(0.62, 0.66, r"$\rho_k=\hat\rho_k$", fontsize=6.5, color=ps.INK2, rotation=0)
    ax.axhline(0.1, color=ps.INK2, lw=0.9, ls=":", zorder=1)
    ax.text(0.605, 0.125, r"$\eta_1=0.1$", fontsize=6.5, color=ps.INK2)
    ax.set_xlim(0.6, 1.03)
    ax.set_ylim(0.0, 1.1)
    ax.set_xlabel(r"certified ratio $\hat\rho_k$")
    ax.set_ylabel(r"true ratio $\rho_k$")
    handles += [Line2D([], [], marker="o", ls="", markerfacecolor=ps.INK2, markeredgecolor=ps.INK2, markersize=5),
                Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=ps.INK2, markersize=5)]
    labels += ["gate held", "gate stalled"]
    ax.legend(handles, labels, loc="center right", ncol=2, fontsize=6.5, handletextpad=0.2, columnspacing=0.6)
    n_st = sum(r["stall"] == "True" for r in rows)
    ax.set_title(f"{len(rows)} accepted steps, {n_st} after a stalled gate", loc="left", fontsize=8)
    ps.save(fig, os.path.join(common.FIGURES, "e7_stalled_steps.pdf"))


if __name__ == "__main__":
    main()
