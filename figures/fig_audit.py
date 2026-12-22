#!/usr/bin/env python3
"""Certificate audit figure of the main text: the certificates against the
exact values at every logged iterate of the seed-0 campaign (CPITR and
SA-CPITR, six cases).

  (a) objective certificate eta_J against the true error |J_theta - J| at
      all logged centres;
  (b) gradient certificate eta_g against the exact transfer error
      |chi_theta - chi| at the C1-C5 centres (the C6 criticality refers
      to the inner set and is not comparable);
  (c) predicted against true decrease at the accepted steps.
Everything below the diagonal in (a), (b) is a certificate that held; the
shaded region above it would be a violated certificate.  Marker = case,
colour = arm.  Pure post-processing.

Inputs (read-only):
    <data>/derived/ground_truth/case1.json ... case6.json
    <data>/derived/checks/theory_audit.json      (accepted steps)
Output: <out>/fig_audit.pdf

Usage, from the root of the supplement:
    python figures/fig_audit.py
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style import C_SA, C_BASE_LIGHT, C_ANCHOR, C_TRUTH, rc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CASES = ["case1", "case2", "case3", "case4", "case5", "case6"]
LAB = {"case1": "C1", "case2": "C2", "case3": "C3", "case4": "C4", "case5": "C5", "case6": "C6"}
MARK = {"case1": "o", "case2": "s", "case3": "^", "case4": "D", "case5": "v", "case6": "P"}
COL = {"sa": C_SA, "cpitr": C_BASE_LIGHT}


def load(data):
    G = {}
    for c in CASES:
        with open(os.path.join(data, "derived", "ground_truth", f"{c}.json")) as f:
            G[c] = json.load(f)
    with open(os.path.join(data, "derived", "checks", "theory_audit.json")) as f:
        A = json.load(f)
    return G, A


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"),
                    help="output folder")
    a = ap.parse_args(argv)
    G, A = load(a.data)
    rc()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.05))
    nJ = ng = ns = 0
    for c in CASES:
        for arm in ("cpitr", "sa"):
            it = G[c]["arms"][arm]["iters"]
            eJ = np.array([r["eJ"] for r in it]); tJ = np.array([abs(r["Jth"] - r["J_true"]) for r in it])
            eg = np.array([r["eg"] for r in it]); tg = np.array([abs(r["chi_th"] - r["chi_true"]) for r in it])
            kw = dict(marker=MARK[c], color=COL[arm], s=16, lw=0.5, edgecolor="white", alpha=0.9, zorder=5)
            axs[0].scatter(eJ, np.maximum(tJ, 1e-16), **kw); nJ += len(it)
            if c != "case6":            # C6: chi_theta refers to the inner set, not comparable
                axs[1].scatter(eg, np.maximum(tg, 1e-16), **kw); ng += len(it)
    for arm_rec in A:
        col = COL[arm_rec["arm"]]
        st = arm_rec["steps"]
        pred = np.array([s["pred"] for s in st]); dec = np.array([s["rho_true"] * s["pred"] for s in st])
        axs[2].scatter(pred, dec, marker=MARK[arm_rec["case"]], color=col, s=16, lw=0.5, edgecolor="white", alpha=0.9, zorder=5)
        ns += len(st)
    # diagonals and guides
    for ax, lo, hi in [(axs[0], 1e-9, 1e0), (axs[1], 1e-8, 1e0), (axs[2], 1e-9, 1e1)]:
        x = np.array([lo, hi])
        ax.plot(x, x, color=C_TRUTH, lw=0.9, zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.grid(True, which="major", lw=0.3, alpha=0.4)
        ax.tick_params(labelsize=7)
    axs[0].fill_between([1e-9, 1e0], [1e-9, 1e0], [1e0, 1e0], color=C_ANCHOR, alpha=0.06, lw=0, zorder=1)
    axs[1].fill_between([1e-8, 1e0], [1e-8, 1e0], [1e0, 1e0], color=C_ANCHOR, alpha=0.06, lw=0, zorder=1)
    axs[0].text(2e-9, 3e-1, "certificate\nviolated", fontsize=6.5, color=C_ANCHOR, va="top")
    axs[1].text(2e-8, 3e-1, "certificate\nviolated", fontsize=6.5, color=C_ANCHOR, va="top")
    axs[0].set_xlabel(r"certificate $\hat\eta_J(c_k)$"); axs[0].set_ylabel(r"true error $|J_\theta(c_k)-\widehat J(c_k)|$")
    axs[1].set_xlabel(r"certificate $\hat\eta_g(c_k)$"); axs[1].set_ylabel(r"true error $|\chi_\theta(c_k)-\chi(c_k)|$")
    axs[2].set_xlabel(r"predicted decrease $\mathrm{pred}_k$"); axs[2].set_ylabel(r"true decrease $\widehat J(c_k)-\widehat J(c_{k+1})$")
    axs[0].set_title(f"(a) objective, {nJ} centers", fontsize=8, loc="left")
    axs[1].set_title(f"(b) criticality, {ng} centers", fontsize=8, loc="left")
    axs[2].set_title(f"(c) descent, {ns} accepted steps", fontsize=8, loc="left")
    # legend: cases by marker (grey), arms by colour
    h = [Line2D([], [], marker=MARK[c], color="#777777", ls="", ms=4, label=LAB[c]) for c in CASES]
    h += [Line2D([], [], marker="o", color=COL["sa"], ls="", ms=4, label="SA-CPITR"),
          Line2D([], [], marker="o", color=COL["cpitr"], ls="", ms=3, label="CPITR")]
    for hh in h:
        hh.set_markersize(3)
    axs[2].legend(handles=h, ncol=2, fontsize=5.2, loc="upper left", frameon=True,
                  handletextpad=0.1, columnspacing=0.5, borderpad=0.25,
                  labelspacing=0.2, handlelength=1.0, borderaxespad=0.3)
    fig.tight_layout(w_pad=1.0)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "fig_audit.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out, "centers", nJ, ng, "steps", ns)


if __name__ == "__main__":
    main()
