"""Where the tolerance sits: certification frontier and certified balls.

Produces (in --out):
  fig_frontier.pdf
    (a) fraction of the seed-study runs on C1-C5 (25 runs per arm) whose
        returned bound chi_theta + eta_g is at or below a tolerance t, as a
        function of t, for the frozen surrogate (its logged bound), CPITR and
        SA-CPITR.  This is the a-posteriori certificate evaluated at the
        returned point; the runs themselves were driven with tol = 1e-4, so
        the curve is read off the logs, not re-run per tolerance.
    (b) C2 in coefficient space: the certified balls ||c - c*|| <= d around
        the returned controls of CPITR (gap certificate, d = 8.7e-3) and of
        SA-CPITR (d = 5.6e-4), with the exact optimum c* = (5, 2) and the
        returned points of the frozen surrogate (5 seeds).

Inputs (read only; numpy/pandas/matplotlib, no torch):
  <data>/ablation/ablation_runs.csv   one row per ablation run
  <data>/ablation/c2_controls.json    returned C2 controls of the seed-study runs

Usage, from the root of the supplement:
    python figures/fig_frontier.py
    python figures/fig_frontier.py --data data --out results/figures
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
from matplotlib.patches import Circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

C_SUR = "#0f7c8a"; C_ANC = "#c0392b"; C_CERT = "#d9781e"; C_TR = "#2f5fbf"
C_OK = "#2e8b57"; C_TRUTH = "#444444"; C_TOL = "#6c757d"; C_FROZEN = "#9aa3ad"
TOL = 1e-4
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8.5, "legend.fontsize": 6.8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.2,
})

# Certified distances ||c - c*|| <= d of the C2 seed-0 runs, from the gap
# certificate at the returned point (CPITR: base_s0_case2, SA-CPITR: sa_s0_case2).
D_CPITR, D_SA = 8.712e-3, 5.594e-4


def arm(tag):
    """'SA', 'base' (CPITR), 'frozen' or None, from the run tag."""
    if tag.startswith("sa_"): return "SA"
    if tag.startswith("base_"): return "base"
    if tag.startswith("frozen_s"): return "frozen"
    return None


def fig_frontier(D, C2, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), gridspec_kw=dict(width_ratios=[1.35, 1.0], wspace=0.35))

    # ---- (a) certification frontier -----------------------------------
    ax = axes[0]
    S = D[D.study.isin(["seeds", "frozen"])].copy(); S["arm"] = S.tag.map(arm); S = S[S.arm.notna()]
    S = S[S.case != "case6_state_constraint"]          # C1-C5
    ts = np.logspace(-6, -1.3, 400)
    for a, col, lab, ls in [("frozen", C_FROZEN, "frozen surrogate\n(logged bound)", "-"),
                            ("base", C_SUR, "CPITR", "-"),
                            ("SA", C_OK, "SA-CPITR\n(budget 5)", "-")]:
        b = S[S.arm == a].returned_bound.values
        frac = [(b <= t).mean() for t in ts]
        ax.semilogx(ts, frac, ls, color=col, label=lab)
    ax.axvline(TOL, color=C_TOL, lw=0.9, ls=":")
    ax.text(TOL * 1.15, 0.04, "tol used", color=C_TOL, fontsize=6.6)
    ax.set_xlabel(r"tolerance $t$")
    ax.set_ylabel(r"fraction of runs with $\chi_\theta+\eta_g \leq t$")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("(a) certification frontier (C1\u2013C5, 25 runs per arm)")
    ax.legend(loc="upper left", frameon=False, handlelength=1.1, handletextpad=0.45,
              labelspacing=0.45, borderaxespad=0.1, fontsize=6.4)
    ax.grid(True, lw=0.3, alpha=0.45)

    # ---- (b) certified balls in coefficient space (C2) ----------------
    ax = axes[1]
    cs = (5.0, 2.0)
    d_base, d_sa = D_CPITR, D_SA
    cb = C2["base_s0_case2"]["c_final"]; ca = C2["sa_s0_case2"]["c_final"]
    ax.add_patch(Circle(cb, d_base, facecolor=C_SUR, alpha=0.18, edgecolor=C_SUR, lw=1.0))
    ax.add_patch(Circle(ca, d_sa, facecolor=C_OK, alpha=0.35, edgecolor=C_OK, lw=1.0))
    for k in range(5):
        c = C2[f"frozen_s{k}_case2"]["c_final"]
        ax.plot(c[0], c[1], "s", ms=3.6, mfc=C_FROZEN, mec="none", label="frozen surrogate (5 seeds)" if k == 0 else None)
    ax.plot(cb[0], cb[1], "o", ms=3.2, color=C_SUR, label="CPITR: returned $c$")
    ax.plot(ca[0], ca[1], "o", ms=3.2, color=C_OK, label="SA-CPITR: returned $c$")
    ax.plot(cs[0], cs[1], "*", ms=8, color=C_TRUTH, mec="white", mew=0.4, label=r"$c^\star=(5,2)$")
    ax.text(cb[0] + 0.0105, cb[1] + 0.0025, r"CPITR: certified $\|c-c^\star\| \leq 8.7\cdot10^{-3}$",
            fontsize=6.0, color=C_SUR, ha="left", va="bottom")
    ax.text(ca[0] + 0.0105, ca[1] - 0.0025, r"SA-CPITR: certified $\leq 5.6\cdot10^{-4}$", fontsize=6.0,
            color=C_OK, ha="left", va="top")
    ax.set_xlim(4.94, 5.075); ax.set_ylim(1.975, 2.055)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("$c_1$"); ax.set_ylabel("$c_2$")
    ax.set_title("(b) C2: what each certificate localizes")
    ax.legend(loc="upper left", frameon=False, fontsize=6.0, handletextpad=0.3, borderpad=0.1)
    ax.grid(True, lw=0.3, alpha=0.45)

    path = os.path.join(out, "fig_frontier.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement (default: ROOT/data)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"),
                    help="output folder (default: ROOT/results/figures)")
    A = ap.parse_args(argv)
    os.makedirs(A.out, exist_ok=True)
    D = pd.read_csv(os.path.join(A.data, "ablation", "ablation_runs.csv"))
    with open(os.path.join(A.data, "ablation", "c2_controls.json")) as f:
        C2 = json.load(f)
    print("wrote", fig_frontier(D, C2, A.out))


if __name__ == "__main__":
    main()
