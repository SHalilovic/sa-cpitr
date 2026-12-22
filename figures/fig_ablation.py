"""Figures of the 240-run ablation study.

Produces (in --out):
  fig_ablation.pdf  C1-C5 (C6 is reported separately in the text), with a run
                    counted as certified when its returned bound
                    chi_theta + eta_g is at or below tol = 1e-4:
                    (a) paired dominance: returned bound of SA-CPITR against
                        CPITR on the paired runs of the seed, width, training
                        and rescue studies, coloured by the solves spent;
                    (b) capacity sweep and (c) training-budget sweep: cases
                        certified per arm, with the solves SA-CPITR spent;
                    (d) whether a spent solve certified the run, for the
                        gradient anchor (terminal) and the state anchor
                        (recentering).
  fig_frozen.pdf    all 240 runs (C1-C6):
                    (a) the frozen surrogate's silent failure: chi_theta
                        against the certified bound at its stopping point;
                    (b) the observed step curvature kappa_hat^s of every
                        stepping run, and kappa_hat^C = 0 in all runs.

Input (read only; numpy/pandas/matplotlib, no torch):
  <data>/ablation/ablation_runs.csv   one row per ablation run

Usage, from the root of the supplement:
    python figures/fig_ablation.py
    python figures/fig_ablation.py --data data --out results/figures
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- palette
# shared with the overview figure and the other result figures
C_CTRL = "#3b528b"     # control
C_SUR = "#0f7c8a"      # teal:   surrogate quantities
C_ANC = "#c0392b"      # red:    solver / anchor
C_CERT = "#d9781e"     # orange: certificate
C_TR = "#2f5fbf"       # blue:   trust region
C_OK = "#2e8b57"       # green:  certified / accepted
C_TRUTH = "#444444"    # gray:   truth
C_TOL = "#6c757d"      # gray:   tolerance

TOL = 1e-4

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.2,
})

CASE_LABEL = {
    "case1_poisson2d_scalarA": "C1", "case2_heat1d_twoparam": "C2",
    "case3_semilinear1d": "C3", "case4_wave_spline": "C4",
    "case5_burgers_budget_gap": "C5", "case6_state_constraint": "C6",
}


# ------------------------------------------------------------ pairing
def _arm(tag):
    """'SA' (solve budget 5), 'base' (CPITR, budget 0) or None, from the run tag."""
    if tag.startswith("sa_") or tag.startswith("bad_sa_") or "_b5_" in tag:
        return "SA"
    if tag.startswith("base_") or tag.startswith("bad_base_") or "_b0_" in tag:
        return "base"
    return None


def _key(row):
    """(study, tag without the arm marker): identical for the two runs of a pair."""
    t = row.tag
    for pre in ("sa_", "base_", "bad_sa_", "bad_base_"):
        if t.startswith(pre):
            return (row.study, t[len(pre):])
    if "_b5_" in t:
        return (row.study, t.replace("_b5_", "_"))
    if "_b0_" in t:
        return (row.study, t.replace("_b0_", "_"))
    return (row.study, t)


def load(data):
    """-> (all 240 runs, the C1-C5 runs with the a-posteriori 'certified' flag,
    the paired SA-CPITR rows, the paired CPITR rows)."""
    full = pd.read_csv(os.path.join(data, "ablation", "ablation_runs.csv"))
    D = full[full.case != "case6_state_constraint"].copy()     # C1-C5
    D["certified"] = (D.returned_bound <= TOL).astype(int)     # returned bound <= tol
    D["arm"] = D.tag.map(_arm)
    D["key"] = D.apply(_key, axis=1)
    P = D[D.arm.notna() & D.study.isin(["seeds", "width", "offline", "rescue"])]
    sa = P[P.arm == "SA"].set_index("key")
    ba = P[P.arm == "base"].set_index("key")
    common = sa.index.intersection(ba.index)
    return full, D, sa.loc[common], ba.loc[common]


# ================================================================ fig_ablation
def fig_ablation(D, SA, BA, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.5))

    # ---- (a) paired dominance ------------------------------------------
    ax = axes[0, 0]
    lo, hi = 8e-7, 4e-2
    ax.fill_between([TOL, hi], 1e-9, TOL, color=C_OK, alpha=0.10, lw=0)
    ax.plot([lo, hi], [lo, hi], "-", color=C_TRUTH, lw=0.7, alpha=0.7)
    ax.axhline(TOL, color=C_TOL, lw=0.8, ls=":")
    ax.axvline(TOL, color=C_TOL, lw=0.8, ls=":")
    spec = [(0, C_SUR, "no solve"), (1, C_CERT, "1 solve"), (2, C_ANC, "2 solves")]
    for n, col, lab in spec:
        m = SA.solves.values == n
        ax.loglog(BA.returned_bound.values[m], SA.returned_bound.values[m], "o",
                  ms=3.4, mfc=col, mec="white", mew=0.4, alpha=0.9, label=lab)
    ax.text(2.2e-4, 1.6e-6, "SA certified,\nCPITR not", color=C_OK,
            fontsize=6.4, ha="left", va="bottom")
    ax.text(9e-7, 1.3e-4, "tol", color=C_TOL, fontsize=6.5, va="bottom")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"CPITR returned bound $\chi_\theta+\eta_g$")
    ax.set_ylabel(r"SA-CPITR returned bound")
    ax.set_title(f"(a) {len(SA)} paired runs (C1\u2013C5)")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderpad=0.2)
    ax.grid(True, which="major", lw=0.3, alpha=0.45)

    # ---- (b) capacity sweep --------------------------------------------
    ax = axes[0, 1]
    w = D[D.study == "width"].copy()
    w["arm"] = w.tag.map(_arm)
    widths = [16, 32, 64, 128]
    sa_c = [w[(w.width == x) & (w.arm == "SA")].certified.sum() for x in widths]
    ba_c = [w[(w.width == x) & (w.arm == "base")].certified.sum() for x in widths]
    sv = [w[(w.width == x) & (w.arm == "SA")].solves.sum() for x in widths]
    xx = np.arange(len(widths))
    ax.plot(xx, sa_c, "o-", color=C_OK, ms=4, label="SA-CPITR (budget 5)")
    ax.plot(xx, ba_c, "s--", color=C_TRUTH, ms=3.5, mfc="white",
            label="CPITR (budget 0)")
    for i, (s, n) in enumerate(zip(sa_c, sv)):
        ax.annotate(f"{n}", (xx[i], s), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=6.2, color=C_ANC)
    ax.set_xticks(xx); ax.set_xticklabels([str(x) for x in widths])
    ax.set_xlabel("surrogate width")
    ax.set_ylabel("cases certified (of 5)")
    ax.set_ylim(-0.4, 5.4); ax.set_yticks(range(0, 6))
    ax.set_title("(b) capacity sweep")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.4, borderpad=0.2)
    ax.grid(True, lw=0.3, alpha=0.45)

    # ---- (c) training-budget sweep -------------------------------------
    ax = axes[1, 0]
    o = D[D.study == "offline"].copy()
    o["arm"] = o.tag.map(_arm)
    scales = [0.25, 0.5, 1.0, 2.0]
    sa_c = [o[(o.offline_scale == x) & (o.arm == "SA")].certified.sum() for x in scales]
    ba_c = [o[(o.offline_scale == x) & (o.arm == "base")].certified.sum() for x in scales]
    sv = [o[(o.offline_scale == x) & (o.arm == "SA")].solves.sum() for x in scales]
    xx = np.arange(len(scales))
    ax.plot(xx, sa_c, "o-", color=C_OK, ms=4)
    ax.plot(xx, ba_c, "s--", color=C_TRUTH, ms=3.5, mfc="white")
    for i, (s, n) in enumerate(zip(sa_c, sv)):
        ax.annotate(f"{n}", (xx[i], s), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=6.2, color=C_ANC)
    ax.set_xticks(xx)
    ax.set_xticklabels([r"$\frac{1}{4}$", r"$\frac{1}{2}$", r"$1$", r"$2$"])
    ax.set_xlabel("offline training budget (relative)")
    ax.set_ylabel("cases certified (of 5)")
    ax.set_ylim(-0.4, 5.4); ax.set_yticks(range(0, 6))
    ax.set_title("(c) training-budget sweep")
    ax.text(0.02, 0.06, "red: solves spent", transform=ax.transAxes,
            fontsize=6.2, color=C_ANC)
    ax.grid(True, lw=0.3, alpha=0.45)

    # ---- (d) effectiveness of the two roles -----------------------------
    # R3 = gradient anchor (terminal), R1 = state anchor (recentering)
    ax = axes[1, 1]
    r3 = D[D.R3 >= 1]
    r1 = D[(D.R1 >= 1) & (D.R3 == 0)]
    rows = [("gradient anchor\n" + r"(E$_g$, terminal)", int(r3.certified.sum()), len(r3)),
            ("state anchor\n" + r"(E$_J$, recentering)", int(r1.certified.sum()), len(r1))]
    yy = np.arange(len(rows))[::-1]
    for y, (lab, k, n) in zip(yy, rows):
        ax.barh(y, n, height=0.44, color="#e4e7ea", edgecolor="none")
        ax.barh(y, k, height=0.44, color=C_OK, edgecolor="none")
        ax.text(n + 0.7, y, f"{k}/{n}", va="center", fontsize=7, color=C_TRUTH)
    ax.text(1.2, yy[0], "certified", va="center", ha="left", fontsize=6.6,
            color="white")
    ax.text(5.6, yy[1], "not certified", va="center", ha="left", fontsize=6.6,
            color=C_TOL)
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.set_xlabel("runs that spent the solve")
    ax.set_xlim(0, 40)
    ax.set_title("(d) did the solve certify the run?")
    ax.grid(True, axis="x", lw=0.3, alpha=0.45)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.tight_layout(pad=0.6, w_pad=1.6, h_pad=1.4)
    path = os.path.join(out, "fig_ablation.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ================================================================ fig_frozen
def fig_frozen(D, out):
    """D: all 240 runs (C1-C6)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45))

    # ---- (a) what the frozen surrogate does not know --------------------
    ax = axes[0]
    f = D[(D.study == "frozen") & (~D.tag.str.contains("w16"))]
    cases = sorted(f.case.unique())
    xx = np.arange(len(cases))
    for i, c in enumerate(cases):
        g = f[f.case == c]
        chi = g.chi_final.replace(0, np.nan).median()
        bnd = g.returned_bound.median()
        ax.plot([i, i], [chi, bnd], "-", color=C_TOL, lw=1.0, zorder=1)
        ax.plot([i], [chi], "o", ms=4.2, mfc=C_SUR, mec="white", mew=0.5, zorder=3)
        ax.plot([i], [bnd], "o", ms=4.2, mfc=C_CERT, mec="white", mew=0.5, zorder=3)
    ax.axhline(TOL, color=C_TOL, lw=0.9, ls=":")
    ax.text(len(cases) - 0.45, TOL * 1.5, "tol", color=C_TOL, fontsize=6.6,
            ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_xticks(xx); ax.set_xticklabels([CASE_LABEL[c] for c in cases])
    ax.set_ylim(1e-13, 1e-1)
    ax.set_ylabel("at the frozen stopping point")
    ax.set_title("(a) the frozen surrogate's silent failure")
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=4.2, mfc=C_SUR, mec="white",
               label=r"surrogate criticality $\chi_\theta$"),
        Line2D([], [], ls="", marker="o", ms=4.2, mfc=C_CERT, mec="white",
               label=r"certified bound $\chi_\theta+\eta_g$")],
        loc="lower left", frameon=False, handletextpad=0.1, borderpad=0.2)
    ax.grid(True, which="major", lw=0.3, alpha=0.45)

    # ---- (b) observed curvature over every stepping run ----------------
    ax = axes[1]
    studies = ["seeds", "width", "offline", "rescue", "guard"]
    S = D[D.study.isin(studies)]
    rng = np.random.default_rng(0)          # vertical jitter of the dots
    for i, st in enumerate(studies[::-1]):
        v = D[D.study == st].kappa_s_max.values
        ax.plot(v, i + (rng.random(len(v)) - 0.5) * 0.44, "o", ms=2.7,
                mfc=C_TR, mec="none", alpha=0.55)
    kmax = float(S.kappa_s_max.max())
    ax.axvline(1.0, color=C_TRUTH, lw=0.8, ls="--")
    ax.text(1.13, 2.1, r"$\kappa=1$", color=C_TRUTH, fontsize=6.4,
            va="center", rotation=90)
    ax.axvline(kmax, color=C_ANC, lw=0.9)
    ax.text(kmax * 1.13, 2.1, r"$\max\ \widehat{\kappa}=$" + f"{kmax:.2f}",
            color=C_ANC, fontsize=6.4, va="center", rotation=90)
    ax.set_xscale("log"); ax.set_xlim(6e-4, 4)
    ax.set_ylim(-1.45, 4.75)
    ax.set_yticks(range(len(studies)))
    ax.set_yticklabels([s.replace("offline", "training")
                        for s in studies[::-1]], fontsize=7)
    ax.set_xlabel(r"observed step curvature $\widehat{\kappa}^{\mathrm{s}}$"
                  "   (180 stepping runs)")
    ax.set_title(r"(b) $\widehat{\kappa}$ is finite in every run")
    ax.text(6.8e-4, -1.38, r"$\widehat{\kappa}^{\mathrm{C}}=0$ in all 240 runs:"
            " the Cauchy floor never needed curvature",
            fontsize=6.4, color=C_OK, va="bottom")
    ax.grid(True, axis="x", lw=0.3, alpha=0.45)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.tight_layout(pad=0.6, w_pad=1.8)
    path = os.path.join(out, "fig_frozen.pdf")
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
    full, D, SA, BA = load(A.data)
    print("wrote", fig_ablation(D, SA, BA, A.out))
    print("pairs", len(SA), "SA", int(SA.certified.sum()), "CPITR", int(BA.certified.sum()),
          "decided", int(((SA.certified == 1) & (BA.certified == 0)).sum()))
    print("wrote", fig_frozen(full, A.out))


if __name__ == "__main__":
    main()
