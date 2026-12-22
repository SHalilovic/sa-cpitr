"""Certified quantities along the runs of the main campaign.

Produces (in --out):
  fig_eta_decay.pdf  one anchor solve against the refinement plateau of the
                     solver-free arm, for C2, C4 and C5: eta_g and chi_theta of
                     CPITR, the demand tol - chi_theta, eta_g of SA-CPITR and
                     the anchored gradient certificate eta_g^a of its single
                     solve.
  fig_traj.pdf       one column per case C1-C6.  Top: chi_theta, eta_g and the
                     certified bound chi_theta + eta_g of SA-CPITR (solid) and
                     CPITR (dotted), with the SA-CPITR solve events.  Bottom:
                     the control function at the initial, an intermediate and
                     the final SA-CPITR iterate, against the reference optimum.

Inputs (read only; numpy/scipy/matplotlib, no torch, no PDE solve):
  <data>/derived/ANALYSIS_DATA.json       per-iteration series of the runs
                                          sa_cpitr, cpitr and cpitr_c4_cap20
                                          (written by analysis/analyze_campaign.py)
  <data>/campaign/sa_cpitr/<case>/log.csv the controls along the SA-CPITR runs
  src/solvers/reference_optima.json       the reference optima c*_ref

Usage, from the root of the supplement:
    python figures/fig_campaign.py
    python figures/fig_campaign.py --data data --out results/figures
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import BSpline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_OPTIMA = os.path.join(ROOT, "src", "solvers", "reference_optima.json")

# ---------------------------------------------------------------- palette
C_CHI = "#0f7c8a"      # teal: surrogate criticality
C_ETA = "#d9781e"      # orange: certificate
C_BND = "#444444"      # truth gray: certified bound chi+eta
C_ANC = "#c0392b"      # red: anchor
C_TOL = "#6c757d"      # gray: tolerance
C_REF = "#444444"      # truth gray, dashed: reference optimum
CTRL = ["#b0b9d3", "#6c7bb0", "#3b528b"]   # control shades: initial / intermediate / final

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.2,
})

TOL = 1e-4
CASE_DIR = {
    "case1": "case1_poisson2d_scalarA",
    "case2": "case2_heat1d_twoparam",
    "case3": "case3_semilinear1d",
    "case4": "case4_wave_spline",
    "case5": "case5_burgers_budget_gap",
    "case6": "case6_state_constraint",
}
CASE_LABEL = {
    "case1": "C1 Poisson", "case2": "C2 heat", "case3": "C3 semilinear",
    "case4": "C4 wave", "case5": "C5 Burgers", "case6": "C6 state-constr.",
}
# initial controls c_0 of the runs (the log rows hold post-iteration controls)
C0 = {"case1": [1.0], "case2": [1.0, 1.0], "case3": [0.0] * 4,
      "case4": [0.0] * 12, "case5": [0.0] * 16, "case6": [0.0] * 10}
# Anchored gradient certificate eta_g^a of the single terminal-anchor solve of
# SA-CPITR (summary.json of the sa_cpitr run: sa.r3_attempts[0].eta_g_h, to
# four digits).
ETA_G_ANCHORED = {"case2": 2.896e-13, "case4": 6.260e-9, "case5": 3.516e-7}


class Campaign:
    """The analysed series, the raw logs and the reference optima."""

    def __init__(self, data):
        self.data = data
        with open(os.path.join(data, "derived", "ANALYSIS_DATA.json")) as f:
            self.D = json.load(f)
        with open(REF_OPTIMA) as f:
            self.ref = json.load(f)

    def series(self, run, case):
        return self.D[run][case]["series"]

    def read_log(self, run, case):
        p = os.path.join(self.data, "campaign", run, CASE_DIR[case], "log.csv")
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return list(csv.DictReader(f))

    def controls_along_run(self, run, case):
        """c_0, c_1, ...: c_0 of the run, then the logged post-iteration controls."""
        rows = self.read_log(run, case)
        cs = [np.array(C0[case], float)]
        if rows is None:
            return cs
        p = len(C0[case])
        for r in rows:
            cs.append(np.array([float(r[f"c{j+1}"]) for j in range(p)]))
        return cs


# ---------------------------------------------------------------- control bases
def control_knots(p, degree=3):
    """Clamped uniform knot vector of a cubic B-spline with p coefficients on [0, 1]."""
    n_knots = p + degree + 1
    return np.concatenate([np.zeros(degree),
                           np.linspace(0.0, 1.0, n_knots - 2 * degree),
                           np.ones(degree)])


def control_function(case, c, x):
    """The control function parametrized by the coefficient vector c."""
    c = np.asarray(c, float)
    if case == "case1":
        return c[0] * np.sin(np.pi * x)          # section y=1/2 of A sin(pi x) sin(pi y)
    if case == "case2":
        return c[0] * np.sin(np.pi * x) + c[1] * np.sin(2 * np.pi * x)
    if case == "case3":
        return sum(c[k] * np.sqrt(2) * np.sin((k + 1) * np.pi * x) for k in range(4))
    # B-spline cases (C4: g(t), C5 and C6: z(x))
    p = c.size
    t = control_knots(p)
    return BSpline(t, c, 3, extrapolate=False)(x)


# ================================================================ fig_eta_decay
def fig_eta_decay(C, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    spec = [("case2", "cpitr", "C2 heat (CPITR cap 10)"),
            ("case4", "cpitr_c4_cap20", "C4 wave (CPITR cap 20)"),
            ("case5", "cpitr", "C5 Burgers (CPITR cap 10)")]
    tol = TOL
    for ax, (case, base_run, title) in zip(axes, spec):
        b = C.series(base_run, case)
        s = C.series("sa_cpitr", case)
        kb = np.array(b["k"]); ks = np.array(s["k"])
        ax.semilogy(kb, b["eta_g"], "o-", color=C_ETA, ms=3, label=r"$\eta_g$ CPITR")
        ax.semilogy(kb, b["chi"], "o-", color=C_CHI, ms=3, label=r"$\chi_\theta$ CPITR")
        demand = tol - np.array(b["chi"])
        mask = demand > 0
        ax.semilogy(kb[mask], demand[mask], "--", color=C_TOL, lw=1.0, label=r"demand $\mathrm{tol}-\chi_\theta$")
        ax.semilogy(ks, s["eta_g"], "s-", color=C_ETA, ms=3, mfc="white", label=r"$\eta_g$ SA-CPITR")
        # the solve event: eta_g drops to the anchored value
        ev = [i for i, e in enumerate(s["sa_event"]) if e]
        anch = ETA_G_ANCHORED[case]
        if ev:
            ax.semilogy([ks[ev[0]]], [anch], "*", color=C_ANC, ms=10, label=r"$\eta_g^a$ (one solve)")
            ax.annotate("", xy=(ks[ev[0]], anch), xytext=(ks[ev[0]], s["eta_g"][ev[0]]),
                        arrowprops=dict(arrowstyle="->", color=C_ANC, lw=1.0))
        ax.axhline(tol, color=C_TOL, lw=0.8, ls=":")
        ax.text(kb[-1], tol * 1.3, "tol", color=C_TOL, ha="right", va="bottom", fontsize=7)
        ax.set_title(title)
        ax.set_xlabel("iteration $k$")
        ax.set_ylim(1e-14 if case == "case2" else (1e-10 if case == "case4" else 1e-8), 1e-1)
        ax.grid(True, which="major", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("certified quantities")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    path = os.path.join(out, "fig_eta_decay.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ================================================================ fig_traj
def fig_traj(C, out):
    cases = ["case1", "case2", "case3", "case4", "case5", "case6"]
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.9))
    tol = TOL
    x = np.linspace(0, 1, 400)
    for j, case in enumerate(cases):
        ax = axes[0, j]
        for run, ls in [("sa_cpitr", "-"), ("cpitr", ":")]:
            s = C.series(run, case)
            k = np.array(s["k"])
            ax.semilogy(k, s["chi"], ls, color=C_CHI, lw=1.1)
            ax.semilogy(k, s["eta_g"], ls, color=C_ETA, lw=1.1)
            ax.semilogy(k, s["bound"], ls, color=C_BND, lw=1.1)
            if run == "sa_cpitr":
                for i, e in enumerate(s["sa_event"]):
                    if e:
                        ax.axvline(k[i], color=C_ANC, lw=0.8, ls="--")
                        ax.text(k[i] + 0.15, 2e-7, "solve", color=C_ANC, fontsize=5.5, ha="left", va="bottom", rotation=90)
        ax.axhline(tol, color=C_TOL, lw=0.8, ls=":")
        ax.set_title(CASE_LABEL[case])
        ax.set_ylim(1e-7, 1e0)
        ax.grid(True, which="major", lw=0.3, alpha=0.5)
        if j == 0:
            ax.set_ylabel(r"$\chi_\theta$, $\eta_g$, $\chi_\theta+\eta_g$")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("$k$")
        # bottom: control function
        ax = axes[1, j]
        cs = C.controls_along_run("sa_cpitr", case)
        cref = C.ref[case]["c_ref"]
        idx = [0, max(1, (len(cs) - 1) // 2), len(cs) - 1]
        labs = ["initial $c_0$", "intermediate", "final iterate"]
        for i, col, lab in zip(idx, CTRL, labs):
            ax.plot(x, control_function(case, cs[i], x), color=col, lw=1.1, label=lab)
        ax.plot(x, control_function(case, cref, x), "--", color=C_REF, lw=1.0, label="reference optimum $c^\\star$")
        ax.text(0.02, 0.96, f"$k={idx[1]}$ / $k={idx[2]}$", transform=ax.transAxes, fontsize=5.5, va="top")
        if case == "case6":
            ax.axvspan(0.4, 0.6, color="gray", alpha=0.12, lw=0)   # constrained subdomain
        ax.set_xlabel("$t$" if case == "case4" else "$x$")
        if j == 0:
            ax.set_ylabel("control function")
        ax.grid(True, lw=0.3, alpha=0.5)
        if j == 0:
            hb, lb = ax.get_legend_handles_labels()
    # legend of the top row
    hs = [Line2D([], [], color=C_CHI, label=r"$\chi_\theta$"),
          Line2D([], [], color=C_ETA, label=r"$\eta_g$"),
          Line2D([], [], color=C_BND, label=r"$\chi_\theta+\eta_g$"),
          Line2D([], [], color=C_TOL, ls=":", label="tol"),
          Line2D([], [], color="k", ls="-", label="SA-CPITR"),
          Line2D([], [], color="k", ls=":", label="CPITR")]
    fig.legend(handles=hs, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.legend(hb, lb, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    path = os.path.join(out, "fig_traj.pdf")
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
    C = Campaign(A.data)
    for path in (fig_eta_decay(C, A.out), fig_traj(C, A.out)):
        print("wrote", path)


if __name__ == "__main__":
    main()
