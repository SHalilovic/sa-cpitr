#!/usr/bin/env python3
"""Figure 3 of the paper: cost and control dimension.

  (a) PDE solves until the certified stop chi_a + eta_g^a <= tol on C1-C5: SA-CPITR (campaign,
      seed 0) against the optimizer of the reference optima (SLSQP) stopped by the same test, with
      tangent (1 + p solves per gradient) and adjoint (2 per gradient) counts
      (studies/certified_comparison/results/e2_classical_certified.csv).
  (b) C2 with p sine modes: bound at the returned control / tol against p for CPITR and SA-CPITR,
      three seeds; filled = certified (certifying bound), open = not certified (reported bound
      chi_theta + eta_g); diamonds at 8^ddagger: p = 8 with the larger network; red: PDE solves per
      certified SA-CPITR run (studies/control_dimension/results/b1_runs.csv, b5_runs.csv).

Writes results/figures/fig_cost_scaling.pdf and the plotted values fig_cost_scaling_data.csv.
"""
import argparse, csv, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import C_SA, C_BASE_LIGHT, C_TRUTH, C_ANCHOR, C_TOL

RC = {"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
      "legend.fontsize": 6.8, "xtick.labelsize": 7, "ytick.labelsize": 7,
      "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2}
SA_SOLVES = {"C1": 0, "C2": 3, "C3": 0, "C4": 13, "C5": 17}     # Table 2 of the paper (campaign, seed 0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ST = os.path.join(ROOT, "studies")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--e2", default=os.path.join(ST, "certified_comparison", "results", "e2_classical_certified.csv"))
    ap.add_argument("--psweep", default=os.path.join(ST, "control_dimension", "results", "b1_runs.csv"))
    ap.add_argument("--capacity", default=os.path.join(ST, "control_dimension", "results", "b5_runs.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"))
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    out_pdf = os.path.join(A.out, "fig_cost_scaling.pdf")
    out_csv = os.path.join(A.out, "fig_cost_scaling_data.csv")
    rows = []
    for r in csv.DictReader(open(A.e2)):
        if r["optimizer"] == "SLSQP" and r["stopping"].startswith("certified") and r["case"] in SA_SOLVES:
            rows.append(dict(panel="a", case=r["case"], series="SLSQP tangent", value=int(r["solves_tangent_convention"])))
            rows.append(dict(panel="a", case=r["case"], series="SLSQP adjoint", value=int(r["solves_adjoint_convention"])))
            rows.append(dict(panel="a", case=r["case"], series="SA-CPITR", value=SA_SOLVES[r["case"]]))
    for r in csv.DictReader(open(A.psweep)):
        p = int(r["p"]); src = r["source"]; arm = r["arm"]
        if arm == "base" and src == "september": series = "solver-free"
        elif arm == "sa" and (src == "v2 (fix)" or (src == "september" and p == 2)): series = "SA-CPITR"
        else: continue
        cert = r["certified"] == "True"
        b = float(r["certifying_bound_over_tol"] if cert else r["reported_returned_bound_over_tol"])
        rows.append(dict(panel="b", case=f"p{p}", series=series, value=b, seed=int(r["seed"]), certified=cert,
                         pde_solves=int(r["pde_solves"]), source=src))
    for r in csv.DictReader(open(A.capacity)):
        series = {"base": "solver-free", "sa": "SA-CPITR"}[r["arm"]]
        cert = r["certified"] == "True"
        b = float(r["certifying_bound_over_tol"] if cert else r["reported_returned_bound_over_tol"])
        rows.append(dict(panel="b", case="p8 larger network", series=series, value=b, seed=int(r["seed"]),
                         certified=cert, pde_solves=int(r["pde_solves"]), source=r["source"]))
    keys = ["panel", "case", "series", "value", "seed", "certified", "pde_solves", "source"]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(7.0, 2.05))
    ax_a = fig.add_axes([0.075, 0.19, 0.40, 0.66]); ax_b = fig.add_axes([0.585, 0.19, 0.40, 0.66])
    # (a)
    ax = ax_a; cases = list(SA_SOLVES); xx = np.arange(len(cases)); w = 0.26
    def val(c, s): return [r["value"] for r in rows if r["panel"] == "a" and r["case"] == c and r["series"] == s][0]
    for i, c in enumerate(cases):
        t, a, s = val(c, "SLSQP tangent"), val(c, "SLSQP adjoint"), val(c, "SA-CPITR")
        ax.bar(xx[i] - w, t, w * 0.92, color=C_TRUTH, edgecolor="none")
        ax.bar(xx[i], a, w * 0.92, color="white", edgecolor=C_TRUTH, hatch="//////", lw=0.6)
        if s > 0: ax.bar(xx[i] + w, s, w * 0.92, color=C_SA, edgecolor="none")
        for x0, v, col in ((xx[i] - w, t, C_TRUTH), (xx[i], a, C_TRUTH), (xx[i] + w, s, C_SA)):
            ax.text(x0, v + 4, str(v), ha="center", va="bottom", fontsize=5.6, color=col)
    ax.set_ylim(0, 360); ax.set_xticks(xx); ax.set_xticklabels(cases)
    ax.set_ylabel("PDE solves to the certified stop", fontsize=7.5)
    ax.set_title("(a) matched stopping test", fontsize=8)
    ax.legend(handles=[Patch(color=C_TRUTH, label="SLSQP, tangent"),
                       Patch(facecolor="white", edgecolor=C_TRUTH, hatch="//////", label="SLSQP, adjoint"),
                       Patch(color=C_SA, label="SA-CPITR")], loc="upper left", frameon=False,
              fontsize=6.2, handlelength=1.2, handletextpad=0.4, borderpad=0.1, labelspacing=0.25)
    ax.grid(True, axis="y", lw=0.3, alpha=0.45)
    # (b)
    ax = ax_b; P = [2, 4, 8, 16]
    XC = {f"p{p}": math.log2(p) for p in P}; XC["p8 larger network"] = 3.45      # group centres
    MK = {"p8 larger network": "D"}                                              # diamonds for 8^ddagger
    for series, col, dx in (("solver-free", C_BASE_LIGHT, -0.09), ("SA-CPITR", C_SA, 0.09)):
        for r in rows:
            if r["panel"] != "b" or r["series"] != series: continue
            x = XC[r["case"]] + dx + 0.035 * (r["seed"] - 1); mk = MK.get(r["case"], "o")
            ax.plot([x], [r["value"]], mk, ms=3.8 if mk == "o" else 3.3, color=col,
                    mfc=col if r["certified"] else "white", mec=col, mew=1.0)
    for case, xc in XC.items():
        n = sorted({r["pde_solves"] for r in rows if r["panel"] == "b" and r["series"] == "SA-CPITR" and r["case"] == case and r["certified"]})
        if n: ax.text(xc + 0.09, 1.25e-3, str(n[0]) if len(n) == 1 else f"{n[0]}\u2013{n[-1]}", ha="center", va="bottom", fontsize=6.2, color=C_ANCHOR)
    ax.axhline(1.0, color=C_TOL, lw=0.9, ls=":"); ax.text(math.log2(16) + 0.45, 1.25, "tol", color=C_TOL, fontsize=6.4, ha="right", va="bottom")
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1e4); ax.set_xlim(0.6, 4.45)
    ax.set_xticks([math.log2(p) for p in P] + [XC["p8 larger network"]])
    ax.set_xticklabels([str(p) for p in P] + ["$8^\\ddagger$"])
    ax.set_xlabel("control dimension $p$ (C2 with $p$ sine modes)", fontsize=7.5)
    ax.set_ylabel("bound at return / tol", fontsize=7.5)
    ax.set_title("(b) control dimension", fontsize=8)
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=C_BASE_LIGHT, ms=3.8, label="CPITR"),
                       Line2D([], [], marker="o", ls="none", color=C_SA, ms=3.8, label="SA-CPITR"),
                       Line2D([], [], marker="o", ls="none", color=C_TOL, mfc="white", ms=3.8, label="not certified"),
                       Line2D([], [], marker="D", ls="none", color=C_TOL, ms=3.3, label="larger network")],
              loc="upper left", frameon=False, fontsize=6.2, handletextpad=0.3, borderpad=0.1, labelspacing=0.25)
    ax.grid(True, axis="y", lw=0.3, alpha=0.45)
    fig.savefig(out_pdf, bbox_inches="tight"); print("wrote", out_pdf, out_csv)


if __name__ == "__main__":
    main()
