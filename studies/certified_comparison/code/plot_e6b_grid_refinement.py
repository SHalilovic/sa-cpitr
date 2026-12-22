#!/usr/bin/env python3
"""Figure E6b: network certificates at the returned controls under grid refinement.

Reads data/e6b_grid_refinement.json and the partial reruns
data/e6b_grid_refinement_*.json (run e6b_grid_refinement.py first) and
writes figures/e6b_grid_refinement.pdf.

(a) Relative difference of eta_g on the grid n_cert * f to its value on the
    finest grid (f = 16), for the SA-CPITR and CPITR returned controls of
    C1-C6.  It estimates the quadrature error of the in-loop certificate.
(b) The terminal quantity chi_theta + eta_g of the network certificate on
    each grid, divided by tol: a decision changes only if a curve crosses 1.
    For C3 the validated (rigorous) enclosure of the same quantity at the
    SA-CPITR returned control is marked at the right (finest validated level).
"""
import json
import os

import numpy as np

import common
import plot_style as ps
from plot_style import plt


def main():
    ps.setup()
    import glob
    D = json.load(open(os.path.join(common.DATA, "e6b_grid_refinement.json")))
    recs = [r for r in D["records"] if not r.get("skipped")]
    # partial reruns (e.g. data/e6b_grid_refinement_c5_cpitr_rerun.json) fill skipped runs
    for extra in sorted(glob.glob(os.path.join(common.DATA, "e6b_grid_refinement_*.json"))):
        for r in json.load(open(extra))["records"]:
            if not r.get("skipped") and not any(q["case"] == r["case"] and q["arm"] == r["arm"] for q in recs):
                recs.append(r)
    cases = ["case1", "case2", "case3", "case4", "case5", "case6"]
    cols = [ps.BLUE, ps.ORANGE, ps.AQUA, ps.YELLOW, ps.MAGENTA, ps.GREEN]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    for key, col, mk in zip(cases, cols, ps.MARKERS):
        for arm, ls, fill in [("sa_cpitr", "-", True), ("cpitr", "--", False)]:
            r = [q for q in recs if q["case"] == key and q["arm"] == arm]
            if not r:
                continue
            lev = r[0]["levels"]
            f = np.array([l["factor"] for l in lev])
            eg = np.array([l["eta_g"] for l in lev])
            rel = np.abs(eg[:-1] - eg[-1]) / eg[-1]
            rel = np.maximum(rel, 1e-9)
            a1.plot(f[:-1], rel, ls=ls, color=col, marker=mk, markersize=4,
                    markerfacecolor=col if fill else "white", markeredgecolor=col,
                    label=common.LABEL[key] if arm == "sa_cpitr" else None)
            b = np.array([l["bound"] for l in lev]) / common.TOL
            a2.plot(f, b, ls=ls, color=col, marker=mk, markersize=4,
                    markerfacecolor=col if fill else "white", markeredgecolor=col)
    vq = D.get("c3_validated_enclosure") or {}
    if vq:
        best = min(vq.values(), key=lambda v: v["assembled"]["bound_upper"])["assembled"]["bound_upper"]
        a2.scatter([22], [best / common.TOL], marker="*", s=60, color=ps.AQUA, edgecolor=ps.INK, linewidth=0.5,
                   zorder=4, clip_on=False)
        a2.annotate("C3, validated\nenclosure", (22, best / common.TOL), textcoords="offset points",
                    xytext=(2, -7), fontsize=6.0, ha="right", va="top", color=ps.INK2)
    a1.set_xscale("log", base=2)
    a1.set_yscale("log")
    a1.set_ylim(1e-5, 1e-1)
    a1.set_xlabel(r"refinement factor $f$ ($n_{cert}\cdot f$ points per coordinate)")
    a1.set_ylabel(r"$|\eta_g(f)-\eta_g(16)|/\eta_g(16)$")
    a1.set_title(r"(a) change of $\eta_g$ against the finest grid", loc="left")
    from matplotlib.lines import Line2D
    h, l = a1.get_legend_handles_labels()
    h += [Line2D([], [], color=ps.INK2, ls="-", marker="o", markersize=4),
          Line2D([], [], color=ps.INK2, ls="--", marker="o", markersize=4, markerfacecolor="white")]
    l += ["SA-CPITR", "CPITR"]
    a1.legend(h, l, loc="lower left", ncol=4, fontsize=6.3, handlelength=1.6, columnspacing=0.7)
    a2.axhline(1.0, color=ps.INK2, lw=0.9, ls=":")
    a2.set_xscale("log", base=2)
    a2.set_yscale("log")
    a2.set_xlim(0.8, 26)
    a2.set_ylim(0.15, 4.5)
    a2.set_xlabel(r"refinement factor $f$")
    a2.set_ylabel(r"$(\chi_\theta+\eta_g)/\mathrm{tol}$")
    a2.set_title("(b) terminal quantity on each grid", loc="left")
    fig.tight_layout(w_pad=1.0)
    ps.save(fig, os.path.join(common.FIGURES, "e6b_grid_refinement.pdf"))


if __name__ == "__main__":
    main()
