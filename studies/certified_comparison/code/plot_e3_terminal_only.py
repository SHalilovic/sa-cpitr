#!/usr/bin/env python3
"""Figure E3: terminal solver check after a frozen surrogate, against SA-CPITR.

Reads results/e3_terminal_only.csv and results/e3_terminal_only_totals.csv
(run e3_terminal_only.py first) and writes figures/e3_terminal_only.pdf.

(a) The anchored terminal quantity chi_a + eta_g^a with exact integrals at
    the returned control of each arm, C1-C5 (C5: the larger of the test at
    c_ret on the run's set and at its projection onto the exact set).  The
    check passes below the dashed line tol = 1e-4.
(b) Over C1-C5: certified designs and PDE solves of each strategy.  The
    repair runs SLSQP with the certified stopping test from the frozen
    control where the check failed (tangent and adjoint conventions).
"""
import csv
import os

import numpy as np

import common
import plot_style as ps
from plot_style import plt


def main():
    ps.setup()
    rows = list(csv.DictReader(open(os.path.join(common.RESULTS, "e3_terminal_only.csv"))))
    tot = list(csv.DictReader(open(os.path.join(common.RESULTS, "e3_terminal_only_totals.csv"))))
    cases = ["C1", "C2", "C3", "C4", "C5"]
    arms = [("frozen", "frozen surrogate", ps.ORANGE, "s"), ("cpitr", "CPITR", ps.AQUA, "^"),
            ("sa_cpitr", "SA-CPITR", ps.BLUE, "o")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw=dict(width_ratios=[1.0, 1.1]))
    x = np.arange(len(cases))
    for (arm, name, col, mk), dx in zip(arms, [-0.18, 0.0, 0.18]):
        ys = []
        for c in cases:
            r = [q for q in rows if q["case"] == c and q["arm"] == arm][0]
            b = float(r["exact_bound"])
            if c == "C5":
                b = max(float(r["c5_exact_bound_run_set"]), float(r["c5_projected_exact_bound"]))
            ys.append(b)
        a1.scatter(x + dx, ys, s=30, marker=mk, color=col, edgecolor="white", linewidth=0.6, zorder=3, label=name)
    a1.axhline(common.TOL, color=ps.INK2, lw=1.0, ls="--", zorder=2)
    a1.text(-0.45, common.TOL * 1.25, "tol", fontsize=7, color=ps.INK2, ha="left")
    a1.set_yscale("log")
    a1.set_xticks(x)
    a1.set_xticklabels(cases)
    a1.set_ylabel(r"$\chi_a+\eta_g^a$ (exact) at returned control")
    a1.set_title("(a) terminal solver check", loc="left")
    a1.legend(loc="upper right", handletextpad=0.3)
    a1.grid(axis="x", visible=False)

    t5 = [t for t in tot if t["cases"] == "C1-C5"]
    fz = [t for t in t5 if t["strategy"].startswith("frozen")][0]
    cp = [t for t in t5 if t["strategy"].startswith("solver-free")][0]
    sa = [t for t in t5 if t["strategy"].startswith("SA-CPITR")][0]
    bars = [("SA-CPITR", int(sa["solves_check"]), int(sa["certified_after_check"]), ps.BLUE, ""),
            ("CPITR + check", int(cp["solves_check"]), int(cp["certified_after_check"]), ps.AQUA, ""),
            ("frozen + check", int(fz["solves_check"]), int(fz["certified_after_check"]), ps.ORANGE, ""),
            ("frozen + check + repair, adjoint", int(fz["solves_check_plus_repair_adjoint"]), int(fz["certified_after_repair"]), ps.ORANGE, "...."),
            ("frozen + check + repair, tangent", int(fz["solves_check_plus_repair_tangent"]), int(fz["certified_after_repair"]), ps.ORANGE, "////")]
    yb = np.arange(len(bars))[::-1]
    for yi, (lab, n, ok, col, hatch) in zip(yb, bars):
        a2.barh(yi, n, height=0.62, color=col, edgecolor="white", linewidth=0.8, hatch=hatch, zorder=3)
        a2.annotate(f"{n}  ({ok}/5 certified)", (n, yi), textcoords="offset points", xytext=(4, 0),
                    va="center", fontsize=6.5, color=ps.INK)
    a2.set_xscale("log")
    a2.set_xlim(10, 1e4)
    a2.set_yticks(yb)
    a2.set_yticklabels([b[0] for b in bars], fontsize=6.8)
    a2.set_xlabel("PDE solves over C1-C5")
    a2.set_title("(b) solves and certified designs", loc="left")
    a2.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.2)
    ps.save(fig, os.path.join(common.FIGURES, "e3_terminal_only.pdf"))


if __name__ == "__main__":
    main()
