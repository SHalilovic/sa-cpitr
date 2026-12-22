#!/usr/bin/env python3
"""Figure E2: PDE solves to a certified design, SA-CPITR against classical optimization.

Reads results/e2_classical_certified.csv (run e2_classical_certified.py
first) and writes figures/e2_solves_to_certified.pdf.  One column per case;
the markers give the solves spent until the anchored terminal certificate
chi_a + eta_g^a <= tol holds:

  SA-CPITR             anchors of the logged runs (0 for C1 and C3);
  SLSQP, tangent       classical, 1 + p solves per gradient;
  SLSQP, adjoint       classical, 2 solves per gradient + p tangents where
                       the certificate is evaluated.

The y axis is symmetric-log so that zero solves can be shown.
"""
import csv
import os

import numpy as np

import common
import plot_style as ps
from plot_style import plt


def main():
    ps.setup()
    rows = list(csv.DictReader(open(os.path.join(common.RESULTS, "e2_classical_certified.csv"))))
    cases = ["C1", "C2", "C3", "C4", "C5", "C6"]
    get = lambda c, opt, stop: [r for r in rows if r["case"] == c and r["optimizer"] == opt
                                and r["stopping"].startswith(stop)][0]
    series = [
        ("SA-CPITR (anchors)", ps.BLUE, "o", lambda c: int(get(c, "SLSQP", "certified")["sa_cpitr_solves"])),
        ("SLSQP, tangent conv.", ps.ORANGE, "s", lambda c: int(get(c, "SLSQP", "certified")["solves_tangent_convention"])),
        ("SLSQP, adjoint conv.", ps.AQUA, "^", lambda c: int(get(c, "SLSQP", "certified")["solves_adjoint_convention"])),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    x = np.arange(len(cases))
    off = np.linspace(-0.24, 0.24, len(series))
    for (name, col, mk, fn), dx in zip(series, off):
        vals = [fn(c) for c in cases]
        xs = [xi + dx for xi, v in zip(x, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        ax.scatter(xs, ys, s=30, marker=mk, color=col, edgecolor="white", linewidth=0.6, zorder=3, label=name)
        for xi, yi in zip(xs, ys):
            ax.annotate(str(yi), (xi, yi), textcoords="offset points", xytext=(0, 5), ha="center",
                        fontsize=6, color=ps.INK2)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(-0.3, 2000)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(p={int(get(c, 'SLSQP', 'certified')['p'])})" for c in cases])
    ax.set_ylabel("PDE solves to a certified design")
    ax.legend(loc="upper left", ncol=2, handletextpad=0.3, columnspacing=1.0)
    ax.grid(axis="x", visible=False)
    ps.save(fig, os.path.join(common.FIGURES, "e2_solves_to_certified.pdf"))


if __name__ == "__main__":
    main()
