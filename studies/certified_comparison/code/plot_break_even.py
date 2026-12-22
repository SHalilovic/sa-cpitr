#!/usr/bin/env python3
"""Figure: break-even number of optimizations Q* against the cost of one solve.

Reads data/break_even_curves.json (run break_even.py first) and writes
figures/break_even.pdf, one panel per case.  Q*(t_s) = T_off / (N_cl t_s -
T_on - N_a t_s) is the number of optimizations after which SA-CPITR (one
trained surrogate, T_off offline, T_on + N_a t_s per optimization) is
cheaper than a classical optimizer spending N_cl solves per optimization.
Below t_s^min the surrogate never pays off (curve absent); the grey line
marks Q* = 1 (a single optimization already pays off).  The shaded band is
the range of measured solve times of the reference solvers of the paper on
this machine (state and tangent solves, all cases), which lies far left
of the break-even.
"""
import json
import math
import os

import numpy as np

import common
import plot_style as ps
from plot_style import plt


def main():
    ps.setup()
    curves = json.load(open(os.path.join(common.DATA, "break_even_curves.json")))
    import csv
    be = list(csv.DictReader(open(os.path.join(common.RESULTS, "break_even.csv"))))
    tmeas = [float(r["t_state_here_s"]) for r in be] + [float(r["t_tangent_here_s"]) for r in be]
    tmin, tmax = min(tmeas), max(tmeas)
    cases = ["C1", "C2", "C3", "C4", "C5", "C6"]
    style = {"SLSQP, tangent convention": (ps.ORANGE, "-", "tangent conv."),
             "SLSQP, adjoint convention": (ps.AQUA, "--", "adjoint conv.")}
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 3.9), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), cases):
        for cv in [q for q in curves if q["case"] == c]:
            col, ls, lab = style[cv["classical"]]
            ts = np.array(cv["ts"])
            Q = np.array([q if q is not None and math.isfinite(q) else np.nan for q in cv["Qstar"]], float)
            ax.plot(ts, Q, color=col, ls=ls, lw=1.5, label=f"{lab} ($N_{{cl}}$={cv['N_cl']})")
        ax.axhline(1.0, color=ps.GREY, lw=0.8)
        ax.axvspan(tmin, tmax, color="#d9d9d4", alpha=0.6, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-4, 1e4)
        ax.set_xticks([1e-3, 1e-1, 1e1, 1e3])
        ax.set_ylim(1e-2, 1e4)
        N_a = [q for q in curves if q["case"] == c][0]["N_a"]
        ax.set_title(f"{c}  ($N_a$={N_a})", loc="left", fontsize=8)
        ax.legend(loc="upper right", fontsize=5.8, handlelength=1.8)
    for ax in axes[1]:
        ax.set_xlabel(r"cost of one solve $t_s$ [s]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"break-even $Q^\ast$")
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    ps.save(fig, os.path.join(common.FIGURES, "break_even.pdf"))


if __name__ == "__main__":
    main()
