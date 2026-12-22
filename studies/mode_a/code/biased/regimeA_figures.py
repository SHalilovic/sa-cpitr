"""Figures of the biased-gradient fork (vector PDF, new files only).

  regimeA_trajectories.pdf  one panel per fixture: chi + eta_g over tol at every
                           iteration, arms on and off, Mode A entries marked by
                           their trigger above the entry iterate (b budget-first,
                           1 E1, 3 E3), accepted Mode A steps circled
  regimeA_outcomes.pdf      per fixture: (a) exact anchored test at the returned
                           control over tol (* stationarity certified, x certified
                           distance to the optimizer), (b) PDE solves, (c) largest relative
                           change of the projected-gradient step at a Mode A entry,
                           ||s(g_a) - s(g_theta)|| / ||s(g_a)||, the regime criterion
                           of family A (threshold 0.2, first fork at most 0.101)
"""
from __future__ import annotations

import math
import os

import numpy as np

import plot_style as ps
import stress_common as sc

import matplotlib.pyplot as plt  # noqa: E402

TRIG = {"b": "budget-first", "1": "E1", "3": "E3"}
# largest relative change of the projected-gradient step over all Mode A entries of
# the first fork (bad_c4_s2, second entry), computed from its fork_events.json files
FIRST_FORK_MAX_STEP_CHANGE = 0.101


def _short(fx):
    return fx.replace("_norefine", " no-ref").replace("_weak", " weak").replace("_tol", " tol ").replace("_", " ")


def _mark(trigger):
    t = str(trigger)
    return "1" if t.startswith("E1") else ("3" if t.startswith("E3") else "b")


def make(runs, fx_rows, run_rows, out):
    ps.setup()
    fxs = [r["fixture"] for r in fx_rows]
    if not fxs:
        return
    n = len(fxs)
    ncol = min(4, n)
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 1.75 * nrow + 0.4), squeeze=False)
    for ax, r in zip(axes.ravel(), fx_rows):
        fx, tol = r["fixture"], float(r["tol"])
        for arm, col, ls, mk in (("off", ps.ORANGE, "--", "s"), ("on", ps.BLUE, "-", "o")):
            d = sc.load_arm(os.path.join(runs, fx, arm))
            if d is None:
                continue
            k = [int(x["k"]) for x in d["rows"]]
            b = [sc.bound(x) / tol for x in d["rows"]]
            ax.plot(k, b, color=col, ls=ls, marker=mk, markersize=2.2, lw=1.0, label=f"Mode A {arm}")
            if arm == "on":
                acc = [(int(x["k"]), sc.bound(x) / tol) for x in d["rows"] if sc.accepted_step(x) and x.get("sa_mode") == "modeA"]
                if acc:
                    ax.plot(*zip(*acc), ls="none", marker="o", markersize=5, mfc="none", mec=ps.INK, mew=0.8)
                yk = {int(x["k"]): sc.bound(x) / tol for x in d["rows"]}
                for e in d["F"]:
                    ke = int(e["k"])
                    if ke in yk:
                        # entry letter above the iterate at which Mode A was entered
                        ax.annotate(_mark(sc.trigger_of(e)), (ke, yk[ke]), textcoords="offset points", xytext=(0, 5),
                                    ha="center", va="bottom", fontsize=6.5, color=ps.INK2)
        ax.axhline(1.0, color=ps.INK2, lw=0.8, ls="-.")
        ax.set_yscale("log")
        ax.set_title(_short(fx), fontsize=7, loc="left", pad=2)
        ax.tick_params(labelsize=6.2)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$(\chi+\eta_g)/\mathrm{tol}$", fontsize=7)
    for ax in axes[-1, :]:
        ax.set_xlabel("iteration $k$", fontsize=7)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=ps.BLUE, marker="o", markersize=3, lw=1.0), Line2D([], [], color=ps.ORANGE, ls="--", marker="s", markersize=3, lw=1.0),
         Line2D([], [], ls="none", marker="o", markersize=5, mfc="none", mec=ps.INK), Line2D([], [], color=ps.INK2, ls="-.", lw=0.8)]
    fig.legend(h, ["Mode A on (corrected)", "Mode A off", "accepted Mode A step", "tol"], loc="lower center", ncol=4,
               fontsize=6.8, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.99, 0.005, "entries: b budget-first, 1 E1, 3 E3", ha="right", va="bottom", fontsize=6, color=ps.INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.5, w_pad=0.4)
    ps.save(fig, os.path.join(out, "regimeA_trajectories.pdf"))
    plt.close(fig)

    by = {(r["fixture"], r["arm"]): r for r in run_rows}
    x = np.arange(n)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    dx = 0.14
    for arm, col, mk, off in (("on", ps.BLUE, "o", -dx), ("off", ps.ORANGE, "s", dx)):
        ys = [by.get((fx, arm), {}).get("exact_bound_over_tol", np.nan) for fx in fxs]
        axes[0].plot(x + off, ys, ls="none", marker=mk, color=col, label=f"Mode A {arm}")
        cert = [bool(by.get((fx, arm), {}).get("certified")) for fx in fxs]
        gapc = [bool(by.get((fx, arm), {}).get("gap_certified")) for fx in fxs]
        for xi, yi, c, gc in zip(x + off, ys, cert, gapc):
            if c:
                axes[0].plot(xi, yi, ls="none", marker="*", markersize=4, color=ps.INK)
            if gc:
                axes[0].plot(xi, yi, ls="none", marker="x", markersize=4, color=ps.INK)
        axes[1].plot(x + off, [by.get((fx, arm), {}).get("pde_solves", np.nan) for fx in fxs], ls="none", marker=mk, color=col)
    axes[0].axhline(1.0, color=ps.INK2, lw=0.8, ls="-.")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"exact $(\chi+\eta_g)/\mathrm{tol}$ at return")
    axes[0].set_title(r"(a) returned control (* certified, $\times$ gap)", loc="left", fontsize=8)
    axes[1].set_ylabel("PDE solves")
    axes[1].set_title("(b) solver cost", loc="left", fontsize=8)
    axes[1].set_ylim(0, None)
    rc = [r.get("max_rel_projected_step_change") or np.nan for r in fx_rows]
    axes[2].plot(x, rc, ls="none", marker="D", color=ps.MAGENTA)
    axes[2].axhline(FIRST_FORK_MAX_STEP_CHANGE, color=ps.GREY, lw=0.8, ls=":")
    axes[2].text(n - 0.5, FIRST_FORK_MAX_STEP_CHANGE, "first fork max", fontsize=6, color=ps.GREY, ha="right", va="bottom")
    axes[2].axhline(0.2, color=ps.INK2, lw=0.8, ls="-.")
    axes[2].text(n - 0.5, 0.2, "regime A", fontsize=6, color=ps.INK2, ha="right", va="bottom")
    axes[2].set_yscale("log")
    axes[2].set_ylabel(r"max $\|s(g_a)-s(g_\theta)\|/\|s(g_a)\|$")
    axes[2].set_title("(c) step change at entry", loc="left", fontsize=8)
    for a in axes:
        a.set_xticks(x)
        a.set_xticklabels([_short(f) for f in fxs], rotation=90, fontsize=5.8)
        a.set_xlim(-0.6, n - 0.4)
    axes[0].legend(fontsize=6.5, loc="best")
    fig.tight_layout(w_pad=0.8)
    ps.save(fig, os.path.join(out, "regimeA_outcomes.pdf"))
    plt.close(fig)
