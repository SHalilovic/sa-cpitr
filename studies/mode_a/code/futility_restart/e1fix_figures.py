"""Figures of the futility-count fix reruns (vector PDF, new files only).

  fig_e1fix_timelines.pdf   every rerun arm that the fix can change: the earlier run (upper
                            line) and the rerun (lower line) per iteration; filled marks
                            accepted steps, open marks rejected steps, orange marks steps of
                            the Mode A model; above the line the Mode A entries by trigger
                            (open: not applied, arm off); the stop at the end of the line
  fig_e1fix_bound.pdf       the same arms: certified bound (chi + eta_g) / tol of every
                            logged iteration, earlier run (wide grey, x where it stops) and
                            rerun; dotted line at the first entry after which the futility
                            test fired in the earlier run
  fig_e1fix_fork.pdf        every affected fixture: quality of the returned control of arm on
                            and arm off (C4, C5: J / J* - 1; C2: distance to the reference
                            optimum) before the fix (open) and with the fix (filled)

Called by analyze_e1fix.py (make(cache, fixtures, out)).
"""
from __future__ import annotations

import os

import numpy as np

import plot_style as ps
import stress_common as sc

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TRIG_MARK = {"E1": ("^", ps.MAGENTA), "E3": ("s", ps.GREEN), "dead zone": ("D", ps.YELLOW), "futility": ("o", ps.INK2)}
STOP = {"certified_critical_anchored": "certified (anchored)", "certified_critical": "certified",
        "max_iters": "cap", "certification_futile": "futile", "value_dead_zone": "dead zone",
        "radius_collapse_stalled": "radius collapse", "gap_target_reached": "gap target", "time_budget": "time cap"}


def trig_class(t):
    if t.startswith("E1"):
        return "E1"
    if t.startswith("E3"):
        return "E3"
    if "dead zone" in t:
        return "dead zone"
    return "futility"


def short(fx, arm):
    s = (fx.replace("_c4w_w0_", " C4 ").replace("_c4w_w1_", " C4 ").replace("_c4w_", " C4 ")
         .replace("_norefine_", " ").replace("fork1_bad_c5_", "fork1 C5 "))
    return f"{s}, {arm}"


def _flags(d):
    import analyze_e1fix as AE
    return AE.modeA_step_flags(d)


def _timeline(ax, d, y, dim):
    rows, F = d["rows"], d["F"]
    fl = _flags(d)
    for r, f_ in zip(rows, fl):
        k = int(r["k"])
        if sc.f(r["pred"]) > 0:
            acc = sc.accepted_step(r)
            col = ps.ORANGE if f_ else ps.BLUE
            ax.plot([k], [y], marker="o", ms=4.2, mfc=col if acc else "white", mec=col, mew=1.0,
                    alpha=0.45 if dim else 1.0, ls="none")
    seen = {}
    for e in F:
        k = int(e["k"])
        c = trig_class(sc.trigger_of(e))
        n = seen.get(k, 0)
        seen[k] = n + 1
        m, col = TRIG_MARK[c]
        ax.plot([k + 0.38 * n], [y + 0.28], marker=m, ms=4.0, color=col, ls="none",
                mfc=col if e.get("applied", True) else "white", mec=col, alpha=0.45 if dim else 1.0)
    last = len(rows)
    ax.plot([0, last], [y, y], color=ps.GREY, lw=0.6, zorder=0)
    ax.text(last + 0.4, y, STOP.get(d["S"]["status"], d["S"]["status"]), va="center", fontsize=6.5,
            color=ps.INK2 if dim else ps.INK)


def fig_timelines(cache, out):
    keys = [k for k, c in sorted(cache.items()) if c["pred"] == "may change"]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(6.8, 0.62 * len(keys) + 0.9))
    yt, yl = [], []
    for i, key in enumerate(keys):
        c = cache[key]
        y0 = -2.0 * i
        _timeline(ax, c["do"], y0 + 0.45, dim=True)
        _timeline(ax, c["dn"], y0 - 0.45, dim=False)
        yt += [y0 + 0.45, y0 - 0.45]
        yl += [f"{short(*key)}  earlier", "rerun"]
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=6.5)
    ax.set_xlabel("iteration k")
    kmax = max(max(len(cache[k]["do"]["rows"]), len(cache[k]["dn"]["rows"])) for k in keys)
    ax.set_xlim(-0.5, min(max(kmax + 4.5, 12), 25))
    ax.grid(axis="y", visible=False)
    hd = [Line2D([], [], marker="o", ls="none", color=ps.BLUE, label="surrogate step accepted"),
          Line2D([], [], marker="o", ls="none", mfc="white", mec=ps.BLUE, label="rejected"),
          Line2D([], [], marker="o", ls="none", color=ps.ORANGE, label="Mode A step accepted"),
          Line2D([], [], marker="o", ls="none", mfc="white", mec=ps.ORANGE, label="rejected")]
    hd += [Line2D([], [], marker=m, ls="none", color=col, label=f"entry: {name}") for name, (m, col) in TRIG_MARK.items()]
    hd.append(Line2D([], [], marker="^", ls="none", mfc="white", mec=ps.INK2, label="open: entry not applied (arm off)"))
    ax.legend(handles=hd, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=4, fontsize=6.3, handletextpad=0.3, columnspacing=0.9)
    ps.save(fig, os.path.join(out, "fig_e1fix_timelines.pdf"))
    plt.close(fig)


def fig_bound(cache, out):
    keys = [k for k, c in sorted(cache.items()) if c["pred"] == "may change"]
    if not keys:
        return
    import predict_affected as PA
    nc = 3
    nr = int(np.ceil(len(keys) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(6.8, 1.75 * nr), squeeze=False)
    for ax, key in zip(axs.flat, keys):
        c = cache[key]
        k = [int(r["k"]) for r in c["do"]["rows"]]
        b = [sc.bound(r) / c["tol"] for r in c["do"]["rows"]]
        ax.plot(k, b, color="#c9c9c4", lw=3.2, solid_capstyle="round", label="earlier run")
        if b:
            ax.plot([k[-1]], [b[-1]], marker="x", ms=6, mew=1.4, color=ps.INK2, ls="none",
                    label="earlier run stops")
        k = [int(r["k"]) for r in c["dn"]["rows"]]
        b = [sc.bound(r) / c["tol"] for r in c["dn"]["rows"]]
        ax.plot(k, b, color=ps.BLUE, marker="o", ms=2.5, lw=1.0, label="rerun with the fix")
        _, _, _, hit, _ = PA.predict(c["do"])
        if hit:
            ax.axvline(min(e["k"] for e, _ in hit), color=ps.MAGENTA, ls=":", lw=1.0)
        ax.axhline(1.0, color=ps.INK2, lw=0.6)
        ax.set_yscale("log")
        ax.set_title(short(*key), fontsize=7.5)
        ax.set_xlim(-0.5, 20.5)
    for ax in list(axs.flat)[len(keys):]:
        ax.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$(\chi+\eta_g)/\mathrm{tol}$")
    for ax in axs[-1, :]:
        ax.set_xlabel("iteration k")
    h, lab = axs.flat[0].get_legend_handles_labels()
    h.append(Line2D([], [], color=ps.MAGENTA, ls=":", lw=1.0))
    lab.append("entry followed by a futility firing (earlier run)")
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.8)
    fig.tight_layout()
    ps.save(fig, os.path.join(out, "fig_e1fix_bound.pdf"))
    plt.close(fig)


def fig_fork(fxs, out):
    if not fxs:
        return
    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    xt, xl = [], []
    for i, r in enumerate(fxs):
        q = "dist" if r["case"] == "case2" else "J_rel"
        for j, (arm, col, m) in enumerate((("on", ps.ORANGE, "o"), ("off", ps.BLUE, "s"))):
            x = 3 * i + j
            a, b = float(r[f"{q}_{arm}_before"]), float(r[f"{q}_{arm}_with_fix"])
            ax.plot([x], [a], marker=m, ms=5.5, mfc="white", mec=col, ls="none")
            ax.plot([x], [b], marker=m, ms=5.5, color=col, ls="none")
            if a != b:
                ax.annotate("", xy=(x, b), xytext=(x, a),
                            arrowprops=dict(arrowstyle="->", color=col, lw=0.9, shrinkA=3, shrinkB=3))
            xt.append(x)
            xl.append(arm)
        ax.text(3 * i + 0.5, 1.02, r["fixture"].replace("fork1_", "fork1 ").replace("_norefine", ""),
                transform=ax.get_xaxis_transform(), ha="center", fontsize=6.3)
    ax.set_yscale("log")
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=6.5)
    ax.set_ylabel(r"$J/J^*-1$ (C4, C5), distance (C2)")
    hd = [Line2D([], [], marker="o", ls="none", mfc="white", mec=ps.INK2, label="before the fix"),
          Line2D([], [], marker="o", ls="none", color=ps.INK2, label="with the fix")]
    ax.legend(handles=hd, loc="lower right", fontsize=6.5)
    ps.save(fig, os.path.join(out, "fig_e1fix_fork.pdf"))
    plt.close(fig)


def make(cache, fxs, out):
    ps.setup()
    fig_timelines(cache, out)
    fig_bound(cache, out)
    fig_fork(fxs, out)
