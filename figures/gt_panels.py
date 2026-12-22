"""Panel code of the per-case ground-truth figures (paper appendix, one
four-panel figure per test problem C1-C6), also used for the C4 panels of
the main-text results figure.

    (a) distance ||c_k - c*|| of the iterates to the reference optimum;
    (b) certified objective interval J_theta +- eta_J at every iterate
        against the exact objective J(c_k);
    (c) returned controls of the three arms against the reference optimal
        control;
    (d) predicted states u_theta at the returned controls with their
        certified pointwise error bands, the exact state at the returned
        control (which every band contains) and the exact optimal state.

Every panel takes the data dict D of one case, i.e. the content of
data/derived/ground_truth/caseN.json (reference optimum, iterates of the
three seed-0 arms "frozen", "cpitr", "sa" re-evaluated with the reference
solver, returned controls and states on a grid) with the pointwise state
bands of data/derived/ground_truth/caseN_bands.json stored under D["bands"].
Panels (b)-(d) draw a zoom inset whose placement and window are set per
case by keyword arguments (see figures/fig_ground_truth.py); where to zoom
and where the inset fits differs from case to case.

Library module; use it through figures/fig_ground_truth.py or
figures/fig_results.py.
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from scipy.interpolate import CubicSpline

from style import (C_SA, C_BASE, C_TRUTH, C_TUBE, C_TOL, STY, STY_IN, rc,
                   tube, window_for_curves, clamp_window)
from style import zoom as _zoom_style


def zoom(ax, rect, xlim, ylim, draw, **kw):
    """style.zoom with the inset raised above the parent's curves (the
    SA-CPITR line has zorder 6 > the default inset zorder 5 and would
    otherwise show through the inset box)."""
    axi = _zoom_style(ax, rect, xlim, ylim, draw, **kw)
    axi.set_zorder(20)
    return axi


LABEL = {"truth": "exact / reference optimum", "frozen": "frozen surrogate",
         "cpitr": "CPITR", "sa": "SA-CPITR"}
ARM_STY = {"frozen": STY["frozen"], "cpitr": STY["cpitr"], "sa": STY["sa"]}
ARM_MK = {"frozen": "x", "cpitr": "o", "sa": "s"}
# inset positions (axes fraction) tried by best_rect()
CANDIDATE_RECTS = {"UR": [0.60, 0.53, 0.37, 0.43],
                   "LR": [0.60, 0.05, 0.37, 0.43],
                   "UL": [0.08, 0.53, 0.37, 0.43],
                   "LL": [0.08, 0.05, 0.37, 0.43],
                   "CR": [0.60, 0.30, 0.37, 0.40]}


def set_cpitr_colour(color, alpha):
    """Draw CPITR in another colour/opacity in all panels (the main-text
    figures use the lighter blue style.C_BASE_LIGHT)."""
    global C_BASE
    C_BASE = color
    for s in (STY, STY_IN):
        s["cpitr"]["color"] = color
        s["cpitr"]["alpha"] = alpha


def line_kw(s, **over):
    d = {k: v for k, v in s.items()}
    d.update(over)
    return d


def best_rect(ax, curves):
    """Candidate inset position covering the fewest curve points (and not
    the legend), in axes fraction."""
    ax.figure.canvas.draw()
    inv = ax.transAxes.inverted()
    pts = []
    for x, y in curves:
        xy = ax.transData.transform(np.column_stack([x, y]))
        pts.append(inv.transform(xy))
    P = np.vstack(pts) if pts else np.zeros((0, 2))
    leg = ax.get_legend()
    lb = None
    if leg is not None:
        lb = leg.get_window_extent().transformed(ax.transAxes.inverted())
    best, score = None, None
    for r in CANDIDATE_RECTS.values():
        x0, y0, w, h = r
        inside = ((P[:, 0] >= x0) & (P[:, 0] <= x0 + w)
                  & (P[:, 1] >= y0) & (P[:, 1] <= y0 + h)).mean() if len(P) else 0
        pen = 0.0
        if lb is not None:
            ox = max(0, min(x0 + w, lb.x1) - max(x0, lb.x0))
            oy = max(0, min(y0 + h, lb.y1) - max(y0, lb.y0))
            pen = ox * oy / (w * h)
        s = inside + 2.0 * pen
        if score is None or s < score:
            best, score = r, s
    return best


def floor_pos(a, fl):
    """Replace nonpositive / non-finite entries by the floor fl (log axes)."""
    a = np.asarray(a, float)
    return np.where(np.isfinite(a) & (a > fl), a, fl)


# --------------------------------------------------------------- panel (a)
def panel_a(ax, D):
    """Distance to the reference optimum.  The last logged iterate of each
    arm is its returned control (the frozen arm logs c0 and its one-shot
    answer)."""
    arms = D["arms"]
    for arm in ("cpitr", "sa", "frozen"):
        R = arms[arm]
        it = R["iters"]
        k = [e["k"] for e in it]
        dist = [e["dist"] for e in it]
        s = ARM_STY[arm]
        ax.plot(k, dist, **line_kw(s, marker=ARM_MK[arm], ms=4,
                                    label=LABEL[arm]))
    ax.set_yscale("log")
    ax.set_xlabel("iteration $k$ (last point: returned control)")
    ax.set_ylabel(r"$\|c_k-c^\star\|$")
    ax.set_title("(a) distance to the reference optimum")
    ax.legend(loc="best", fontsize=6.4)


# --------------------------------------------------------------- panel (b)
def panel_b(ax, D, *, rect, center_k=None, window_radius=1.5,
            pad_factor=1.5, show_Jref=True, legend_loc="best",
            xlim=None, force_log=None, lin_inset=False, main_bands=True,
            ylim=None):
    """Certified objective interval J_theta +- eta_J of CPITR and SA-CPITR
    against the exact J(c_k).

    The main panel is on a log axis when the values span more than a factor
    10.  A nonpositive lower end J_theta - eta_J is then not drawn at an
    arbitrary floor: the band runs to the axis bottom and a downward
    triangle marks the iterate (the interval says J in [0, J_theta + eta_J]).

    Inset options:
      rect          inset position [x0, y0, w, h] in axes fraction;
      center_k, window_radius
                    the iterates the inset zooms on (|k - center_k| <=
                    window_radius; default: the upper half of the
                    iterations); they also set the x-window
                    (min k - 0.3, max k + 0.3) unless `xlim` is given;
      pad_factor    log-scale y-window [lo / pad_factor, hi * pad_factor];
      force_log     True/False fixes the inset's y-scale (None: log when the
                    zoomed values span more than a factor 10);
      ylim          explicit inset y-window;
      lin_inset     a linear-scale inset that shows the intervals as
                    computed, negative lower ends included, with the zero
                    line; drawn without connector lines (a linear window
                    reaching below zero cannot be indicated on a log axis),
                    the covered iterations are marked by a light band.
    Main-panel options: `main_bands=False` draws the intervals only in the
    inset; `show_Jref` draws the exact J(c*) as a dashed line; `legend_loc`
    is passed to legend() (matplotlib's "best" does not know about the
    inset)."""
    arms = D["arms"]
    Jv = []
    for arm in ("cpitr", "sa"):
        it = [e for e in arms[arm]["iters"] if np.isfinite(e["eJ"])]
        jt = np.array([e["Jth"] for e in it])
        Jv += list(jt[jt > 0])
        Jv += [e["J_true"] for e in it if e["J_true"] > 0]
    # axis bottom from the positive values actually drawn
    lows = [e["Jth"] - e["eJ"] for arm in ("cpitr", "sa")
            for e in arms[arm]["iters"] if np.isfinite(e["eJ"])]
    Jv += [x for x in lows if x > 0]
    fl = 0.2 * min(Jv) if Jv else 1e-12
    nonpos = []

    def draw_obj(a, inset_panel=False, raw=False, bars=False):
        # raw: values as computed (linear inset); bars: error bars per iterate
        for arm, col, al in (("cpitr", C_BASE, 0.16), ("sa", C_TUBE, 0.30)):
            it = [e for e in arms[arm]["iters"] if np.isfinite(e["eJ"])]
            k = np.array([e["k"] for e in it], float)
            jt = np.array([e["Jth"] for e in it])
            ej = np.array([e["eJ"] for e in it])
            lo = (jt - ej) if raw else floor_pos(jt - ej, fl)
            if main_bands or inset_panel:
                a.fill_between(k, lo, jt + ej, color=col,
                               alpha=al, lw=0, zorder=2)
                a.plot(k, jt + ej, color=col, lw=0.5, zorder=2)
                a.plot(k, lo, color=col, lw=0.5, zorder=2)
            if bars:
                a.errorbar(k, jt, yerr=ej, fmt="none", ecolor=col,
                           elinewidth=1.4, capsize=3.5, capthick=1.2,
                           alpha=0.95, zorder=6)
            if not raw and not inset_panel and main_bands:
                m = (jt - ej) <= 0
                if m.any():
                    nonpos.append(arm)
                    a.plot(k[m], np.full(m.sum(), fl), "v", color=col,
                           mec="k", mew=0.4, ms=5, zorder=8, clip_on=False)
            a.plot(k, jt, **line_kw(ARM_STY[arm], lw=0.9))
            a.plot(k, [e["J_true"] for e in it] if raw
                   else floor_pos([e["J_true"] for e in it], fl),
                   ARM_MK[arm], mfc="none" if arm == "sa" else C_TRUTH,
                   mec=C_SA if arm == "sa" else C_TRUTH,
                   ms=6.0 if arm == "sa" else 3.8, mew=1.0, zorder=7)
        if show_Jref and D["J_ref"] > fl:
            a.axhline(D["J_ref"], color=C_TRUTH, lw=0.8, ls="--", zorder=1)
        if raw:
            a.axhline(0.0, color=C_TOL, lw=0.6, ls=":", zorder=1)

    draw_obj(ax)
    Jhi = max(e["Jth"] + e["eJ"] for arm in ("cpitr", "sa")
              for e in arms[arm]["iters"] if np.isfinite(e["eJ"]))
    Jlo = min(Jv) if Jv else fl
    logy = Jhi / max(Jlo, 1e-300) > 10.0
    if logy:
        ax.set_yscale("log")
        ax.set_ylim(bottom=fl)
    ax.fill_between([], [], [], color=C_BASE, alpha=0.2,
                    label=r"CPITR: $J_\theta\pm\eta_J$")
    ax.fill_between([], [], [], color=C_TUBE, alpha=0.35,
                    label=r"SA-CPITR: $J_\theta\pm\eta_J$")
    ax.plot([], [], "o", color=C_TRUTH, ms=3.8, label="exact $J(c_k)$, CPITR")
    ax.plot([], [], "s", mfc="none", mec=C_SA, ms=6,
            label="exact $J(c_k)$, SA-CPITR")
    if show_Jref:
        ax.plot([], [], color=C_TRUTH, lw=0.8, ls="--", label=r"$J(c^\star)$")
    if nonpos and logy:
        ax.plot([], [], "v", color="0.6", mec="k", mew=0.4, ms=5,
                label=r"$J_\theta-\eta_J\leq 0$ (lower end at the axis)")
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel("objective (log scale)" if logy else "objective")
    ax.set_title("(b) certified objective interval against the exact value")
    ax.legend(loc=legend_loc, fontsize=6.2)

    # ---- zoom inset
    it_all = [e for arm in ("cpitr", "sa") for e in arms[arm]["iters"]
              if np.isfinite(e["eJ"])]
    kmax = max(e["k"] for e in it_all)
    if center_k is not None:
        late = [e for e in it_all if abs(e["k"] - center_k) <= window_radius]
    else:
        late = [e for e in it_all if e["k"] >= max(1, 0.5 * kmax)]
    if len(late) < 2:
        return
    if lin_inset:
        lo = min(e["Jth"] - e["eJ"] for e in late)
        hi = max(e["Jth"] + e["eJ"] for e in late)
    else:
        lo = min(max(e["Jth"] - e["eJ"], fl) for e in late)
        hi = max(e["Jth"] + e["eJ"] for e in late)
        lo = min(lo, min(max(e["J_true"], fl) for e in late))
        hi = max(hi, max(e["J_true"] for e in late))
    in_log = (hi / max(lo, 1e-300) > 10.0 if force_log is None else force_log) \
        and not lin_inset
    if in_log:
        ylo, yhi = lo / pad_factor, hi * pad_factor
    else:
        pad = 0.15 * (hi - lo) if hi > lo else 0.05 * abs(hi)
        ylo, yhi = lo - pad, hi + pad
    xs_late = [e["k"] for e in late]
    r = list(rect)
    xl = xlim if xlim is not None else (min(xs_late) - 0.3, max(xs_late) + 0.3)
    if ylim is not None:
        ylo, yhi = ylim
    if lin_inset:
        axi = ax.inset_axes(r)
        axi.set_zorder(20)
        draw_obj(axi, True, raw=True)
        axi.set_xlim(*xl); axi.set_ylim(ylo, yhi)
        axi.tick_params(labelsize=6, length=2, pad=1)
        for sp in axi.spines.values():
            sp.set_edgecolor("#777777"); sp.set_linewidth(0.7)
        ax.axvspan(xl[0], xl[1], color="#777777", alpha=0.07, lw=0, zorder=0)
        axi.text(0.97, 0.05, "linear scale", transform=axi.transAxes,
                 ha="right", va="bottom", fontsize=6, color="#555555")
    else:
        axi = zoom(ax, r, xl, (ylo, yhi),
                   lambda a: draw_obj(a, True, bars=not in_log), logy=in_log)
    axi.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
    if in_log:                              # minor labels at the same size
        axi.tick_params(which="both", labelsize=6)
    if not in_log:
        axi.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2),
                             useOffset=False)
        axi.yaxis.get_offset_text().set_fontsize(6)


# --------------------------------------------------------------- panel (c)
def panel_c(ax, D, *, inset=True, curve_pad=0.6, rect=None, y_decimals=None,
            ylim=None):
    """Returned controls of the three arms against the reference optimal
    control.

    The inset's data window is centred on the largest |z*| with half-width
    0.04 * domain length; its height just contains the reference, CPITR and
    SA-CPITR curves there, padded by `curve_pad` (smaller = stronger zoom),
    and is clamped to the parent's view (style.clamp_window); `ylim`
    overrides the height.  `rect` places the inset (None: the candidate
    position covering the fewest curve points); `y_decimals` fixes the
    number of decimals of the inset's y tick labels."""
    arms = D["arms"]
    gz = np.array(D["grid_ctrl"])
    zref = np.array(D["z_ref"])
    Z = {a: np.array(arms[a]["ret"]["z"]) for a in arms}

    def draw_ctrl(a, inset_panel=False):
        st = STY_IN if inset_panel else STY
        a.plot(gz, zref, **st["truth"])
        for arm in ("frozen", "cpitr", "sa"):
            a.plot(gz, Z[arm], **st[arm])

    draw_ctrl(ax)
    handles = [plt.Line2D([], [], **line_kw(STY["truth"], zorder=None),
                          label="reference optimal control")]
    handles += [plt.Line2D([], [], **line_kw(ARM_STY[a], zorder=None),
                           label=LABEL[a]) for a in ("frozen", "cpitr", "sa")]
    ax.set_xlabel(f"${D['dom']}$"); ax.set_ylabel(D["ctrl_label"])
    ax.set_title("(c) returned controls against the optimal control")
    ax.legend(handles=handles, loc="best", fontsize=6.0)

    if not inset:
        return
    span = gz[-1] - gz[0]
    x0v = float(gz[np.argmax(np.abs(zref))])
    dxv = 0.04 * span
    xl, yl = window_for_curves(gz, [zref, Z["sa"], Z["cpitr"]], x0v, dxv,
                               pad=curve_pad, min_half=1e-4 * np.ptp(zref))
    yl = clamp_window(ax.get_ylim(), yl, min_frac=0.02)
    if ylim is not None:
        yl = tuple(ylim)
    r = list(rect) if rect is not None else best_rect(ax, [(gz, zref), (gz, Z["frozen"])])
    axi = zoom(ax, r, xl, yl, lambda a: draw_ctrl(a, True))
    if y_decimals is not None:
        axi.yaxis.set_major_formatter(FormatStrFormatter(f"%.{y_decimals}f"))


# --------------------------------------------------------------- panel (d)
def panel_d(ax, D, *, ylim, x0=None, dx=None,
            rect=(0.60, 0.39, 0.37, 0.40), legend_loc="lower center",
            umax=None, legend_fs=5.4):
    """Predicted states with their certified pointwise error bands.

    For CPITR and SA-CPITR: the surrogate state u_theta at the returned
    control with its certified band u_theta +- band(x) from D["bands"]
    (Green's-function bound |u - u_theta|(x) <= ||G(x,.)|| ||r_theta|| with
    the kernel of the case's error equation and the PDE residual r_theta of
    the network; for C6 the caller substitutes the uniform L-infinity
    margin of the run); the exact state at the returned control (thin dotted), which
    every band encloses; the exact optimal state u(c*) and the exact state
    at the frozen surrogate's returned control.  `umax` draws the state
    bound as a red line.

    The inset (always drawn) is centred on `x0` (default: the largest
    |u_theta| of SA-CPITR) with half-width `dx` (default 0.04 * domain
    length) and y-window `ylim`; there the grid values are drawn as cubic
    spline interpolants (display only), since the window spans only a few
    grid cells."""
    B = D["bands"]
    gu = np.array(D["grid_state"])
    arms = D["arms"]
    col = {"cpitr": C_BASE, "sa": C_TUBE}
    alp = {"cpitr": 0.16, "sa": 0.30}
    UT = {a: np.array(B["arms"][a]["u_theta"]) for a in ("cpitr", "sa")}
    HW = {a: np.array(B["arms"][a]["band"]) for a in ("cpitr", "sa")}
    UX = {a: np.array(arms[a]["ret"]["u"]) for a in ("cpitr", "sa")}
    uref = np.array(D["u_ref"])
    ufr = np.array(arms["frozen"]["ret"]["u"])
    ret_sty = dict(color="#222222", lw=0.8, ls=(0, (1, 1.2)), alpha=0.95)

    gf = np.linspace(gu[0], gu[-1], 8 * (len(gu) - 1) + 1)

    def draw(a, inset_panel=False):
        st = STY_IN if inset_panel else STY
        x = gf if inset_panel else gu
        f = (lambda v: CubicSpline(gu, v)(gf)) if inset_panel else (lambda v: v)
        for arm in ("cpitr", "sa"):
            tube(a, x, f(UT[arm]), f(HW[arm]), color=col[arm], alpha=alp[arm],
                 zorder=2 if arm == "cpitr" else 2.5)
        a.plot(x, f(uref), **st["truth"])
        a.plot(x, f(ufr), **st["frozen"])
        for arm in ("cpitr", "sa"):
            a.plot(x, f(UT[arm]), **line_kw(st[arm], zorder=5))
        for arm in ("cpitr", "sa"):
            a.plot(x, f(UX[arm]), zorder=7, **ret_sty)
        if umax is not None:
            a.axhline(umax, color="#d00000", lw=1.2, zorder=6)

    draw(ax)
    band = {a: plt.Rectangle((0, 0), 1, 1, fc=col[a], alpha=alp[a] + 0.14)
            for a in ("cpitr", "sa")}
    line = {a: plt.Line2D([], [], **line_kw(ARM_STY[a], zorder=None))
            for a in ("cpitr", "sa")}
    handles = [(band["cpitr"], line["cpitr"]), (band["sa"], line["sa"]),
               plt.Line2D([], [], **line_kw(ARM_STY["frozen"], zorder=None)),
               plt.Line2D([], [], **line_kw(STY["truth"], zorder=None)),
               plt.Line2D([], [], **ret_sty)]
    labels = [r"CPITR: $u_\theta\pm$ cert. err.",
              r"SA-CPITR: $u_\theta\pm$ cert. err.",
              "frozen surrogate", "exact optimal state",
              "exact state, returned control"]
    if umax is not None:
        handles.append(plt.Line2D([], [], color="#d00000", lw=1.2))
        labels.append(r"$u_{\max}$")
    ax.legend(handles, labels, loc=legend_loc, fontsize=legend_fs,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)},
              handlelength=1.8, labelspacing=0.3, borderpad=0.4)
    ax.set_xlabel("$x$"); ax.set_ylabel(D["state_label"])
    ax.set_title("(d) predicted states with certified error bands")

    i0 = int(np.argmax(np.abs(UT["sa"]))) if x0 is None else int(np.argmin(np.abs(gu - x0)))
    x0v = float(gu[i0])
    dxv = dx if dx is not None else 0.04 * (gu[-1] - gu[0])
    axi = zoom(ax, list(rect), (x0v - dxv, x0v + dxv), tuple(ylim),
               lambda a: draw(a, True))
    axi.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
    axi.yaxis.get_offset_text().set_fontsize(6)


# --------------------------------------------------------------------- main
def fig_case(D, out_path, *, panelB, panelC, panelD):
    """Build and save one case's four-panel figure.  panelB/C/D are the
    keyword arguments of panel_b/panel_c/panel_d (see their docstrings)."""
    rc()
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.6))
    (axA, axB), (axC, axD) = axes
    panel_a(axA, D)
    panel_b(axB, D, **panelB)
    panel_c(axC, D, **panelC)
    panel_d(axD, D, **panelD)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[ok] {out_path}")
