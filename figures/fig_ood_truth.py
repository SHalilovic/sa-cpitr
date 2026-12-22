#!/usr/bin/env python3
"""C2 out of distribution: the three arms against the exact optimum.

Produces fig_truth.pdf (in --out), the four-panel figure of the
out-of-distribution study on C2 (heat equation, moderate level, seed 0): the
run starts at c_0 = (1, 1) inside the training box T = [-1, 3]^2 of the
surrogate, while the exact optimum c* = (5, 2) lies outside it.

  (a) design space: the iterates of CPITR and SA-CPITR, the returned points
      of the frozen surrogate (moderate and hard level) and, in a zoom, the
      certified balls ||c - c*|| <= 2 (chi_theta + eta_g) / mu of both arms
      (mu: strong-convexity modulus of the exact reduced objective);
  (b) certified objective interval J_theta +- eta_J of both arms against the
      exact J(c_k) (log main panel, intervals in a linear-scale zoom);
  (c) returned controls against the optimal control;
  (d) predicted states u_theta(., 1) at the returned controls with their
      certified pointwise error bands ||G(x, .)|| ||r_theta||_{L2(Q)} (heat
      kernel at t = 1), the exact optimal state, the exact state at the
      returned controls and at the frozen surrogate's answer.
Panels (b)-(d) are drawn by the panel code of the per-case ground-truth
figures (figures/gt_panels.py).

The exact reduced problem of C2 is available in closed form (sine modes of
the heat equation), so no PDE solver is needed.  The state bands of panel (d)
are read from a cache computed from the returned networks; --recompute_bands
recomputes them from the checkpoints with numpy only (torch-free checkpoint
reader), checks that the residual norm of each network on the run's
certification grid reproduces the logged value and that each band contains
the exact state at the returned control, and refuses to continue otherwise.

Inputs (read only), in <data>/ood/c2_seed0/ ("base" = CPITR, budget 0;
"sa" = SA-CPITR; "frozen" = frozen surrogate):
  {moderate,hard}_{frozen,base,sa}_{log.csv,summary.json}   the runs
  moderate_bands.json                                       band cache
  moderate_{base,sa}_model_final.pt   returned networks (--recompute_bands only)

Usage, from the root of the supplement:
    python figures/fig_ood_truth.py
    python figures/fig_ood_truth.py --recompute_bands     # bands from the checkpoints
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from style import (C_SA, C_BASE, C_FROZEN, C_TRUTH, C_TUBE, C_BOX,  # noqa: E402
                   STY, rc)
import gt_panels as P  # noqa: E402

DIFF, TEND = 0.1, 1.0                  # diffusivity D and final time T of C2
ASTAR = np.array([5.0, 2.0])           # exact optimum c*
C0 = np.array([1.0, 1.0])              # initial control c_0
PI = np.pi
# file prefix of the returned network of each certified arm
ARM_FILE = {"cpitr": "moderate_base", "sa": "moderate_sa"}

# ---- exact reduced objective on the 64 x 64 certification midpoint grid ----
# J(c) = (c - c*)^T G (c - c*), G = Gram matrix of the two unit-control states;
# mu = 2 lambda_min(G) is its strong-convexity modulus.
N = 64
_x = (np.arange(N) + 0.5) / N
_X, _T = np.meshgrid(_x, _x, indexing="ij")
LAM = np.array([DIFF * (k * PI) ** 2 for k in (1, 2)])
_U = np.stack([(1.0 - np.exp(-LAM[k - 1] * _T)) / LAM[k - 1]
               * np.sin(k * PI * _X) for k in (1, 2)])
G = np.array([[np.mean(_U[i] * _U[j]) for j in range(2)] for i in range(2)])
MU = 2.0 * np.linalg.eigvalsh(G)[0]


def J_true(A):
    dA = np.asarray(A, float) - ASTAR
    return float(dA @ (G @ dA))


def load(data, level, arm):
    """Iterates of one run with the certificates at the CENTRE of iteration k
    (log rows hold the post-iteration control), plus the returned point with
    the terminal certificates of the summary.  The frozen arm logs its points
    directly."""
    rows = list(csv.DictReader(open(os.path.join(data, f"{level}_{arm}_log.csv"))))
    summ = json.load(open(os.path.join(data, f"{level}_{arm}_summary.json")))

    def mk(k, c, r):
        return dict(k=k, c=np.asarray(c, float), Jth=float(r["J_th"]),
                    chi=float(r["chi"]), eg=float(r["eta_g"]),
                    eJ=float(r["eta_J"]), ev=r.get("sa_event", ""))

    out = []
    if arm == "frozen":
        for r in rows:
            out.append(mk(int(float(r["k"])), [float(r["c1"]), float(r["c2"])], r))
        return out, summ
    prev = C0
    for r in rows:
        out.append(mk(int(float(r["k"])), prev, r))
        prev = np.array([float(r["c1"]), float(r["c2"])])
    out.append(dict(k=len(rows), c=prev, Jth=None, chi=float(summ["chi_final"]),
                    eg=float(summ["eta_g_final"]), eJ=float(summ["eta_J_final"]), ev="ret"))
    return out, summ


def centers(rows):
    """The distinct trust-region centres along a run (rejected steps removed)."""
    Pp = [rows[0]["c"]]
    for r in rows[1:]:
        if np.linalg.norm(r["c"] - Pp[-1]) > 0:
            Pp.append(r["c"])
    return np.array(Pp)


# ---- exact closed forms on the plot grid ------------------------------------
g = np.linspace(0.0, 1.0, 401)
_UT = np.stack([(1.0 - np.exp(-LAM[k] * TEND)) / LAM[k] * np.sin((k + 1) * PI * g)
                for k in range(2)])


def control(A):
    return A[0] * np.sin(PI * g) + A[1] * np.sin(2 * PI * g)


def state1(A):
    """Exact state u(., T) at control A."""
    return A[0] * _UT[0] + A[1] * _UT[1]


# ---- state bands from the returned networks (numpy only) -------------------
def mlp_jets(Ws, bs, Z, dirs):
    """Value and, for each input index in `dirs`, first and second directional
    derivatives of the tanh MLP at the rows of Z.  Returns (v, {i: (d1, d2)})."""
    out = {}
    h = Z
    jets = {i: (np.zeros_like(Z), np.zeros_like(Z)) for i in dirs}
    for i in dirs:
        jets[i][0][:, i] = 1.0
    nL = len(Ws)
    for l, (W, b) in enumerate(zip(Ws, bs)):
        a = h @ W.T + b
        aj = {i: (d1 @ W.T, d2 @ W.T) for i, (d1, d2) in jets.items()}
        if l < nL - 1:
            t = np.tanh(a)
            s = 1.0 - t * t
            h = t
            jets = {i: (s * a1, s * a2 - 2.0 * t * s * a1 * a1) for i, (a1, a2) in aj.items()}
        else:
            h = a
            jets = aj
    for i, (d1, d2) in jets.items():
        out[i] = (d1[:, 0], d2[:, 0])
    return h[:, 0], out


def c2_residual(Ws, bs, c, prm):
    """PDE residual r = f - u_t + D u_xx of the C2 network u = x(1-x) t N(x, t, c/6)
    on the n x n midpoint grid of Q = (0,1) x (0,T): its RMS norm `res` (the
    run's convention) and its L2(Q) norm `res_L2Q`."""
    c = np.asarray(c, float)
    n = prm["n"]
    T = prm["T"]
    xs = (np.arange(n) + 0.5) / n
    ts = (np.arange(n) + 0.5) / n * T
    X, TT = np.meshgrid(xs, ts, indexing="ij")
    x, t = X.ravel(), TT.ravel()
    Z = np.column_stack([x, t, np.tile(c / 6.0, (len(x), 1))])
    Nv, J = mlp_jets(Ws, bs, Z, [0, 1])
    (Nx, Nxx), (Nt, _) = J[0], J[1]
    mx = x * (1 - x)
    uxx = t * (-2 * Nv + 2 * (1 - 2 * x) * Nx + mx * Nxx)
    ut = mx * (Nv + t * Nt)
    f = c[0] * np.sin(PI * x) + c[1] * np.sin(2 * PI * x)
    r = f - ut + prm["D"] * uxx
    return dict(res=float(np.sqrt(np.mean(r ** 2))),
                res_L2Q=float(np.sqrt(np.mean(r ** 2) * T)))


def c2_predicted_state(Ws, bs, c, x, prm):
    """u_theta(x, T; c) on the points x."""
    c = np.asarray(c, float)
    T = prm["T"]
    Z = np.column_stack([x, np.full_like(x, T), np.tile(c / 6.0, (len(x), 1))])
    Nv, _ = mlp_jets(Ws, bs, Z, [])
    return x * (1 - x) * T * Nv


def c2_kernel_norm(x, prm, K=4000):
    """||G(x, T; .)||_{L2(Q)} of the heat equation e_t - D e_xx = r, e(0) = 0,
    Dirichlet in x:  sum_k 2 sin^2(k pi x) (1 - exp(-2 D k^2 pi^2 T)) / (2 D k^2 pi^2),
    truncated after K terms with the tail bound 1 / (D pi^2 K)."""
    D, T = prm["D"], prm["T"]
    k = np.arange(1, K + 1)
    lam = D * (k * math.pi) ** 2
    w = (1 - np.exp(-2 * lam * T)) / (2 * lam)
    S = (2 * np.sin(np.outer(x, k) * math.pi) ** 2) @ w
    tail = 1.0 / (D * math.pi ** 2 * K)
    return np.sqrt(S + tail)


def compute_bands(data, c_ret, out_json):
    """Pointwise bands |u - u_theta|(x, T) <= ||G(x, T; .)|| ||r_theta||_{L2(Q)} of
    CPITR and SA-CPITR at their returned controls (Cauchy-Schwarz on the error
    equation; the network satisfies the boundary and initial conditions exactly)."""
    sys.path.insert(0, os.path.join(ROOT, "analysis"))
    from network_quadrature_bound import weights_from_pt       # torch-free reader
    prm = dict(n=256, T=TEND, D=DIFF)
    rec = dict(case="case2_ood_moderate_s0", arms={})
    kn = c2_kernel_norm(g, prm)
    for arm, pre in ARM_FILE.items():
        S = json.load(open(os.path.join(data, f"{pre}_summary.json")))
        assert S["returned_iterate"] == "terminal"
        Ws, bs = weights_from_pt(os.path.join(data, f"{pre}_model_final.pt"))
        c = c_ret[arm]
        n_cert = int(S["args"]["n_cert"])
        run_res = c2_residual(Ws, bs, c, dict(prm, n=n_cert))["res"]
        logged = [float(r["res"]) for r in csv.DictReader(open(os.path.join(data, f"{pre}_log.csv")))]
        rel = min(abs(run_res - L) / L for L in logged)
        info = c2_residual(Ws, bs, c, prm)
        band = kn * info["res_L2Q"]
        u_th = c2_predicted_state(Ws, bs, c, g, prm)
        err = np.abs(state1(c) - u_th)
        ok = bool(np.all(err <= band))
        print(f"{arm}: res(run grid) {run_res:.4e}, log match rel {rel:.1e}; "
              f"max |u - u_theta| {err.max():.2e}, max band {band.max():.2e}, contains: {ok}")
        if rel > 1e-6 or not ok:
            sys.exit(f"{arm}: residual does not reproduce the log or band fails; not written")
        rec["arms"][arm] = dict(checkpoint="model_final.pt", c=c.tolist(),
                                u_theta=u_th.tolist(), band=band.tolist(),
                                res_fine=info["res"], res_L2Q=info["res_L2Q"],
                                res_run_grid=run_res, res_match_rel=rel,
                                contains_exact=ok, max_err=float(err.max()),
                                max_band=float(band.max()))
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(rec, open(out_json, "w"))
    print(f"[ok] {out_json}")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement (default: ROOT/data)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"),
                    help="output folder (default: ROOT/results/figures)")
    ap.add_argument("--recompute_bands", action="store_true",
                    help="recompute the state bands from the checkpoints instead of "
                         "reading <data>/ood/c2_seed0/moderate_bands.json")
    ap.add_argument("--bands_out", default=os.path.join(ROOT, "results", "ood", "moderate_bands.json"),
                    help="where --recompute_bands writes the bands "
                         "(default: ROOT/results/ood/moderate_bands.json)")
    A = ap.parse_args(argv)
    data = os.path.join(A.data, "ood", "c2_seed0")
    os.makedirs(A.out, exist_ok=True)
    out_pdf = os.path.join(A.out, "fig_truth.pdf")

    runs = {(lvl, arm): load(data, lvl, arm) for lvl in ("moderate", "hard")
            for arm in ("frozen", "base", "sa")}
    sa_m, sa_s = runs[("moderate", "sa")]
    ba_m, ba_s = runs[("moderate", "base")]
    fr_m, fr_s = runs[("moderate", "frozen")]
    fr_h, fr_hs = runs[("hard", "frozen")]
    c_sa = np.array(sa_s["validation"]["A_final"], float)
    c_ba = ba_m[-1]["c"]
    c_fr_m = np.array(fr_s["validation"]["A_final"], float)
    c_fr_h = np.array(fr_hs["validation"]["A_final"], float)
    # certified radii: strong convexity turns the terminal bound into a ball
    r_sa = 2.0 * float(sa_s["returned_bound"]) / MU
    r_ba = 2.0 * float(ba_s["returned_bound"]) / MU
    assert np.linalg.norm(c_sa - ASTAR) <= r_sa and np.linalg.norm(c_ba - ASTAR) <= r_ba

    if A.recompute_bands:
        B = compute_bands(data, {"cpitr": c_ba, "sa": c_sa}, A.bands_out)
    else:
        B = json.load(open(os.path.join(data, "moderate_bands.json")))

    # ---- data dict in the format of the per-case ground-truth figures ----
    def iters(rows):
        return [dict(k=r["k"], Jth=r["Jth"], eJ=r["eJ"], J_true=J_true(r["c"]))
                for r in rows if r["Jth"] is not None]

    D = dict(dom="x", ctrl_label="$z(x)$", state_label="$u(x,1)$", J_ref=0.0,
             grid_ctrl=g.tolist(), grid_state=g.tolist(),
             z_ref=control(ASTAR).tolist(), u_ref=state1(ASTAR).tolist(),
             bands=B,
             arms={"cpitr": dict(iters=iters(ba_m), ret=dict(c=c_ba, z=control(c_ba), u=state1(c_ba))),
                   "sa": dict(iters=iters(sa_m), ret=dict(c=c_sa, z=control(c_sa), u=state1(c_sa))),
                   "frozen": dict(iters=iters(fr_m), ret=dict(c=c_fr_m, z=control(c_fr_m),
                                                              u=state1(c_fr_m)))})

    rc()
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.6))
    (axA, axB), (axC, axD) = axes

    # (a) design space ------------------------------------------------------
    ax = axA
    ax.add_patch(Rectangle((-1, -1), 4, 4, facecolor=C_BOX, alpha=0.08,
                           edgecolor=C_BOX, lw=0.8, ls=":"))
    ax.annotate("training box $T$", (-0.85, -0.85), color=C_BOX, fontsize=8)
    Pb, Ps = centers(ba_m), centers(sa_m)

    def draw_paths(a, inset=False):
        s = 0.6 if inset else 1.0
        a.plot(Pb[:, 0], Pb[:, 1], "-", color=C_BASE, lw=5.5 * s, alpha=0.30,
               solid_capstyle="round", zorder=3)
        a.plot(Pb[:, 0], Pb[:, 1], "o", color=C_BASE, ms=5.5 * s, alpha=0.55,
               mec="none", zorder=3)
        a.plot(Ps[:, 0], Ps[:, 1], ls=(0, (4, 2)), color=C_SA, lw=1.1, zorder=5)
        a.plot(Ps[:, 0], Ps[:, 1], "o", color=C_SA, ms=2.6, zorder=6)
        a.plot(*c_fr_m, "x", color=C_FROZEN, ms=7 * s, mew=2, zorder=4)
        a.plot(*ASTAR, "*", color=C_TRUTH, ms=13 * s, zorder=2, alpha=0.85)

    draw_paths(ax)
    ax.plot([1.0, c_fr_m[0]], [1.0, c_fr_m[1]], ls=STY["frozen"]["ls"],
            color=C_FROZEN, lw=1.2, zorder=2)
    ax.plot(*c_fr_h, "x", color=C_FROZEN, ms=7, mew=2, zorder=4)
    ax.annotate("frozen (hard level):\n$1.04$ from $c^\\star$",
                c_fr_h, textcoords="offset points", xytext=(-100, -2),
                color="#6b747d", fontsize=7.2)
    ax.plot(1.0, 1.0, "o", color=C_TRUTH, ms=5, zorder=7)
    ax.annotate("$c_0$", (1.0, 1.0), textcoords="offset points", xytext=(-12, -2))
    ax.annotate("$c^\\star$", ASTAR, textcoords="offset points", xytext=(6, -10))
    ax.plot([], [], "-", color=C_BASE, lw=5, alpha=0.35, label="CPITR")
    ax.plot([], [], ls=(0, (4, 2)), color=C_SA, lw=1.1, marker="o", ms=2.6,
            label="SA-CPITR")
    ax.plot([], [], ls=STY["frozen"]["ls"], color=C_FROZEN, marker="x",
            label="frozen surrogate")
    ax.set_xlim(-1.3, 6.6); ax.set_ylim(-1.3, 3.6)
    ax.set_xlabel("$c_1$"); ax.set_ylabel("$c_2$")
    ax.set_title("(a) design space: iterates against the exact optimum")
    ax.legend(loc="upper left", framealpha=0.9)

    def draw_balls(a):
        draw_paths(a, inset=True)
        a.add_patch(Circle(ASTAR, r_ba, fc="none", ec=C_BASE, lw=1.0, ls="--", zorder=7))
        a.add_patch(Circle(ASTAR, r_sa, fc=C_TUBE, alpha=0.45, ec=C_TUBE, lw=0.8, zorder=7))
        a.set_aspect("equal", adjustable="box")

    axi = P.zoom(ax, [0.64, 0.03, 0.34, 0.40], (4.9835, 5.0125), (1.986, 2.012),
                 draw_balls, ticks=False)
    axi.annotate(f"$r={r_ba:.1e}$ (CPITR)\n$r={r_sa:.1e}$ (SA-CPITR)", (0.97, 0.03),
                 xycoords="axes fraction", fontsize=5.4, ha="right",
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))

    # (b)-(d): the panels of the per-case ground-truth figures --------------
    P.panel_b(axB, D, show_Jref=False, lin_inset=True, main_bands=False,
              center_k=7.0, window_radius=3.2, xlim=(3.8, 10.2),
              rect=[0.06, 0.07, 0.24, 0.36], legend_loc="upper right")
    P.panel_c(axC, D, rect=[0.20, 0.05, 0.40, 0.42], y_decimals=2)
    P.panel_d(axD, D, ylim=(3.3165, 3.319), dx=0.012,
              rect=(0.24, 0.05, 0.36, 0.38), legend_loc="upper right")

    fig.tight_layout()
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[ok] {out_pdf}")


if __name__ == "__main__":
    main()
