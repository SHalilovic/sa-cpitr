"""PDE fields of the SA-CPITR runs: surrogate against reference solver.

Produces (in --out):
  fig_fields.pdf       the state at the final control, one row per case C1-C6:
                       surrogate | reference | |difference| as heat maps for
                       the 2-D and space-time cases; for the steady 1-D cases
                       the state (with the target, and u_max on C6), the
                       pointwise error, and the final control function against
                       the reference optimum.
  fig_evolution.pdf    C4 wave: the state at c_0, an intermediate and the final
                       control (surrogate and reference), the terminal state
                       u_h(., T) against the target, and the terminal error.
  fig_sensitivity.pdf  one sensitivity du/dc_k at the final control (k = the
                       largest |c_k|), surrogate against reference, for C4, C5
                       and C6 (C4: the terminal profile at t = T).

Nothing is re-optimized.  The reference fields and sensitivities come from the
classical solvers of src/solvers/ at the mesh level of the run's anchors; the
surrogate fields come from the network each run saved.  The surrogate is
evaluated with the TERMINAL weights at every control shown (a run saves only
its best and final network).

Requirements: numpy/scipy/matplotlib and PyTorch (a CPU build is enough) to
evaluate the checkpoints.  Helpers are shared with the analysis scripts:
analysis/field_tools.py (grids, reference fields, checkpoint loading) and
analysis/analyze_campaign.py (log reading and alignment).

Inputs (read only):
  <data>/campaign/<run>/<case>/{summary.json, log.csv, model_final.pt}
                                        (default run: sa_cpitr)
  src/solvers/reference_optima.json     the reference optima c*_ref
  src/caseN_*.py                        the case definitions (network layout)

Usage, from the root of the supplement:
    python figures/fig_fields.py
    python figures/fig_fields.py --data data --out results/figures --grid 121
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import field_tools as vf                                                   # noqa: E402
from analyze_campaign import (_Args, build_solver, centre_sequence, controls_of,   # noqa: E402
                              guess_c0, load_run, reference_optimum, series_of)
from sa_cpitr.hybrid_cert import solver_kwargs_from_args                  # noqa: E402

REF_OPTIMA = os.path.join(ROOT, "src", "solvers", "reference_optima.json")

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
})
CASES = ["case1", "case2", "case3", "case4", "case5", "case6"]
LABEL = {"case1": "C1 Poisson 2D", "case2": "C2 heat (x,t)", "case3": "C3 semilinear",
         "case4": "C4 wave (x,t)", "case5": "C5 Burgers", "case6": "C6 state-constrained"}
MODULE = {"case1": "case1_poisson2d", "case2": "case2_heat1d", "case3": "case3_semilinear1d",
          "case4": "case4_wave_spline", "case5": "case5_burgers_budget_gap",
          "case6": "case6_state_constraint"}


class Runs:
    """Per-case inputs of the figures (read once per case)."""

    def __init__(self, data, run, grid, checkpoint):
        self.root = os.path.join(data, "campaign")
        self.run = run
        self.grid = grid
        self.checkpoint = checkpoint
        with open(REF_OPTIMA) as f:
            self.ref = json.load(f)
        self._cache = {}

    def prepare(self, ck):
        if ck not in self._cache:
            self._cache[ck] = self._prepare(ck)
        return self._cache[ck]

    def _prepare(self, ck):
        rec = load_run(self.root, self.run, {ck})[ck]
        S = rec["summary"]
        args = _Args(S.get("args") or {})
        kw = solver_kwargs_from_args(ck, args)
        p = int(S.get("p", 0)) or len(S.get("c_final") or [])
        sol = build_solver(ck, kw)
        grid = vf.make_grid(ck, args, self.grid)
        ser = series_of(rec["rows"], S)
        C_log = controls_of(rec["rows"], p)
        c0, _ = guess_c0(ck, kw, rec["rows"], ser)
        X = centre_sequence(C_log, c0)            # c_0, c_1, ..., c_final
        if ck in self.ref:
            c_ref = np.array(self.ref[ck]["c_ref"], float)
        else:                                     # not tabulated: solve for it
            c_ref = np.array(reference_optimum(ck, kw, 1, 300)["c_ref"], float)
        ckpt = os.path.join(rec["dir"], self.checkpoint)
        case, net, device = vf.load_surrogate(ck, MODULE[ck], args, ckpt)
        return dict(rec=rec, S=S, args=args, sol=sol, grid=grid, X=X, p=p,
                    c_ref=c_ref, net=net, device=device)


def heat(ax, Z, grid, title, log=False, vlim=None, cbar=True):
    # Z[i, j] = u(x_i, y_j) or u(x_i, t_j); imshow(Z.T) puts x horizontally and
    # the second coordinate vertically, so the extent and labels follow that.
    Aa = Z.T
    if grid["kind"] == "xt":
        extent = (0.0, 1.0, 0.0, grid["Tmax"]); xl, yl = "$x$", "$t$"
    else:
        extent = grid["extent"]; xl, yl = grid["xlabel"], grid["ylabel"]
    kw = dict(origin="lower", extent=extent,
              aspect=("equal" if grid["kind"] == "2d" else "auto"))
    if log:
        pos = Aa[np.isfinite(Aa) & (Aa > 0)]
        floor = max(pos.min(), Aa.max() * 1e-8) if pos.size else 1e-16
        im = ax.imshow(np.maximum(Aa, floor), norm=LogNorm(), cmap="magma", **kw)
    else:
        if vlim is not None:
            kw.update(vmin=vlim[0], vmax=vlim[1])
        im = ax.imshow(Aa, cmap="viridis", **kw)
    ax.set_title(title)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    if cbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=6)
    return im


# ------------------------------------------------------------ fig_fields
def fig_fields(R, out):
    fig, axes = plt.subplots(len(CASES), 3, figsize=(7.2, 2.15 * len(CASES)))
    for i, ck in enumerate(CASES):
        P = R.prepare(ck)
        c_fin = P["X"][-1]
        grid = P["grid"]
        u_ref = vf.ref_field(P["sol"], grid, c_fin)
        u_sur, _ = vf.surrogate_field(P["net"], grid, c_fin, P["p"], P["device"])
        tgt = vf.target_field(ck, P["sol"], grid, P["args"])
        err = np.abs(u_sur - u_ref)
        if grid["kind"] == "1d":
            x = grid["x"]
            ax = axes[i, 0]
            ax.plot(x, u_sur, color="#0f7c8a", lw=1.3, label=r"surrogate $u_\theta$")
            ax.plot(x, u_ref, "--", color="#444444", lw=1.0, label="reference $u_h$")
            if tgt is not None:
                ax.plot(x, tgt, ":", color="#d9781e", lw=1.0, label="target $u_d$")
            if ck == "case6":
                # state bound u_max on the constrained subdomain [0.4, 0.6]
                ax.axhline(0.06, color="#c0392b", lw=0.8, ls="-.", label=r"$u_{\max}$")
                ax.axvspan(0.4, 0.6, color="gray", alpha=0.12, lw=0)
            ax.set_title(f"{LABEL[ck]}: final state"); ax.set_xlabel("$x$"); ax.legend(fontsize=6, frameon=False)
            ax = axes[i, 1]
            ax.semilogy(x, np.maximum(err, 1e-16), color="#c0392b", lw=1.2)
            ax.set_title(r"$|u_\theta-u_h|$ at the final control"); ax.set_xlabel("$x$")
            ax = axes[i, 2]
            # control function at the final iterate and at the reference optimum
            _, (xx, zfin) = vf.control_function(ck, c_fin, P["args"], grid)
            _, (xx, zref) = vf.control_function(ck, P["c_ref"], P["args"], grid)
            ax.plot(xx, zfin, color="#5ec962", lw=1.3, label="final control")
            ax.plot(xx, zref, "--", color="#444444", lw=1.0, label="reference optimum")
            ax.set_title("control function"); ax.set_xlabel("$x$"); ax.legend(fontsize=6, frameon=False)
        else:
            vlim = (min(u_sur.min(), u_ref.min()), max(u_sur.max(), u_ref.max()))
            heat(axes[i, 0], u_sur, grid, f"{LABEL[ck]}: surrogate $u_\\theta$", vlim=vlim)
            heat(axes[i, 1], u_ref, grid, "reference $u_h$", vlim=vlim)
            heat(axes[i, 2], err, grid, r"$|u_\theta-u_h|$", log=True)
    fig.tight_layout()
    path = os.path.join(out, "fig_fields.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------- fig_evolution
def fig_evolution(R, out):
    ck = "case4"
    P = R.prepare(ck)
    grid = P["grid"]; X = P["X"]
    idx = [0, max(1, (len(X) - 1) // 2), len(X) - 1]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6))
    vmax = 0.0
    fields = []
    for i in idx:
        u_ref = vf.ref_field(P["sol"], grid, X[i])
        u_sur, _ = vf.surrogate_field(P["net"], grid, X[i], P["p"], P["device"])
        fields.append((u_sur, u_ref)); vmax = max(vmax, u_ref.max(), u_sur.max())
    for j, (i, (u_sur, u_ref)) in enumerate(zip(idx, fields)):
        heat(axes[0, j], u_sur, grid, f"surrogate, $c_{{{i}}}$", vlim=(0, vmax), cbar=(j == 2))
        heat(axes[1, j], u_ref, grid, f"reference, $c_{{{i}}}$", vlim=(0, vmax), cbar=(j == 2))
    # terminal profile against the target u_d = 0.15 sin(pi x)
    ax = axes[0, 3]
    x = grid["x"]
    for (i, (u_sur, u_ref)), col in zip(zip(idx, fields), ["#3b528b", "#21918c", "#5ec962"]):
        ax.plot(x, u_ref[:, -1], color=col, lw=1.2, label=f"$u_h(\\cdot,T)$ at $c_{{{i}}}$")
    ax.plot(x, 0.15 * np.sin(np.pi * x), "--", color="#444444", lw=1.0, label="target $u_d$")
    ax.set_title("terminal state vs target"); ax.set_xlabel("$x$"); ax.legend(fontsize=5.5, frameon=False)
    ax = axes[1, 3]
    u_sur, u_ref = fields[-1]
    ax.semilogy(x, np.maximum(np.abs(u_sur[:, -1] - u_ref[:, -1]), 1e-16), color="#c0392b", lw=1.2)
    ax.set_title(r"$|u_\theta-u_h|(\cdot,T)$ at the final control"); ax.set_xlabel("$x$")
    fig.tight_layout()
    path = os.path.join(out, "fig_evolution.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# -------------------------------------------------------- fig_sensitivity
def fig_sensitivity(R, out):
    cases = ["case4", "case5", "case6"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    for ax, ck in zip(axes, cases):
        P = R.prepare(ck)
        grid = P["grid"]; c_fin = P["X"][-1]
        k = int(np.argmax(np.abs(c_fin)))
        w_ref = vf.ref_sensitivity(P["sol"], grid, c_fin, k)
        _, w_sur = vf.surrogate_field(P["net"], grid, c_fin, P["p"], P["device"], sens_k=k)
        if grid["kind"] == "1d":
            ax.plot(grid["x"], w_sur, color="#0f7c8a", lw=1.3, label=r"surrogate $\partial_{c_k}u_\theta$")
            ax.plot(grid["x"], w_ref, "--", color="#444444", lw=1.0, label=r"reference $\partial_{c_k}u_h$")
            ax.set_xlabel("$x$")
        else:   # space-time: the terminal profile
            ax.plot(grid["x"], w_sur[:, -1], color="#0f7c8a", lw=1.3, label=r"surrogate $\partial_{c_k}u_\theta(\cdot,T)$")
            ax.plot(grid["x"], w_ref[:, -1], "--", color="#444444", lw=1.0, label=r"reference $\partial_{c_k}u_h(\cdot,T)$")
            ax.set_xlabel("$x$")
        ax.set_title(f"{LABEL[ck]}, $k={k+1}$")
        ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    path = os.path.join(out, "fig_sensitivity.pdf")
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
    ap.add_argument("--run", default="sa_cpitr",
                    help="run folder under <data>/campaign (default: sa_cpitr)")
    ap.add_argument("--grid", type=int, default=121,
                    help="points per dimension of the plotting grid")
    ap.add_argument("--checkpoint", default="model_final.pt")
    A = ap.parse_args(argv)
    os.makedirs(A.out, exist_ok=True)
    R = Runs(A.data, A.run, A.grid, A.checkpoint)
    for make in (fig_fields, fig_evolution, fig_sensitivity):
        print("wrote", make(R, A.out))


if __name__ == "__main__":
    main()
