#!/usr/bin/env python3
"""Field figures: how the PDE state, the control and one sensitivity evolve
along the optimization, against the numerical ground truth.

Companion to analysis/analyze_campaign.py, whose log reading, log alignment
and reference optima it reuses.  That script plots convergence and
trust-region quantities; this module provides the reference-solver,
checkpoint and grid helpers for the FIELDS and, run as a script, draws per
run and case:

  1. <case>_field.png       the state u at the initial, an intermediate and
                            the final control, each as
                            surrogate | reference | |difference|
                            (2-D and space-time cases as heat maps, steady
                            1-D cases as line plots with the state at the
                            reference optimum c* overlaid), plus the target.
  2. <case>_control.png     the control FUNCTION that the coefficient vector
                            parametrizes -- z(x), g(t), or the 2-D source --
                            along the same iterates, compared with the
                            control at the reference optimum.
  3. <case>_sensitivity.png ONE sensitivity field d u / d c_k at the final
                            control: surrogate | reference | |difference|.
                            One component only, by design: p of them would
                            be unreadable and would say the same thing.

CPU only.  Nothing is re-optimized and no PDE is solved inside a loop: the
reference fields come from the classical solvers of src/solvers/ and the
surrogate fields from the checkpoint each run saved.

Usage, from the root of the supplement.  Run directories are looked up as
<root>/<run>; --outdir is relative to --root unless it is absolute:

    python analysis/field_tools.py --root data/campaign                  # all runs, all cases
    python analysis/field_tools.py --root data/campaign --cases case5 case6
    python analysis/field_tools.py --root data/campaign --no_surrogate   # reference side only
    python analysis/field_tools.py --root data/campaign --checkpoint model_best.pt

TORCH.  The surrogate columns need PyTorch (CPU build is enough) and the
`model_final.pt` written by the run.  If torch is missing or a checkpoint
cannot be loaded, the script says so once and draws the reference side
only, rather than failing.

AN IMPORTANT LABELLING CAVEAT.  A run checkpoints only the best and the
final network, not one network per iteration, because the surrogate is
refined continuously and per-iteration checkpoints would multiply the run
size.  The surrogate panels therefore show

    u_theta( . ; c_k )  with the TERMINAL weights,

i.e. the terminal surrogate's control-to-state map evaluated at the
trajectory's controls -- not the network as it stood at iteration k.  This
is stated on every figure.  The reference panels have no such caveat: they
are solved at c_k exactly.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
# the method's code (cpitr_core, case modules, solvers/, sa_cpitr/) lives in
# src/ next to analysis/
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from solvers.basis import bspline_basis as bspline_basis_np
from sa_cpitr.hybrid_cert import solver_kwargs_from_args

# log reading, log alignment and reference optima are shared with the
# analysis script
from analyze_campaign import (CASE_KEYS, DEFAULT_RUNS, RUN_LABEL, PERMUTATION_CASES,
                        _Args, _f, align_actuators, build_solver,
                        centre_sequence, controls_of, guess_c0,
                        kwargs_signature, load_run, reference_optimum,
                        series_of)

PI = math.pi

# ---------------------------------------------------------------- per case
# kind: "1d"  steady 1-D state u(x)            -> line plots
#       "2d"  steady 2-D state u(x,y)          -> heat maps
#       "xt"  1-D space-time state u(x,t)      -> heat maps
FIELD_KIND = {"case1": "2d", "case2": "xt", "case3": "1d", "case4": "xt",
              "case5": "1d", "case6": "1d"}

# control function kind: "1dx" z(x), "1dt" g(t), "2d" f(x,y)
CONTROL_KIND = {"case1": "2d", "case2": "1dx", "case3": "1dx", "case4": "1dt",
                "case5": "1dx", "case6": "1dx"}

FIELD_LABEL = {"case1": "$s$", "case2": "$s$", "case3": "$u$", "case4": "$u$",
               "case5": "$u$", "case6": "$u$"}

_TORCH_NOTE_SHOWN = [False]


# ==========================================================================
# grids
# ==========================================================================
def make_grid(case_key, args, n):
    """Evaluation grid; returns a dict describing the plotting geometry."""
    kind = FIELD_KIND[case_key]
    x = np.linspace(0.0, 1.0, n)
    if kind == "1d":
        return dict(kind=kind, x=x, shape=(n,))
    if kind == "2d":
        X, Y = np.meshgrid(x, x, indexing="ij")
        return dict(kind=kind, x=x, y=x, X=X, Y=Y, shape=(n, n),
                    extent=(0.0, 1.0, 0.0, 1.0),
                    xlabel="$x$", ylabel="$y$")
    T = float(getattr(args, "T", 1.0) or 1.0)
    t = np.linspace(0.0, T, n)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    return dict(kind=kind, x=x, t=t, X=X, T=Tt, shape=(n, n), Tmax=T,
                extent=(0.0, T, 0.0, 1.0), xlabel="$t$", ylabel="$x$")


# ==========================================================================
# reference side
# ==========================================================================
def ref_field(sol, grid, c):
    """The reference state on the plotting grid."""
    f = sol.state(np.asarray(c, float))
    return _eval_ref_field(f, grid)


def _eval_ref_field(f, grid):
    if grid["kind"] == "1d":
        return np.asarray(f.u(grid["x"]), float).ravel()
    if grid["kind"] == "2d":
        v = f.u(grid["X"].ravel(), grid["Y"].ravel())
        return np.asarray(v, float).reshape(grid["shape"])
    v = f.u(grid["X"].ravel(), grid["T"].ravel())
    return np.asarray(v, float).reshape(grid["shape"])


def ref_sensitivity(sol, grid, c, k):
    """d u / d c_k from the reference solver (a tangent solve)."""
    c = np.asarray(c, float)
    f = sol.state(c)
    tangents = sol.tangents(c, f)
    return _eval_ref_field(tangents[k], grid)


# ==========================================================================
# surrogate side
# ==========================================================================
def load_surrogate(case_key, mod_name, args, ckpt_path):
    """Rebuild the case exactly as the run did and load its checkpoint.

    The case configuration (CLI defaults of the case script) is read from
    src/<mod_name>.py; the constructor arguments come from the run's args.
    """
    import torch
    from sa_cpitr.case_config import read_case_config
    import importlib
    from cpitr_core import Case

    mod = importlib.import_module(mod_name)
    best = None
    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, type) and issubclass(obj, Case) and obj is not Case:
            if best is None or issubclass(obj, best):
                best = obj
    if best is None:
        raise RuntimeError(f"no Case subclass in {mod_name}")
    cfg = read_case_config(mod_name, SRC)
    case = cfg.build(best, args)
    device = torch.device("cpu")
    net = case.build_net(args, device)
    state = torch.load(ckpt_path, map_location=device)
    net.load_state_dict(state)
    net.eval()
    return case, net, device


def surrogate_field(net, grid, c, p, device, sens_k=None):
    """u_theta on the plotting grid (and optionally d u_theta / d c_k).

    The dtype is taken FROM THE NETWORK (the runs train in float64), not
    assumed: mixing float32 inputs into a float64 network raises inside
    the first linear layer, and that failure must not be silent.
    """
    import torch
    dt = next(net.parameters()).dtype
    if grid["kind"] == "1d":
        pts = grid["x"].reshape(-1, 1)
    elif grid["kind"] == "2d":
        pts = np.stack([grid["X"].ravel(), grid["Y"].ravel()], 1)
    else:
        pts = np.stack([grid["X"].ravel(), grid["T"].ravel()], 1)
    coords = torch.tensor(pts, dtype=dt, device=device)
    C = torch.tensor(np.asarray(c, float).reshape(1, -1), dtype=dt,
                     device=device).expand(coords.shape[0], p).clone()
    if sens_k is None:
        with torch.no_grad():
            u = net(coords, C)
        return np.asarray(u.cpu().numpy(), float).reshape(grid["shape"]), None
    C.requires_grad_(True)
    u = net(coords, C)
    v = torch.autograd.grad(u.sum(), C, create_graph=False)[0][:, sens_k]
    return (np.asarray(u.detach().cpu().numpy(), float).reshape(grid["shape"]),
            np.asarray(v.detach().cpu().numpy(), float).reshape(grid["shape"]))


# ==========================================================================
# control functions
# ==========================================================================
def control_function(case_key, c, args, grid, n=401):
    """The control FUNCTION the coefficient vector parametrizes.

    Returns (kind, payload).  The formulas are exactly those of the case
    definitions; nothing here is re-derived.
    """
    c = np.asarray(c, float).ravel()
    kind = CONTROL_KIND[case_key]
    if kind == "2d":                                    # C1 source
        X, Y = grid["X"], grid["Y"]
        return kind, c[0] * np.sin(PI * X) * np.sin(PI * Y)
    x = np.linspace(0.0, 1.0, n)
    if case_key == "case2":
        return kind, (x, c[0] * np.sin(PI * x) + c[1] * np.sin(2 * PI * x))
    if case_key == "case3":
        modes = np.stack([math.sqrt(2.0) * np.sin((k + 1) * PI * x)
                          for k in range(len(c))], 1)
        return kind, (x, modes @ c)
    if case_key == "case4":                             # g(t) on [0,T]
        T = float(getattr(args, "T", 1.0) or 1.0)
        t = np.linspace(0.0, T, n)
        B = bspline_basis_np(t / T, len(c))
        return kind, (t, B @ c)
    B = bspline_basis_np(x, len(c))                     # C5, C6: z(x)
    return kind, (x, B @ c)


CONTROL_AXLABEL = {"case2": ("$x$", "$z(x)$"), "case3": ("$x$", "$z(x)$"),
                   "case4": ("$t$", "$g(t)$"), "case5": ("$x$", "$z(x)$"),
                   "case6": ("$x$", "$z(x)$")}


# ==========================================================================
# targets
# ==========================================================================
def target_field(case_key, sol, grid, args):
    """The tracking target, as a field on the plotting grid, or None."""
    if case_key == "case1":
        return ref_field(sol, grid, [7.5])
    if case_key == "case2":
        return ref_field(sol, grid, [5.0, 2.0])
    if case_key == "case3":
        return 0.2 * np.sin(PI * grid["x"])
    if case_key == "case5":
        return 0.30 * np.sin(PI * grid["x"])
    if case_key == "case6":
        return float(getattr(args, "u_target", 0.15)) * np.sin(PI * grid["x"])
    return None                                          # C4: target at t=T


# ==========================================================================
# plotting helpers
# ==========================================================================
def _heat(ax, Z, grid, title, cmap="viridis", vlim=None, log=False):
    A = Z.T if grid["kind"] in ("2d", "xt") else Z
    kw = dict(origin="lower", extent=grid["extent"], cmap=cmap,
              aspect=("equal" if grid["kind"] == "2d" else "auto"))
    if log:
        from matplotlib.colors import LogNorm
        pos = A[np.isfinite(A) & (A > 0)]
        floor = max(pos.min(), A.max() * 1e-8) if pos.size else 1e-16
        im = ax.imshow(np.maximum(A, floor), norm=LogNorm(), **kw)
    else:
        if vlim is not None:
            kw.update(vmin=vlim[0], vmax=vlim[1])
        im = ax.imshow(A, **kw)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(grid["xlabel"], fontsize=8)
    ax.set_ylabel(grid["ylabel"], fontsize=8)
    ax.tick_params(labelsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)


def figure_field(case_key, run, rec, sol, grid, picks, surro, outpath,
                 args, c_ref=None, dpi=140):
    """Rows: the selected controls.  Cols: surrogate | reference | error."""
    rows = list(picks)                    # [(label, c), ...]
    tgt = target_field(case_key, sol, grid, args)
    n_extra = 1 if tgt is not None else 0
    ncol = 3
    fig, axes = plt.subplots(len(rows) + n_extra, ncol,
                             figsize=(4.6 * ncol, 3.3 * (len(rows) + n_extra)),
                             squeeze=False)

    ref_all = []
    for (lab, c) in rows:
        ref_all.append(ref_field(sol, grid, c))
    u_opt = None
    if c_ref is not None and grid["kind"] == "1d":
        try:
            u_opt = ref_field(sol, grid, c_ref)
        except Exception:                                       # noqa: BLE001
            u_opt = None
    # one colour scale across the STATE rows so the evolution is readable;
    # the target keeps its own, since it is a different object
    lo = min(float(np.nanmin(r)) for r in ref_all)
    hi = max(float(np.nanmax(r)) for r in ref_all)

    for i, ((lab, c), uref) in enumerate(zip(rows, ref_all)):
        uth = None
        if surro is not None:
            try:
                uth, _ = surrogate_field(surro["net"], grid, c, surro["p"],
                                         surro["device"])
            except Exception as exc:                            # noqa: BLE001
                surro.setdefault("errors", []).append(
                    f"{lab}: {type(exc).__name__}: {exc}")
        if grid["kind"] == "1d":
            ax = axes[i][0]
            if uth is not None:
                ax.plot(grid["x"], uth, lw=1.8, color="tab:blue",
                        label=r"$u_\theta$ (terminal weights)")
            ax.plot(grid["x"], uref, lw=1.6, ls="--", color="k",
                    label="$u_{ref}$")
            if tgt is not None:
                ax.plot(grid["x"], tgt, lw=1.0, color="0.6", label="$u_d$")
            ax.set_title(f"{lab}: state", fontsize=9)
            ax.set_xlabel("$x$"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
            ax = axes[i][1]
            ax.plot(grid["x"], uref, lw=1.6, color="k", label="$u_{ref}(c_k)$")
            if u_opt is not None:
                ax.plot(grid["x"], u_opt, lw=1.3, ls="--", color="tab:green",
                        label="$u_{ref}(c^*)$")
            ax.set_title(f"{lab}: reference state vs the optimum", fontsize=9)
            ax.set_xlabel("$x$"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
            ax = axes[i][2]
            if uth is not None:
                e = np.abs(uth - uref)
                # the state vanishes at both ends, so the pointwise error does
                # too; floor the log axis relative to the peak rather than at
                # machine zero, or the panel is all boundary
                top = float(np.max(e)) if np.any(e > 0) else 1.0
                ax.semilogy(grid["x"], np.maximum(e, top * 1e-12), lw=1.4,
                            color="tab:red")
                ax.set_ylim(top * 1e-9, top * 3)
                ax.set_title(f"{lab}: $|u_\\theta-u_{{ref}}|$", fontsize=9)
            else:
                ax.set_title("(no surrogate)", fontsize=9); ax.axis("off")
            ax.set_xlabel("$x$"); ax.grid(alpha=0.3, which="both")
        else:
            if uth is not None:
                _heat(axes[i][0], uth, grid,
                      f"{lab}: $u_\\theta$ (terminal weights)", vlim=(lo, hi))
            else:
                axes[i][0].axis("off")
                axes[i][0].set_title("(no surrogate)", fontsize=9)
            _heat(axes[i][1], uref, grid, f"{lab}: $u_{{ref}}$", vlim=(lo, hi))
            if uth is not None:
                _heat(axes[i][2], np.abs(uth - uref), grid,
                      f"{lab}: $|u_\\theta-u_{{ref}}|$", cmap="magma", log=True)
            else:
                axes[i][2].axis("off")

    if tgt is not None:
        r = len(rows)
        if grid["kind"] == "1d":
            axes[r][1].plot(grid["x"], tgt, lw=1.8, color="0.3")
            axes[r][1].set_title("tracking target $u_d$", fontsize=9)
            axes[r][1].set_xlabel("$x$"); axes[r][1].grid(alpha=0.3)
            axes[r][0].axis("off"); axes[r][2].axis("off")
        else:
            axes[r][0].axis("off"); axes[r][2].axis("off")
            _heat(axes[r][1], tgt, grid, "tracking target (own scale)")

    cav = ("surrogate panels use the TERMINAL network evaluated at $c_k$ "
           "(runs checkpoint the final network, not one per iteration); "
           "reference panels are solved at $c_k$ exactly")
    fig.suptitle(f"{rec['name']}  |  {RUN_LABEL.get(run, run)}  |  state field "
                 f"along the optimization\n{cav}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)


def figure_control(case_key, run, rec, grid, picks, c_ref, outpath, args,
                   surro=None, sol=None, dpi=140):
    kind = CONTROL_KIND[case_key]

    if kind == "2d":
        fig, axes = plt.subplots(1, len(picks) + 1,
                                 figsize=(4.6 * (len(picks) + 1), 3.6),
                                 squeeze=False)
        fields = [control_function(case_key, c, args, grid)[1]
                  for _, c in picks]
        fields.append(control_function(case_key, c_ref, args, grid)[1])
        lo = min(float(np.min(f)) for f in fields)
        hi = max(float(np.max(f)) for f in fields)
        labs = [p[0] for p in picks] + ["reference optimum $c^*$"]
        for j, (lab, F) in enumerate(zip(labs, fields)):
            _heat(axes[0][j], F, grid, lab, vlim=(lo, hi))
        fig.suptitle(f"{rec['name']}  |  {RUN_LABEL.get(run, run)}  |  "
                     f"control function $f(x,y;c)$", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.savefig(outpath, dpi=dpi); plt.close(fig)
        return

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    cmap = plt.get_cmap("viridis")
    for j, (lab, c) in enumerate(picks):
        _, (t, z) = control_function(case_key, c, args, grid)
        ax.plot(t, z, lw=1.8, color=cmap(0.15 + 0.7 * j / max(len(picks) - 1, 1)),
                label=lab)
    _, (t, z) = control_function(case_key, c_ref, args, grid)
    ax.plot(t, z, lw=2.0, ls="--", color="k", label="reference optimum $c^*$")
    xl, yl = CONTROL_AXLABEL.get(case_key, ("$x$", "control"))
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{rec['name']}  |  {RUN_LABEL.get(run, run)}  |  "
                 f"control function along the optimization", fontsize=10)
    fig.tight_layout(); fig.savefig(outpath, dpi=dpi); plt.close(fig)


def figure_sensitivity(case_key, run, rec, sol, grid, c, k, surro, outpath,
                       dpi=140):
    vref = ref_sensitivity(sol, grid, c, k)
    vth = None
    if surro is not None:
        try:
            _, vth = surrogate_field(surro["net"], grid, c, surro["p"],
                                     surro["device"], sens_k=k)
        except Exception as exc:                                # noqa: BLE001
            surro.setdefault("errors", []).append(
                f"sensitivity: {type(exc).__name__}: {exc}")
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 3.8), squeeze=False)
    ttl = f"$\\partial u/\\partial c_{{{k + 1}}}$"
    if grid["kind"] == "1d":
        ax = axes[0][0]
        if vth is not None:
            ax.plot(grid["x"], vth, lw=1.8, color="tab:blue",
                    label="surrogate")
        ax.plot(grid["x"], vref, lw=1.6, ls="--", color="k", label="reference")
        ax.set_title(ttl, fontsize=9); ax.set_xlabel("$x$")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        axes[0][1].plot(grid["x"], vref, lw=1.6, color="k")
        axes[0][1].set_title(ttl + " (reference)", fontsize=9)
        axes[0][1].set_xlabel("$x$"); axes[0][1].grid(alpha=0.3)
        if vth is not None:
            axes[0][2].semilogy(grid["x"],
                                np.maximum(np.abs(vth - vref), 1e-300),
                                lw=1.4, color="tab:red")
            axes[0][2].set_title("absolute difference", fontsize=9)
            axes[0][2].set_xlabel("$x$")
            axes[0][2].grid(alpha=0.3, which="both")
        else:
            axes[0][2].axis("off")
    else:
        lo, hi = float(np.min(vref)), float(np.max(vref))
        if vth is not None:
            _heat(axes[0][0], vth, grid, ttl + " (surrogate)", vlim=(lo, hi))
        else:
            axes[0][0].axis("off")
        _heat(axes[0][1], vref, grid, ttl + " (reference)", vlim=(lo, hi))
        if vth is not None:
            _heat(axes[0][2], np.abs(vth - vref), grid, "absolute difference",
                  cmap="magma", log=True)
        else:
            axes[0][2].axis("off")
    fig.suptitle(f"{rec['name']}  |  {RUN_LABEL.get(run, run)}  |  "
                 f"one sensitivity at the final control "
                 f"(component {k + 1}; the other $p-1$ are analogous)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(outpath, dpi=dpi); plt.close(fig)


# ==========================================================================
# main
# ==========================================================================
CASE_MODULES = {"case1": "case1_poisson2d", "case2": "case2_heat1d",
                "case3": "case3_semilinear1d", "case4": "case4_wave_spline",
                "case5": "case5_burgers_budget_gap",
                "case6": "case6_state_constraint"}


def pick_iterates(X, spec):
    """[(label, control)] for the initial, an intermediate and the final."""
    n = X.shape[0] - 1
    if spec:
        idx = sorted({min(max(int(i), 0), n) for i in spec})
    else:
        idx = sorted({0, n // 2, n})
    out = []
    for i in idx:
        if not np.all(np.isfinite(X[i])):
            continue
        tag = "initial" if i == 0 else ("final" if i == n else "intermediate")
        out.append((f"$c_{{{i}}}$ ({tag})", X[i]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--cases", nargs="*", default=CASE_KEYS)
    ap.add_argument("--outdir", default="field_figures")
    ap.add_argument("--grid", type=int, default=161,
                    help="points per dimension of the plotting grid")
    ap.add_argument("--iters", nargs="*", type=int, default=None,
                    help="centre indices to show (default: 0, n/2, n)")
    ap.add_argument("--sens_component", type=int, default=None,
                    help="which sensitivity to plot (default: the component "
                         "with the largest |c| at the final control)")
    ap.add_argument("--checkpoint", default="model_final.pt")
    ap.add_argument("--no_surrogate", action="store_true")
    ap.add_argument("--n_starts", type=int, default=1)
    ap.add_argument("--ref_maxiter", type=int, default=300)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--dpi", type=int, default=140)
    A = ap.parse_args(argv)

    out = A.outdir if os.path.isabs(A.outdir) else os.path.join(A.root, A.outdir)
    os.makedirs(os.path.join(out, "cache"), exist_ok=True)
    cpath = os.path.join(out, "cache", "reference_optima.json")
    cache = {} if A.refresh or not os.path.isfile(cpath) \
        else json.load(open(cpath))

    have_torch = not A.no_surrogate
    if have_torch:
        try:
            import torch                                        # noqa: F401
        except Exception as exc:                                # noqa: BLE001
            print(f"[note] PyTorch not importable ({exc}); drawing the "
                  f"reference side only.")
            have_torch = False

    print("=" * 78)
    print(f"field_tools  root={A.root}  out={out}")
    print("=" * 78)
    problems = []

    for run in A.runs:
        cases = load_run(A.root, run, set(A.cases))
        if not cases:
            continue
        rdir = os.path.join(out, run)
        os.makedirs(rdir, exist_ok=True)
        for ck, rec in sorted(cases.items()):
            print(f"[{run}/{ck}]")
            try:
                S = rec["summary"]
                args = _Args(S.get("args") or {})
                kw = solver_kwargs_from_args(ck, args)
                sig = kwargs_signature(ck, kw)
                p = int(S.get("p", 0)) or len(S.get("c_final") or [])
                sol = build_solver(ck, kw)
                grid = make_grid(ck, args, A.grid)

                ser = series_of(rec["rows"], S)
                C_log = controls_of(rec["rows"], p)
                c0, _ = guess_c0(ck, kw, rec["rows"], ser)
                if c0 is None:
                    c0 = np.full(p, np.nan)
                X = centre_sequence(C_log, c0)
                picks = pick_iterates(X, A.iters)
                if not picks:
                    problems.append(f"{run}/{ck}: no usable control")
                    continue

                if sig not in cache:
                    ns = A.n_starts
                    cache[sig] = reference_optimum(ck, kw, ns, A.ref_maxiter)
                    json.dump(cache, open(cpath, "w"), indent=1)
                c_ref = np.array(cache[sig]["c_ref"], float)
                if ck in PERMUTATION_CASES and len(c_ref) == p:
                    c_ref = align_actuators(picks[-1][1], c_ref,
                                            PERMUTATION_CASES[ck])

                surro = None
                if have_torch:
                    ckpt = os.path.join(rec["dir"], A.checkpoint)
                    try:
                        case, net, dev = load_surrogate(
                            ck, CASE_MODULES[ck], args, ckpt)
                        surro = dict(case=case, net=net, device=dev, p=p)
                    except Exception as exc:                    # noqa: BLE001
                        problems.append(f"{run}/{ck}: checkpoint not usable "
                                        f"({type(exc).__name__}: {exc})")

                c_fin = picks[-1][1]
                k = A.sens_component
                if k is None:
                    k = int(np.argmax(np.abs(c_fin))) if np.any(c_fin) else 0
                k = min(max(k, 0), p - 1)

                figure_field(ck, run, rec, sol, grid, picks, surro,
                             os.path.join(rdir, f"{ck}_field.png"), args,
                             c_ref=c_ref, dpi=A.dpi)
                figure_control(ck, run, rec, grid, picks, c_ref,
                               os.path.join(rdir, f"{ck}_control.png"), args,
                               surro=surro, sol=sol, dpi=A.dpi)
                figure_sensitivity(ck, run, rec, sol, grid, c_fin, k, surro,
                                   os.path.join(rdir, f"{ck}_sensitivity.png"),
                                   dpi=A.dpi)
                print(f"    wrote {ck}_field.png, {ck}_control.png, "
                      f"{ck}_sensitivity.png  (sensitivity component {k + 1})")
                errs = (surro or {}).get("errors") or []
                if errs:
                    problems.append(f"{run}/{ck}: the surrogate could not be "
                                    f"evaluated at {len(errs)} panel(s) -- "
                                    f"those panels are blank:\n      "
                                    + "\n      ".join(errs))
            except Exception:                                   # noqa: BLE001
                problems.append(f"{run}/{ck}: failed\n"
                                + traceback.format_exc(limit=4))

    with open(os.path.join(out, "README.md"), "w") as fh:
        fh.write(README)
    if problems:
        print("\nPROBLEMS (" + str(len(problems)) + ") -- a blank surrogate "
              "column means the panel FAILED, not that it was skipped:")
        for q in problems:
            print("  - " + q)
    print(f"\nwrote {out}")
    return 0


README = """# field_figures/

Produced by `analysis/field_tools.py`, the field companion to
`analysis/analyze_campaign.py`.

Per run and case:

* `<case>_field.png` -- the state at the initial, an intermediate and the
  final control, as surrogate | reference | absolute difference. Steady 1-D
  cases (C3, C5, C6) are line plots, with the reference state at the
  reference optimum overlaid; the 2-D case (C1) and the space-time cases
  (C2, C4) are heat maps. The bottom row is the tracking target where the
  case has one as a field (C4's target lives only at t = T).
* `<case>_control.png` -- the control FUNCTION that the coefficient vector
  parametrizes: z(x) for C2, C3, C5, C6; g(t) for C4; the 2-D source for
  C1. The dashed black curve is the control at the reference optimum.
* `<case>_sensitivity.png` -- ONE sensitivity du/dc_k at the final control,
  surrogate against reference. One component only: p of them would be
  unreadable and would say the same thing. The default component is the one
  with the largest |c_k| at the final control; override with
  `--sens_component`.

## The one caveat to read before using these figures

A run checkpoints the best and the final network, not one network per
iteration. The surrogate panels therefore show

    u_theta( . ; c_k )   evaluated with the TERMINAL weights,

that is, the terminal surrogate's control-to-state map at the trajectory's
controls -- not the network as it stood at iteration k. Every figure says
so in its caption. The reference panels carry no such caveat: they are
solved at c_k exactly, so the "reference" column and the difference column
are honest at every row, while the surrogate column answers the question
"what does the finished surrogate say about this control?" rather than
"what did the optimizer see at that moment?".

Use `--checkpoint model_best.pt` to look at the best-certified network
instead.

## Reference optima

Cached in `cache/reference_optima.json`, keyed by case and solver
constants, so re-plotting is instant.
"""


if __name__ == "__main__":
    raise SystemExit(main())
