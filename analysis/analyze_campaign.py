#!/usr/bin/env python3
"""Ground-truth analysis of the logged campaign runs (CPU only).

Reads the completed run directories (summary.json and log.csv per case) and
adds the ground truth that the run logs do not contain, computed with the
classical reference solvers of src/solvers/.  No torch, no GPU; nothing is
re-optimized with the surrogate.

What it adds to the logged quantities
-------------------------------------
1. the REFERENCE OPTIMUM c*_ref of each case, computed by classical
   PDE-constrained optimization with the reference solver (analytic where
   known), drawn over the control trajectory;
2. the GROUND-TRUTH objective J_ref(c_k) at every logged centre, evaluated
   with the reference solver, with accepted / rejected steps marked;
3. the GRADIENT GATE  max(kappa_g*min(chi,Delta), kappa_g*tol*S)  next to
   eta_g, so a gate stall is visible rather than inferred;
4. a CERTIFICATE-VALIDITY panel: |J_theta - J_ref| against eta_J -- the
   inequality the certificate claims, checked at every iterate, exactly and
   without any projection (plus the chi analogue as a diagnostic);
5. the certified iterate (best_iter / best_certified_bound) marked, with tol.

Log alignment.  The loop updates c_k and Delta and only then appends the log
row, so in every row the control and the radius are POST-iteration while
chi / eta_g / eta_J / J_th / rho are evaluated at the centre BEFORE the step.
Read naively, the control trajectory runs one iteration ahead of the
certificate curves and the gate is drawn with the wrong Delta; this script
realigns both (see controls_of() and series_of()).

Usage, from the root of the supplement.  Run directories are looked up as
<root>/<run>; --outdir is relative to --root unless it is absolute:

    python analysis/analyze_campaign.py --root data/campaign               # all runs, all cases
    python analysis/analyze_campaign.py --root data/campaign --cases case1 case2
    python analysis/analyze_campaign.py --root data/campaign --no_reference   # skip reference optima
    python analysis/analyze_campaign.py --root data/campaign --refresh        # ignore the caches
    python analysis/analyze_campaign.py --root data/campaign --outdir "$PWD/results/analysis"

The default runs are sa_cpitr (SA-CPITR, solve budget 5, iteration cap 10),
cpitr (solver-free CPITR, budget 0, cap 10) and cpitr_c4_cap20 (budget 0,
cap 20, run for C4).

Outputs (under <root>/<outdir>; default <root>/analysis):

    cache/reference_optima.json    reference optima, keyed by case+kwargs
    cache/trajectories.json        J_ref / chi_ref / grad norm per run+case
    figures/<run>/<case>.png       the 2x3 per-case figure
    figures/compare/<case>.png     a run against its paired counterpart
    figures/cross/*.png            cross-case summaries
    tables/master.csv              one row per (run, case)
    tables/<run>__<case>.csv       the merged per-iteration series
    ANALYSIS_DATA.json             everything the figures are drawn from
    README.md                      what each panel means

The caches make re-plotting instant: the expensive part (reference optima and
solver evaluations along the trajectories) is done once.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
# the method's code (solvers/, sa_cpitr/) lives in src/ next to analysis/
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scipy.optimize import minimize

# torch-free imports (solvers/ and the sa_cpitr modules loaded here are pure
# numpy/scipy)
from solvers.cases import ALL_CASES
from sa_cpitr.hybrid_cert import (RESOLUTION_LADDER, SOLVER_ARG_MAP,
                                  solver_kwargs_from_args)

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
# run directories under --root (budget = solve budget, cap = iteration cap):
#   sa_cpitr        SA-CPITR, budget 5, cap 10
#   cpitr           solver-free CPITR (budget 0), cap 10
#   cpitr_c4_cap20  solver-free CPITR (budget 0), cap 20
DEFAULT_RUNS = ["sa_cpitr", "cpitr", "cpitr_c4_cap20"]

# which run each run is compared against in figures/compare/
COUNTERPART = {
    "sa_cpitr":       "cpitr",
    "cpitr":          "sa_cpitr",
    "cpitr_c4_cap20": "sa_cpitr",
}

RUN_LABEL = {
    "sa_cpitr":       "SA (budget 5, cap 10)",
    "cpitr":          "baseline (budget 0, cap 10)",
    "cpitr_c4_cap20": "baseline (budget 0, cap 20)",
}

CASE_KEYS = ["case1", "case2", "case3", "case4", "case5", "case6"]

# analytic optima, where the case has one (used instead of a reference solve)
ANALYTIC_OPT = {
    "case1": dict(c_ref=[7.5], note="analytic: A* = 7.5"),
    "case2": dict(c_ref=[5.0, 2.0], note="analytic: c* = (5, 2)"),
}

# A permutation-symmetric case would need its components matched to c_ref by
# optimal assignment before a componentwise comparison (see align_actuators());
# maps case key -> block size.  None of C1-C6 is permutation-symmetric.
PERMUTATION_CASES = {}          # no permutation-symmetric case in C1-C6

# Cases whose FEASIBLE SET depends on the state.  For these the loop projects
# onto the set defined by the SURROGATE's state and this script projects onto
# the set defined by the SOLVER's state, so chi_theta and chi_ref are
# projections onto two slightly different sets: their difference is NOT bounded
# by eta_g and a gap there is not a certificate violation.  C6's pointwise
# state constraint is active at the solution, which is exactly where two
# nearby sets give visibly different projections.
STATE_DEPENDENT_FEASIBLE = {"case6"}

MAX_CONTROL_CURVES = 8          # how many control components to draw

C_OK, C_BAD, C_NONE = "#2e7d32", "#c62828", "#9e9e9e"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _f(x, default=float("nan")):
    """float() that maps '', 'nan', None and garbage to a default."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v


def _i(x, default=0):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


def case_key_of_name(name: str) -> str:
    for k in CASE_KEYS:
        if str(name).startswith(k):
            return k
    raise KeyError(f"no reference solver registered for '{name}'")


class _Args:
    """Duck-typed args object built from summary.json['args'].

    solver_kwargs_from_args() reads attributes off the run's argparse
    Namespace; the summary stores that namespace as a dict, so it is handed
    back in attribute form.  This guarantees the reference solver is built
    with EXACTLY the constants the run used (--alpha, --nu, --sigma, ...);
    a solver built with other constants would pose a different problem.
    """

    def __init__(self, d):
        for k, v in (d or {}).items():
            setattr(self, k, v)


def kwargs_signature(case_key: str, kw: dict) -> str:
    return case_key + "|" + json.dumps(dict(sorted(kw.items())), sort_keys=True)


def build_solver(case_key: str, kw: dict, level: int = 0):
    """The reference solver at the same mesh level the run's anchors used."""
    ladder = RESOLUTION_LADDER[case_key][level]
    return ALL_CASES[case_key](**ladder, **kw)


# --------------------------------------------------------------------------
# stage 0 -- read the runs
# --------------------------------------------------------------------------
def read_log(path: str):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_run(root: str, run: str, cases):
    """-> {case_key: dict(dir, name, summary, rows)}"""
    out = {}
    rdir = os.path.join(root, run)
    if not os.path.isdir(rdir):
        print(f"  [skip] {run}: directory not found")
        return out
    for entry in sorted(os.listdir(rdir)):
        cdir = os.path.join(rdir, entry)
        sj, lg = os.path.join(cdir, "summary.json"), os.path.join(cdir, "log.csv")
        if not (os.path.isdir(cdir) and os.path.isfile(sj) and os.path.isfile(lg)):
            continue
        with open(sj) as fh:
            summary = json.load(fh)
        try:
            key = case_key_of_name(summary.get("case", entry))
        except KeyError:
            print(f"  [skip] {run}/{entry}: unrecognized case name")
            continue
        if cases and key not in cases:
            continue
        out[key] = dict(dir=cdir, name=summary.get("case", entry),
                        summary=summary, rows=read_log(lg))
    return out


def controls_of(rows, p: int) -> np.ndarray:
    """The (n_iters, p) array of controls as LOGGED.

    CAREFUL -- these are POST-iteration values.  In the loop,

        if acc:  c_k, net = c_cand, net_cand      # centre updated
        ...
        rows.append(_row_sa(k, c_k, Delta, c, chi, rho, ...))

    the row is appended AFTER the centre and the radius have been updated,
    while `chi`, `eta_g`, `eta_J`, `J_th`, `rho`, `pred` and `S` in the same
    row were all evaluated at the centre BEFORE the step.  So

        control in row k  =  centre  c_{k+1}
        Delta   in row k  =  radius  Delta_{k+1}
        chi, eta_*, J_th in row k  =  quantities at  c_k, Delta_k

    Reading the log naively puts the control trajectory one iteration ahead of
    the certificate curves.  centre_sequence() and series_of() undo this.
    """
    cols = [f"c{j + 1}" for j in range(p)]
    if rows and not all(c in rows[0] for c in cols):
        raise KeyError("log.csv does not carry the full control vector")
    return np.array([[_f(r[c]) for c in cols] for r in rows], float)


def centre_sequence(C_log: np.ndarray, c0: np.ndarray) -> np.ndarray:
    """The true centre sequence  c_0, c_1, ..., c_n  (length n+1).

    c_0 is not logged (the loop's first row already carries c_1), so it is
    supplied separately and validated by the caller.
    """
    c0 = np.asarray(c0, float).reshape(1, -1)
    return np.vstack([c0, np.asarray(C_log, float)])


# --------------------------------------------------------------------------
# stage 1 -- reference optima
# --------------------------------------------------------------------------
def align_actuators(c: np.ndarray, c_ref: np.ndarray, stride: int) -> np.ndarray:
    """Reorder c_ref's exchangeable blocks of size `stride` to match c.

    Generic helper for permutation-symmetric controls (unused for C1-C6,
    where PERMUTATION_CASES is empty); matching is on the first two entries
    of each block, by optimal assignment.
    """
    from scipy.optimize import linear_sum_assignment
    n = len(c) // stride
    A = np.asarray(c, float).reshape(n, stride)
    B = np.asarray(c_ref, float).reshape(n, stride)
    cost = np.linalg.norm(A[:, None, :2] - B[None, :, :2], axis=-1)
    _, col = linear_sum_assignment(cost)
    return B[col].reshape(-1)


def reference_optimum(case_key: str, kw: dict, n_starts: int, maxiter: int,
                      seed: int = 0, verbose: bool = True) -> dict:
    """c*_ref by classical optimization with the reference solver.

    Every objective/gradient evaluation costs a state solve plus p tangent
    solves; the count is reported as the cost of a purely solve-based
    optimization, the yardstick the solve counts of the runs compare with.
    """
    if case_key in ANALYTIC_OPT:
        sol = build_solver(case_key, kw)
        c_ref = np.array(ANALYTIC_OPT[case_key]["c_ref"], float)
        J, g = sol.reduced(c_ref)
        return dict(case=case_key, source="analytic",
                    note=ANALYTIC_OPT[case_key]["note"],
                    c_ref=[float(v) for v in c_ref], J_ref=float(J),
                    grad_norm=float(np.linalg.norm(g)),
                    n_state_solves=1, n_tangent_solves=int(sol.p),
                    success=True, kwargs=kw)

    sol = build_solver(case_key, kw)
    n_state = n_tan = 0

    def fg(c):
        nonlocal n_state, n_tan
        J, g = sol.reduced(np.asarray(c, float))
        n_state += 1
        n_tan += sol.p
        return float(J), np.asarray(g, float)

    bounds, cons = sol.bounds, sol.constraints()
    rng = np.random.default_rng(seed)
    starts = [np.asarray(sol.c0, float)]
    for _ in range(max(0, n_starts - 1)):
        if bounds is None:
            starts.append(rng.normal(scale=1.0, size=sol.p))
        else:
            lo = np.array([b[0] for b in bounds])
            hi = np.array([b[1] for b in bounds])
            starts.append(lo + (hi - lo) * rng.random(sol.p))

    best, t0 = None, time.time()
    for s in starts:
        try:
            res = minimize(fg, s, jac=True, method="SLSQP", bounds=bounds,
                           constraints=cons,
                           options={"maxiter": maxiter, "ftol": 1e-14})
        except Exception as exc:                                  # noqa: BLE001
            print(f"    [{case_key}] a start failed: {exc}")
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        raise RuntimeError(f"{case_key}: every reference start failed")

    J, g = fg(best.x)
    dt = time.time() - t0
    if verbose:
        print(f"    [{case_key}] J*={J:.6e}  |g|={np.linalg.norm(g):.2e}  "
              f"{n_state} state / {n_tan} tangent solves  ({dt:.1f}s)"
              f"{'' if best.success else '  [SLSQP: ' + str(best.message) + ']'}")
    return dict(case=case_key, source=f"SLSQP x{n_starts}",
                note=("reference optimum of the DISCRETE problem the solver "
                      "poses; it carries the solver's own discretization "
                      "error, which the majorants bound"),
                c_ref=[float(v) for v in best.x], J_ref=float(J),
                grad_norm=float(np.linalg.norm(g)),
                n_state_solves=n_state, n_tangent_solves=n_tan,
                n_starts=int(n_starts), success=bool(best.success),
                message=str(best.message), wall_seconds=round(dt, 2),
                kwargs=kw)


# --------------------------------------------------------------------------
# stage 2 -- ground truth along the logged trajectory
# --------------------------------------------------------------------------
def project_feasible_np(sol, z):
    """P_feas(z) for the reference solver's feasible set.

    Used only for the diagnostic chi_ref.  Unconstrained -> identity.
    """
    if sol.bounds is None and not sol.constraints():
        return np.asarray(z, float)
    z = np.asarray(z, float)
    res = minimize(lambda x: float((x - z) @ (x - z)), z, jac=lambda x: 2 * (x - z),
                   method="SLSQP", bounds=sol.bounds, constraints=sol.constraints(),
                   options={"maxiter": 200, "ftol": 1e-16})
    return np.asarray(res.x, float)


def trajectory_ground_truth(case_key: str, kw: dict, C: np.ndarray,
                            want_chi: bool = True, verbose: bool = True) -> dict:
    """J_ref, |g_ref| and chi_ref at every CENTRE c_0 ... c_n."""
    sol = build_solver(case_key, kw)
    J, gn, chi = [], [], []
    t0 = time.time()
    for c in C:
        if not np.all(np.isfinite(c)):
            J.append(float("nan")); gn.append(float("nan")); chi.append(float("nan"))
            continue
        try:
            j, g = sol.reduced(np.asarray(c, float))
            J.append(float(j))
            gn.append(float(np.linalg.norm(g)))
            if want_chi:
                x = project_feasible_np(sol, np.asarray(c, float) - np.asarray(g, float))
                chi.append(float(np.linalg.norm(x - np.asarray(c, float))))
            else:
                chi.append(float("nan"))
        except Exception as exc:                                  # noqa: BLE001
            print(f"    [{case_key}] reduced() failed at one iterate: {exc}")
            J.append(float("nan")); gn.append(float("nan")); chi.append(float("nan"))
    if verbose:
        print(f"    [{case_key}] {len(C)} centres evaluated "
              f"({time.time() - t0:.1f}s)")
    return dict(J_ref=J, grad_norm_ref=gn, chi_ref=chi)


def guess_c0(case_key: str, kw: dict, rows, series, gt_probe=None):
    """c_0 is not logged. Recover it, and VALIDATE the recovery.

    The cases C1-C6 start from the case's own `c0`, which the reference
    solver mirrors. A case that picks its start with a `select_start` hook
    (a multi-start selection made with the trained surrogate) is not
    recoverable from the run artefacts; the validation below then rejects the
    guess and iteration 0's ground truth is left undefined.

    The recovery is accepted only if the reference objective at the guess
    matches the surrogate's logged J_theta(c_0) to within the certificate
    eta_J(c_0) plus a slack -- i.e. only if the certificate itself vouches
    for it. Otherwise NaN, and iteration 0 simply carries no ground truth.
    """
    sol = build_solver(case_key, kw)
    c0 = np.asarray(sol.c0, float)
    try:
        J0, _ = sol.reduced(c0)
    except Exception as exc:                                      # noqa: BLE001
        return None, f"reduced() failed at the case c0 ({exc})"
    Jt0 = series["J_theta"][0] if series["J_theta"] else float("nan")
    eJ0 = series["eta_J"][0] if series["eta_J"] else float("nan")
    tolerance = max(3.0 * eJ0, 1e-9 * max(abs(Jt0), 1.0))
    if np.isfinite(Jt0) and abs(float(J0) - Jt0) <= tolerance:
        return c0, "case c0, validated against J_theta(c_0) within 3*eta_J"
    return None, (f"case c0 rejected: |J_ref-J_theta| = "
                  f"{abs(float(J0) - Jt0):.3e} > {tolerance:.3e}")


# --------------------------------------------------------------------------
# stage 3 -- derived per-iteration series
# --------------------------------------------------------------------------
def series_of(rows, summary):
    """Everything the figures need, as plain lists.

    All quantities are indexed by ITERATION k and refer to the centre c_k, so
    the logged Delta (a post-update value) is shifted back by one and row 0's
    radius is taken from --delta0.  See controls_of() for the off-by-one.
    """
    cst = summary.get("constants", {}) or {}
    kg = float(cst.get("kappa_g", float("nan")))
    kJ = float(cst.get("kappa_J", float("nan")))
    tol = float(cst.get("tol", float("nan")))

    k = [_i(r["k"]) for r in rows]
    D_log = [_f(r.get("Delta")) for r in rows]
    # radius AT the centre of iteration k (the logged one is post-update)
    delta0 = _f((summary.get("args") or {}).get("delta0"), float("nan"))
    D = [delta0] + D_log[:-1] if D_log else []
    chi = [_f(r.get("chi")) for r in rows]
    eg = [_f(r.get("eta_g")) for r in rows]
    eJ = [_f(r.get("eta_J")) for r in rows]
    Jt = [_f(r.get("J_th")) for r in rows]
    S = [_f(r.get("S"), 1.0) for r in rows]
    pred = [_f(r.get("pred")) for r in rows]
    rho = [_f(r.get("rho")) for r in rows]
    rho_raw = [_f(r.get("rho_raw")) for r in rows]
    acc = [_i(r.get("accepted")) for r in rows]
    stall = [_i(r.get("stall")) for r in rows]
    noise = [_i(r.get("noise_reject")) for r in rows]
    anchored = [_i(r.get("sa_anchored")) for r in rows]
    event = [str(r.get("sa_event") or "") for r in rows]

    # the two gates, exactly as the loop computes them
    #   gradient : eta_g <= max( kappa_g*min(chi,Delta), kappa_g*tol*S )
    #   objective: max(eta_J(c_k), eta_J(c_k+s_k)) <= kappa_J*pred
    # NOTE the objective gate is tested at BOTH points; log.csv carries only
    # eta_J(c_k), so the plotted comparison is a lower bound on the demand.
    gate_g = [max(kg * min(max(c_, 1e-16), d_), kg * tol * s_)
              for c_, d_, s_ in zip(chi, D, S)]
    gate_J = [kJ * p_ if np.isfinite(p_) and p_ > 0 else float("nan")
              for p_ in pred]
    bound = [c_ + e_ for c_, e_ in zip(chi, eg)]

    # a step was TAKEN only where rho is finite; NaN means the loop did not
    # step (pred = 0, terminal-refine iteration, or the certified-stop row)
    stepped = [bool(np.isfinite(r_)) for r_ in rho]

    return dict(k=k, Delta=D, Delta_logged=D_log, chi=chi, eta_g=eg,
                eta_J=eJ, J_theta=Jt, S=S,
                pred=pred, rho=rho, rho_raw=rho_raw, accepted=acc, stall=stall,
                noise_reject=noise, sa_anchored=anchored, sa_event=event,
                gate_g=gate_g, gate_J=gate_J, bound=bound, stepped=stepped,
                kappa_g=kg, kappa_J=kJ, tol=tol,
                eta1=float(cst.get("eta1", 0.1)),
                eta2=float(cst.get("eta2", 0.75)))


# --------------------------------------------------------------------------
# stage 4 -- the per-case figure
# --------------------------------------------------------------------------
def mark_solve_events(ax, summary):
    """Vertical lines where a solve was committed, labelled by role."""
    for ev in ((summary.get("sa") or {}).get("solve_events") or []):
        ax.axvline(float(ev.get("k", 0)), color="0.35", ls=":", lw=1.2, zorder=0)
        ax.annotate(str(ev.get("role", "")), (float(ev.get("k", 0)), 1.0),
                    xycoords=("data", "axes fraction"),
                    xytext=(2, -10), textcoords="offset points",
                    fontsize=7, color="0.25")


def figure_case(run, case_key, rec, ser, gt, ref, outpath, dpi=140):
    S = rec["summary"]
    p = int(S.get("p", len(ref["c_ref"])))
    k = ser["k"]
    tol = ser["tol"]
    X = rec["_centres"]                 # c_0 ... c_n   (length len(k)+1)
    kx = list(range(X.shape[0]))
    c_ref = np.array(rec.get("_c_ref_aligned", ref["c_ref"]), float)

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0))
    ax = axes.ravel()

    # ---------------- 1: control trajectory + reference optimum ------------
    n_show = min(p, MAX_CONTROL_CURVES)
    cmap = plt.get_cmap("tab10")
    for j in range(n_show):
        col = cmap(j % 10)
        ax[0].plot(kx, X[:, j], "-o", ms=3.5, lw=1.4, color=col, label=f"c{j+1}")
        if j < len(c_ref):
            ax[0].axhline(c_ref[j], color=col, ls="--", lw=1.1, alpha=0.45)
    ax[0].set_title(f"control trajectory $c_0\\ldots c_n$ "
                    f"(first {n_show} of {p})"
                    f"\ndashed = reference optimum $c^*$  [{ref['source']}]",
                    fontsize=10)
    ax[0].set_xlabel("centre index k")
    ax[0].legend(ncol=2, fontsize=7, loc="best")
    ax[0].grid(alpha=0.3)
    if not np.all(np.isfinite(X[0])):
        ax[0].annotate("$c_0$ not logged", (0, ax[0].get_ylim()[0]),
                       fontsize=7, color=C_BAD, xytext=(2, 4),
                       textcoords="offset points")

    # ---------------- 2: certified quantities + the gate -------------------
    ax[1].semilogy(k, ser["chi"], "-o", ms=4, label=r"$\chi$")
    ax[1].semilogy(k, ser["eta_g"], "-s", ms=4, color="tab:orange",
                   label=r"$\eta_g$")
    ax[1].semilogy(k, ser["Delta"], "-^", ms=4, color="tab:green",
                   label=r"$\Delta_k$")
    ax[1].semilogy(k, ser["gate_g"], "-", lw=1.8, color="tab:red",
                   label=r"gate $\max(\kappa_g\min(\chi,\Delta),\kappa_g\,tol\,S)$")
    ax[1].semilogy(k, ser["bound"], "-", lw=1.2, color="k", alpha=0.7,
                   label=r"bound $\chi+\eta_g$")
    ax[1].axhline(tol, color="k", ls=":", lw=1.2)
    ax[1].annotate(f"tol = {tol:.0e}", (k[0], tol), fontsize=8,
                   xytext=(2, 3), textcoords="offset points")
    # shade the iterations where the gradient gate was violated
    for kk, st in zip(k, ser["stall"]):
        if st:
            ax[1].axvspan(kk - 0.5, kk + 0.5, color="tab:red", alpha=0.06, zorder=0)
    bi = S.get("best_iter")
    if bi is not None and 0 <= _i(bi) < len(k):
        ax[1].plot([k[_i(bi)]], [S.get("best_certified_bound", float("nan"))],
                   "*", ms=16, color="gold", mec="k", mew=0.7, zorder=5,
                   label="best certified bound")
    mark_solve_events(ax[1], S)
    ax[1].set_title("certified quantities, gate and certificate\n"
                    "(red shading = gradient gate violated)", fontsize=10)
    ax[1].set_xlabel("iteration k")
    ax[1].legend(fontsize=7, loc="best")
    ax[1].grid(alpha=0.3, which="both")

    # ---------------- 3: rho ----------------------------------------------
    lo = -1.0
    for kk, r_, rr, a_, st in zip(k, ser["rho"], ser["rho_raw"],
                                  ser["accepted"], ser["stepped"]):
        if not st:                        # no step: pred = 0 / refine / stop
            ax[2].bar(kk, 1.0, width=0.8, bottom=lo, color=C_NONE, alpha=0.28,
                      hatch="//", edgecolor="0.5", zorder=1)
            continue
        val = max(r_, lo)
        ax[2].bar(kk, val - lo, width=0.8, bottom=lo,
                  color=C_OK if a_ else C_BAD, zorder=2)
        if r_ < lo:
            ax[2].annotate(f"{r_:.1f}", (kk, lo), fontsize=7, ha="center",
                           va="bottom", color="w")
        if np.isfinite(rr):
            ax[2].plot([kk], [min(max(rr, lo), 1.4)], "o", ms=5, mfc="none",
                       mec="k", mew=1.0, zorder=3)
    ax[2].axhline(ser["eta1"], color="k", ls="--", lw=1.2)
    ax[2].axhline(ser["eta2"], color="k", ls=":", lw=1.2)
    ax[2].set_ylim(lo, 1.45)
    ax[2].set_xlabel("iteration k")
    ax[2].set_title(r"step ratio $\rho_k$ (clipped at $-1$)"
                    "\nopen circles = $\\rho^{raw}$ (surrogate's own decrease)",
                    fontsize=10)
    ax[2].legend(handles=[Patch(color=C_OK, label="accepted"),
                          Patch(color=C_BAD, label="rejected"),
                          Patch(facecolor=C_NONE, alpha=0.28, hatch="//",
                                edgecolor="0.5",
                                label=r"no step ($\rho$ = NaN: pred$\,$=$\,$0,"
                                      " refine-only, or certified stop)"),
                          Line2D([], [], color="k", ls="--",
                                 label=r"$\eta_1$ (accept)"),
                          Line2D([], [], color="k", ls=":",
                                 label=r"$\eta_2$ (expand)")],
                 fontsize=6.5, loc="upper center",
                 bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    ax[2].grid(alpha=0.3, axis="y")

    # ---------------- 4: objective view, with ground truth -----------------
    # gt is indexed by CENTRE (c_0 ... c_n); iteration k evaluates at c_k, so
    # gt[:len(k)] aligns with the surrogate columns of row k.
    Jr_all = np.array(gt["J_ref"], float)
    Jr = Jr_all[:len(k)]
    ax[3].plot(k, ser["J_theta"], "-o", ms=4, color="tab:blue",
               label=r"$J_\theta(c_k)$ (surrogate)")
    ax[3].plot(kx, Jr_all, "-", lw=1.8, color="k",
               label=r"$J_{ref}(c_k)$ (ground truth)")
    for kk, j_, a_, st in zip(k, Jr, ser["accepted"], ser["stepped"]):
        if not np.isfinite(j_):
            continue
        ax[3].plot([kk], [j_], "o", ms=7,
                   color=(C_OK if a_ else C_BAD) if st else C_NONE,
                   mec="k", mew=0.6, zorder=4)
    if np.isfinite(ref.get("J_ref", float("nan"))):
        ax[3].axhline(ref["J_ref"], color="0.4", ls="--", lw=1.2)
        ax[3].annotate(r"$J_{ref}(c^*)$", (k[0], ref["J_ref"]), fontsize=8,
                       xytext=(2, 3), textcoords="offset points", color="0.3")
    ax[3].set_yscale("log")
    mark_solve_events(ax[3], S)
    ax[3].set_title("objective: surrogate vs ground truth\n"
                    "markers: green accepted / red rejected / grey no step",
                    fontsize=10)
    ax[3].set_xlabel("centre index k")
    ax[3].legend(fontsize=8, loc="best")
    ax[3].grid(alpha=0.3, which="both")

    # ---------------- 5: certificate validity ------------------------------
    # PRIMARY test (exact, no projection): |J_theta - J_ref| <= eta_J.
    # SECONDARY (diagnostic): |chi_theta - chi_ref| <= eta_g -- only a
    # certificate test where the feasible set does not depend on the state.
    n = len(k)
    dJ = np.abs(np.array(ser["J_theta"], float) - Jr)
    dchi = np.abs(np.array(ser["chi"], float)
                  - np.array(gt["chi_ref"], float)[:n])
    ax[4].semilogy(k, ser["eta_J"], "-s", ms=4, color="tab:purple",
                   label=r"$\eta_J$ (claimed)")
    ax[4].semilogy(k, np.maximum(dJ, 1e-300), "-o", ms=4, color="k",
                   label=r"$|J_\theta-J_{ref}|$ (actual)")
    ax[4].semilogy(k, ser["eta_g"], "--s", ms=3, color="tab:orange",
                   label=r"$\eta_g$ (claimed)")
    ax[4].semilogy(k, np.maximum(dchi, 1e-300), "--o", ms=3, color="0.45",
                   label=r"$|\chi_\theta-\chi_{ref}|$ (diagnostic)")
    ax[4].semilogy(k, ser["gate_J"], ":", lw=1.6, color="tab:red",
                   label=r"objective gate $\kappa_J\,$pred")
    okJ = np.isfinite(dJ)
    vJ = int(np.sum(dJ[okJ] > np.array(ser["eta_J"], float)[okJ] * (1 + 1e-9)))
    okc = np.isfinite(dchi)
    vc = int(np.sum(dchi[okc] > np.array(ser["eta_g"], float)[okc] * (1 + 1e-9)))
    sub = (f"$|J_\\theta-J_{{ref}}|\\leq\\eta_J$: {vJ} violation(s) of "
           f"{int(okJ.sum())}")
    if case_key in STATE_DEPENDENT_FEASIBLE:
        sub += ("\n$\\chi$ comparison is NOT a certificate test here: the "
                "feasible set depends on the state")
    else:
        sub += f"   |   $\\chi$ diagnostic: {vc} of {int(okc.sum())}"
    ax[4].set_title("certificate validity (primary: objective)\n" + sub,
                    fontsize=9)
    ax[4].set_xlabel("iteration k")
    ax[4].legend(fontsize=7, loc="best")
    ax[4].grid(alpha=0.3, which="both")

    # ---------------- 6: distance to the reference optimum -----------------
    dist = np.array(rec["_dist"], float)
    ax[5].semilogy(kx, np.maximum(dist, 1e-300), "-o", ms=4, color="tab:blue",
                   label=r"$\|c_k-c^*_{ref}\|$ (ground truth)")
    og = S.get("optimality_gap") or {}
    if og.get("gap_certified") and np.isfinite(_f(og.get("dist_to_optimizer"))):
        ax[5].axhline(_f(og["dist_to_optimizer"]), color="tab:red", ls="--",
                      lw=1.4, label=r"certified $\|c_T-c^*\|$ bound")
    ax[5].set_xlabel("centre index k")
    note = ""
    if case_key in PERMUTATION_CASES:
        note = "\ncomponents matched to $c^*$ by optimal assignment"
    ax[5].set_title("distance to the reference optimum" + note, fontsize=10)
    ax[5].legend(fontsize=8, loc="best")
    ax[5].grid(alpha=0.3, which="both")

    # ---------------- title -----------------------------------------------
    sa = S.get("sa") or {}
    cert = "CERTIFIED" if S.get("terminal_certificate") else "not certified"
    if S.get("terminal_certificate_anchored"):
        cert += " (anchored)"
    fig.suptitle(
        f"{rec['name']}   |   {RUN_LABEL.get(run, run)}   |   {cert}: "
        f"status={S.get('status')},  best bound={_f(S.get('best_certified_bound')):.3e} "
        f"at k={S.get('best_iter')},  tol={tol:.0e}   |   "
        f"solves={sa.get('solves_spent', 0)} "
        f"(R1/R2/R3 = {(sa.get('solves_by_role') or {}).get('R1', 0)}/"
        f"{(sa.get('solves_by_role') or {}).get('R2', 0)}/"
        f"{(sa.get('solves_by_role') or {}).get('R3', 0)})",
        fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.955))
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)


# --------------------------------------------------------------------------
# stage 5 -- comparison and cross-case figures
# --------------------------------------------------------------------------
def figure_compare(case_key, a, b, outpath, dpi=140):
    """One case, two runs: what the solves changed."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for rec, ser, gt, style, alpha in (
            (a[0], a[1], a[2], "-o", 1.0), (b[0], b[1], b[2], "--s", 0.55)):
        lab = RUN_LABEL.get(rec["_run"], rec["_run"])
        axes[0].semilogy(ser["k"], ser["bound"], style, ms=4, alpha=alpha,
                         label=f"{lab}")
        axes[1].semilogy(ser["k"], ser["eta_g"], style, ms=4, alpha=alpha,
                         label=lab)
        axes[2].plot(range(len(gt["J_ref"])), gt["J_ref"], style, ms=4,
                     alpha=alpha, label=lab)
    tol = a[1]["tol"]
    axes[0].axhline(tol, color="k", ls=":", lw=1.2)
    axes[0].set_title(r"certified bound $\chi+\eta_g$ vs tol")
    axes[1].set_title(r"$\eta_g$ -- what the solve replaces")
    axes[2].set_title(r"$J_{ref}$ (ground truth)")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("iteration k")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle(f"{case_key}: solver-assisted vs its paired counterpart",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)


def figures_cross(data, outdir, dpi=140):
    """Campaign-level summaries."""
    runs = [r for r in DEFAULT_RUNS if r in data]
    cases = [c for c in CASE_KEYS if any(c in data[r] for r in runs)]

    # A -- certified bound per case, run by run
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w, n = 0.8 / max(1, len(runs)), len(runs)
    for i, run in enumerate(runs):
        xs, ys, cols = [], [], []
        for j, ck in enumerate(cases):
            d = data[run].get(ck)
            if not d:
                continue
            xs.append(j + (i - (n - 1) / 2) * w)
            ys.append(_f(d["summary"].get("best_certified_bound")))
            cols.append(C_OK if d["summary"].get("terminal_certificate") else C_BAD)
        ax.bar(xs, ys, width=w * 0.92, color=cols, alpha=0.55 + 0.45 * (i == 0),
               edgecolor="k", lw=0.4, label=RUN_LABEL.get(run, run))
    tol = next((data[r][c]["_series"]["tol"] for r in runs for c in cases
                if c in data[r]), 1e-4)
    ax.axhline(tol, color="k", ls=":", lw=1.5)
    ax.annotate(f"tol = {tol:.0e}", (len(cases) - 0.5, tol), fontsize=9,
                ha="right", va="bottom")
    ax.set_yscale("log"); ax.set_xticks(range(len(cases))); ax.set_xticklabels(cases)
    ax.set_ylabel("best certified bound")
    ax.set_title("certified bound per case (green = certified, red = not)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y", which="both")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "cross_bounds.png"), dpi=dpi)
    plt.close(fig)

    # B -- eta_g decay on the budget-0 runs (how slowly refinement alone
    # shrinks eta_g); the solver-assisted runs are the ones named sa_*
    fig, ax = plt.subplots(figsize=(9, 5.0))
    for run in runs:
        if "sa_" in run:
            continue
        for ck in cases:
            d = data[run].get(ck)
            if not d:
                continue
            s = d["_series"]
            ax.semilogy(s["k"], s["eta_g"], "-o", ms=3.5,
                        label=f"{ck} [{run.replace('cpitr_', '')}]")
    ax.axhline(tol, color="k", ls=":", lw=1.2)
    ax.set_xlabel("iteration k"); ax.set_ylabel(r"$\eta_g$")
    ax.set_title(r"$\eta_g$ under refinement alone (budget-0 runs):"
                 "\nthe decay the solve replaces")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, ncol=2)
    else:
        ax.annotate("no budget-0 run in this selection", (0.5, 0.5),
                    xycoords="axes fraction", ha="center", color="0.5")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "cross_eta_g_decay.png"),
                                    dpi=dpi)
    plt.close(fig)

    # C -- solves and wall clock
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for i, run in enumerate(runs):
        xs = [j + (i - (n - 1) / 2) * w for j, ck in enumerate(cases)
              if ck in data[run]]
        sv = [int(((data[run][ck]["summary"].get("sa") or {})
                   .get("solves_spent", 0)) or 0)
              for ck in cases if ck in data[run]]
        wl = [_f(data[run][ck]["summary"].get("wall_seconds"), 0.0) / 60.0
              for ck in cases if ck in data[run]]
        axes[0].bar(xs, sv, width=w * 0.92, label=RUN_LABEL.get(run, run),
                    edgecolor="k", lw=0.4)
        axes[1].bar(xs, wl, width=w * 0.92, label=RUN_LABEL.get(run, run),
                    edgecolor="k", lw=0.4)
    for a_, t_, yl in ((axes[0], "solve events spent", "solves"),
                       (axes[1], "wall clock", "minutes")):
        a_.set_xticks(range(len(cases))); a_.set_xticklabels(cases)
        a_.set_title(t_); a_.set_ylabel(yl); a_.grid(alpha=0.3, axis="y")
        a_.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "cross_cost.png"), dpi=dpi)
    plt.close(fig)

    # D -- ground truth: final distance and effectivity
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for i, run in enumerate(runs):
        xs, ds, ef = [], [], []
        for j, ck in enumerate(cases):
            d = data[run].get(ck)
            if not d:
                continue
            xs.append(j + (i - (n - 1) / 2) * w)
            ds.append(_f(d.get("_dist_final")))
            ef.append(_f((d["summary"].get("validation") or {}).get("effectivity")))
        axes[0].bar(xs, ds, width=w * 0.92, edgecolor="k", lw=0.4,
                    label=RUN_LABEL.get(run, run))
        axes[1].bar(xs, ef, width=w * 0.92, edgecolor="k", lw=0.4,
                    label=RUN_LABEL.get(run, run))
    axes[0].set_yscale("log")
    axes[0].set_title(r"$\|c_T-c^*_{ref}\|$ at termination")
    axes[1].set_title("certificate effectivity (certified / true state error)")
    for a_ in axes:
        a_.set_xticks(range(len(cases))); a_.set_xticklabels(cases)
        a_.grid(alpha=0.3, axis="y"); a_.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "cross_ground_truth.png"),
                                    dpi=dpi)
    plt.close(fig)


# --------------------------------------------------------------------------
# stage 6 -- tables
# --------------------------------------------------------------------------
MASTER_COLS = ["run", "case", "case_name", "status", "certified", "anchored",
               "best_certified_bound", "best_iter", "returned_bound",
               "chi_final", "eta_g_final", "eta_J_final", "tol", "iters",
               "accepts", "solves", "R1", "R2", "R3", "anchored_rows",
               "wall_seconds", "gates_held_all", "n_gate_stall",
               "J_ref_final", "J_ref_opt", "dist_final", "effectivity",
               "slack_J", "slack_chi", "chi_is_certificate_test",
               "c0_recovery"]


def write_tables(data, outdir):
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for run, cases in data.items():
        for ck, d in cases.items():
            S, s, gt = d["summary"], d["_series"], d["_gt"]
            sa = S.get("sa") or {}
            by = sa.get("solves_by_role") or {}
            n = len(s["k"])
            dJ = np.abs(np.array(s["J_theta"], float)
                        - np.array(gt["J_ref"], float)[:n])
            dchi = np.abs(np.array(s["chi"], float)
                          - np.array(gt["chi_ref"], float)[:n])
            with np.errstate(invalid="ignore"):
                slack_J = float(np.nanmax(dJ - np.array(s["eta_J"], float))) \
                    if n and np.any(np.isfinite(dJ)) else float("nan")
                slack = float(np.nanmax(dchi - np.array(s["eta_g"], float))) \
                    if n and np.any(np.isfinite(dchi)) else float("nan")
            rows.append({
                "run": run, "case": ck, "case_name": d["name"],
                "status": S.get("status"),
                "certified": int(bool(S.get("terminal_certificate"))),
                "anchored": int(bool(S.get("terminal_certificate_anchored"))),
                "best_certified_bound": S.get("best_certified_bound"),
                "best_iter": S.get("best_iter"),
                "returned_bound": S.get("returned_bound"),
                "chi_final": S.get("chi_final"), "eta_g_final": S.get("eta_g_final"),
                "eta_J_final": S.get("eta_J_final"), "tol": s["tol"],
                "iters": S.get("iters"), "accepts": S.get("accepts"),
                "solves": sa.get("solves_spent", 0),
                "R1": by.get("R1", 0), "R2": by.get("R2", 0), "R3": by.get("R3", 0),
                "anchored_rows": sa.get("anchored_rows", 0),
                "wall_seconds": S.get("wall_seconds"),
                "gates_held_all": int(bool(S.get("gates_held_all_iters"))),
                "n_gate_stall": len(S.get("gate_stall_iters") or []),
                "J_ref_final": gt["J_ref"][-1] if gt["J_ref"] else None,
                "J_ref_opt": d["_ref"]["J_ref"],
                "dist_final": d.get("_dist_final"),
                "effectivity": (S.get("validation") or {}).get("effectivity"),
                "slack_J": slack_J, "slack_chi": slack,
                "chi_is_certificate_test":
                    int(ck not in STATE_DEPENDENT_FEASIBLE),
                "c0_recovery": d.get("_c0_note"),
            })
            # per-run per-case merged series, all indexed by CENTRE k
            per = os.path.join(outdir, f"{run}__{ck}.csv")
            keys = ["k", "Delta", "Delta_logged", "chi", "eta_g", "eta_J",
                    "gate_g", "gate_J", "bound", "J_theta", "pred", "rho",
                    "rho_raw", "accepted", "stall", "noise_reject",
                    "sa_anchored", "sa_event"]
            with open(per, "w", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(keys + ["J_ref", "chi_ref", "grad_norm_ref",
                                    "dist_ref"])
                for i in range(len(gt["J_ref"])):
                    head = [s[q][i] for q in keys] if i < n else [i] + [""] * (len(keys) - 1)
                    wr.writerow(head + [gt["J_ref"][i], gt["chi_ref"][i],
                                        gt["grad_norm_ref"][i], d["_dist"][i]])

    with open(os.path.join(outdir, "master.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=MASTER_COLS)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    return rows


README = """# analysis/ -- what is in here

Produced by `analysis/analyze_campaign.py`. Everything is derived from the
completed run directories plus the classical reference solvers in
`src/solvers/`; no surrogate is retrained.

## Log alignment

The loop updates `c_k` and `Delta` and only THEN appends the log row, so in
every row of `log.csv` the control and the radius are POST-iteration while
`chi`, `eta_g`, `eta_J`, `J_th`, `rho`, `pred` and `S` were evaluated at the
centre BEFORE the step:

    control in row k  =  centre  c_{k+1}
    Delta   in row k  =  radius  Delta_{k+1}
    chi, eta_*, J_th  =  quantities at  c_k, Delta_k

Read naively, the control trajectory runs one iteration ahead of the
certificate curves, and the gradient gate is drawn with the wrong Delta.
Every figure and table here uses the realigned series.

`c_0` itself never appears in the log (the first row already carries `c_1`).
It is recovered from the case's own `c0` and accepted only if the reference
objective there matches the logged `J_theta(c_0)` to within 3*eta_J -- i.e.
only if the certificate vouches for the recovery. A case that picks its start
with the trained surrogate (a `select_start` hook) is not recoverable, and
iteration 0 then carries no ground truth. `c0_recovery` in `master.csv`
records the outcome per run and case.

## figures/<run>/<case>.png -- the 2x3 per-case figure

1. **control trajectory** -- solid: the trust-region centres from `log.csv`.
   Dashed, same colour: the reference optimum c* (analytic for C1 and C2,
   otherwise SLSQP on the discrete problem the reference solver poses).
2. **certified quantities** -- chi, eta_g, Delta, the **gradient gate**
   max(kappa_g min(chi,Delta), kappa_g tol S) in red, the certificate
   chi + eta_g in black, and tol. Red shading marks iterations where the gate
   was violated (`stall = 1`). The gold star is `best_certified_bound` at
   `best_iter`. Dotted verticals are committed solves, labelled by role.
3. **rho** -- green accepted, red rejected, **grey hatched = no step**: rho is
   NaN there because the loop did not step (pred = 0, a terminal-refine
   iteration, or the certified-stop row). Open circles are rho_raw, the
   decrease the surrogate itself reports; rho_raw >> rho is the signature of a
   certificate-width-dominated (noise) rejection.
4. **objective view** -- J_theta against **J_ref, the ground truth**, evaluated
   with the reference solver at every logged control. J_ref is flat across
   rejections because `log.csv` records the trust-region centre, not the
   rejected trial point: it can never rise.
5. **certificate validity** -- the primary test is
   |J_theta - J_ref| <= eta_J: exact, needs no projection, and is a genuine
   certificate test on every case. |chi_theta - chi_ref| <= eta_g is shown as
   a secondary diagnostic; it is a certificate test only where the feasible
   set does NOT depend on the state. C6's does (its pointwise state
   constraint is active at the solution), so there the loop projects onto
   the set defined by the surrogate's state while this script projects onto
   the set defined by the solver's state: a gap between the two chi values
   is a difference of sets, not a violated bound, and it is excluded from
   the count.
6. **distance to the reference optimum** -- ||c_k - c*_ref||, with the
   certified distance bound where the curvature certificate closed.

## What "certified" means

`status = certified_critical` means the run found an iterate with

    chi_k + eta_g,k  <=  tol       (tol from summary.json; default 1e-4)

Since |chi_true - chi_theta| <= eta_g, this **proves** the true criticality
measure of the reduced problem at that control is at most tol. It is a
first-order stationarity certificate, not a claim about distance to the
optimizer or about the objective gap; those are the separate, optional
`optimality_gap` block, which needs a certified curvature bound.
`certified_critical_anchored` is the same test passed with the anchored pair
(chi_a + eta_g^h) instead.

## tables/

* `master.csv` -- one row per (run, case), including
  `slack_J` = max_k (|J_theta - J_ref| - eta_J), which **must be <= 0**: a
  positive value is a real certificate violation and invalidates everything
  else here. `slack_chi` is the chi analogue, meaningful only where
  `chi_is_certificate_test` is 1. `c0_recovery` records how c_0 was obtained
  (see above).
* `<run>__<case>.csv` -- the full merged per-iteration series.

## cache/

`reference_optima.json` and `trajectories.json` make re-plotting instant.
Delete them, or pass `--refresh`, to recompute.
"""


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=HERE,
                    help="folder holding the run directories, e.g. data/campaign "
                         "(default: the folder of this script)")
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--cases", nargs="*", default=CASE_KEYS)
    ap.add_argument("--outdir", default="analysis")
    ap.add_argument("--n_starts", type=int, default=1,
                    help="multi-start count for the reference optimum")
    ap.add_argument("--ref_maxiter", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_reference", action="store_true",
                    help="skip the reference optima (panels 1 and 6 degrade)")
    ap.add_argument("--no_chi_ref", action="store_true",
                    help="skip the projected chi_ref (panel 5 degrades); "
                         "faster on the constrained cases")
    ap.add_argument("--refresh", action="store_true", help="ignore the caches")
    ap.add_argument("--dpi", type=int, default=140)
    args = ap.parse_args(argv)

    out = os.path.join(args.root, args.outdir) if not os.path.isabs(args.outdir) \
        else args.outdir
    for sub in ("", "cache", "tables", "figures", "figures/compare", "figures/cross"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    cache_ref_path = os.path.join(out, "cache", "reference_optima.json")
    cache_tr_path = os.path.join(out, "cache", "trajectories.json")
    cache_ref = {} if args.refresh or not os.path.isfile(cache_ref_path) \
        else json.load(open(cache_ref_path))
    cache_tr = {} if args.refresh or not os.path.isfile(cache_tr_path) \
        else json.load(open(cache_tr_path))

    print("=" * 78)
    print(f"analyze_campaign  root={args.root}  out={out}")
    print("=" * 78)

    # ---- stage 0: read ---------------------------------------------------
    data, problems = {}, []
    for run in args.runs:
        print(f"[read] {run}")
        got = load_run(args.root, run, set(args.cases))
        if got:
            data[run] = got
            print(f"       {len(got)} case(s): {', '.join(sorted(got))}")
    if not data:
        print("nothing to analyse -- check --root and --runs")
        return 1

    # ---- stage 1+2: ground truth ----------------------------------------
    for run, cases in data.items():
        for ck, rec in sorted(cases.items()):
            print(f"[ground truth] {run}/{ck}")
            S = rec["summary"]
            rec["_run"] = run
            a = _Args(S.get("args") or {})
            kw = solver_kwargs_from_args(ck, a)
            sig = kwargs_signature(ck, kw)
            p = int(S.get("p", 0)) or len(S.get("c_final") or [])

            rec["_series"] = series_of(rec["rows"], S)
            try:
                rec["_controls"] = controls_of(rec["rows"], p)
            except Exception as exc:                              # noqa: BLE001
                problems.append(f"{run}/{ck}: controls unreadable ({exc})")
                rec["_controls"] = np.full((len(rec["rows"]), p), np.nan)

            # the centre sequence c_0 ... c_n (log rows are post-iteration)
            c0, c0_note = (None, "--no_reference") if args.no_reference else \
                guess_c0(ck, kw, rec["rows"], rec["_series"])
            rec["_c0_note"] = c0_note
            if c0 is None:
                c0 = np.full(p, np.nan)
            rec["_centres"] = centre_sequence(rec["_controls"], c0)

            # reference optimum (cached by case + solver kwargs)
            if args.no_reference:
                rec["_ref"] = dict(case=ck, source="skipped",
                                   c_ref=[float("nan")] * p,
                                   J_ref=float("nan"), note="--no_reference")
            else:
                if sig not in cache_ref:
                    ns = args.n_starts
                    try:
                        cache_ref[sig] = reference_optimum(
                            ck, kw, ns, args.ref_maxiter, args.seed)
                    except Exception as exc:                      # noqa: BLE001
                        problems.append(f"{run}/{ck}: reference optimum failed "
                                        f"({exc})")
                        cache_ref[sig] = dict(case=ck, source="FAILED",
                                              c_ref=[float("nan")] * p,
                                              J_ref=float("nan"), note=str(exc))
                    json.dump(cache_ref, open(cache_ref_path, "w"), indent=1)
                rec["_ref"] = cache_ref[sig]

            # trajectory ground truth over the CENTRES (cached by run + case)
            tkey = f"{run}|{ck}|{sig}|{len(rec['rows'])}|centres"
            if tkey not in cache_tr:
                try:
                    cache_tr[tkey] = trajectory_ground_truth(
                        ck, kw, rec["_centres"], want_chi=not args.no_chi_ref)
                except Exception as exc:                          # noqa: BLE001
                    problems.append(f"{run}/{ck}: trajectory evaluation failed "
                                    f"({exc})")
                    n = len(rec["_centres"])
                    cache_tr[tkey] = dict(J_ref=[float("nan")] * n,
                                          grad_norm_ref=[float("nan")] * n,
                                          chi_ref=[float("nan")] * n)
                json.dump(cache_tr, open(cache_tr_path, "w"), indent=1)
            rec["_gt"] = cache_tr[tkey]

            c_ref = np.array(rec["_ref"]["c_ref"], float)
            X = rec["_centres"]
            if c_ref.shape[0] == X.shape[1]:
                cr = align_actuators(X[-1], c_ref, PERMUTATION_CASES[ck]) \
                    if ck in PERMUTATION_CASES else c_ref
                rec["_c_ref_aligned"] = [float(v) for v in cr]
                rec["_dist"] = [float(np.linalg.norm(c - cr)) for c in X]
            else:
                rec["_c_ref_aligned"] = [float("nan")] * X.shape[1]
                rec["_dist"] = [float("nan")] * len(X)
            rec["_dist_final"] = rec["_dist"][-1] if rec["_dist"] else float("nan")

    # ---- stage 4: per-case figures --------------------------------------
    for run, cases in data.items():
        rdir = os.path.join(out, "figures", run)
        os.makedirs(rdir, exist_ok=True)
        for ck, rec in sorted(cases.items()):
            path = os.path.join(rdir, f"{ck}.png")
            try:
                figure_case(run, ck, rec, rec["_series"], rec["_gt"],
                            rec["_ref"], path, dpi=args.dpi)
                print(f"[figure] {path}")
            except Exception:                                     # noqa: BLE001
                problems.append(f"{run}/{ck}: figure failed\n"
                                + traceback.format_exc(limit=3))

    # ---- stage 5: comparison + cross figures -----------------------------
    done = set()
    for run, cases in data.items():
        other = COUNTERPART.get(run)
        if not other or other not in data:
            continue
        for ck, rec in sorted(cases.items()):
            if ck not in data[other] or (ck, frozenset((run, other))) in done:
                continue
            done.add((ck, frozenset((run, other))))
            o = data[other][ck]
            path = os.path.join(out, "figures", "compare", f"{ck}.png")
            try:
                figure_compare(ck,
                               (rec, rec["_series"], rec["_gt"]),
                               (o, o["_series"], o["_gt"]), path, dpi=args.dpi)
                print(f"[figure] {path}")
            except Exception:                                     # noqa: BLE001
                problems.append(f"compare/{ck}: failed\n"
                                + traceback.format_exc(limit=3))
    try:
        figures_cross(data, os.path.join(out, "figures", "cross"), dpi=args.dpi)
        print(f"[figure] {os.path.join(out, 'figures', 'cross')}/*.png")
    except Exception:                                             # noqa: BLE001
        problems.append("cross figures failed\n" + traceback.format_exc(limit=3))

    # ---- stage 6: tables + json + readme ---------------------------------
    rows = write_tables(data, os.path.join(out, "tables"))
    with open(os.path.join(out, "ANALYSIS_DATA.json"), "w") as fh:
        json.dump({run: {ck: dict(name=r["name"], summary=r["summary"],
                                  series=r["_series"], ground_truth=r["_gt"],
                                  reference=r["_ref"], dist=r["_dist"])
                         for ck, r in cs.items()}
                   for run, cs in data.items()}, fh, indent=1, default=float)
    with open(os.path.join(out, "README.md"), "w") as fh:
        fh.write(README)

    # ---- console summary --------------------------------------------------
    print("\n" + "=" * 110)
    print(f"{'run':26s}{'case':8s}{'status':28s}{'cert':>5s}{'bound':>11s}"
          f"{'dist':>11s}{'slack_J':>11s}{'slack_chi':>11s}")
    print("-" * 110)
    for r in rows:
        print(f"{r['run'][:25]:26s}{r['case']:8s}{str(r['status'])[:27]:28s}"
              f"{'yes' if r['certified'] else ' no':>5s}"
              f"{_f(r['best_certified_bound']):11.3e}"
              f"{_f(r['dist_final']):11.3e}"
              f"{_f(r['slack_J']):11.2e}"
              f"{_f(r['slack_chi']):11.2e}"
              + ("" if r["chi_is_certificate_test"] else "  (chi: state-dep. set)"))
    print("-" * 110)
    print("slack_J   = max_k (|J_theta - J_ref| - eta_J)   -- the certificate")
    print("            test; exact, no projection.  MUST be <= 0.")
    print("slack_chi = max_k (|chi_theta - chi_ref| - eta_g) -- diagnostic; it")
    print("            is a certificate test only where the feasible set does")
    print("            not depend on the state (i.e. not for C6).")
    bad = [r for r in rows if _f(r["slack_J"], -1) > 0]
    if bad:
        print("\n*** OBJECTIVE CERTIFICATE VIOLATED on: "
              + ", ".join(f"{r['run']}/{r['case']}" for r in bad))
        print("    this would be a real defect -- check panel 5 of those "
              "figures before trusting anything else in this directory")
    else:
        print("\nobjective certificate holds at every checkable iterate of "
              "every run.")
    if problems:
        print("\nproblems (" + str(len(problems)) + "):")
        for pmsg in problems:
            print("  - " + pmsg)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
