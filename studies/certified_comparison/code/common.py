"""Shared helpers of the certified-comparison study (numpy/scipy only).

All experiments read the logged campaign and the reference solvers of the
supplementary code.  The location of the supplementary code is taken from
the command-line option --supp, else from the environment variable
SACPITR_SUPP, else from the supplement that contains this study (../..).  No file
of the supplementary code is modified; every output goes to the folders
data/, results/ and figures/ of this experiment folder.
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
DATA = os.path.join(EXP, "data")
RESULTS = os.path.join(EXP, "results")
FIGURES = os.path.join(EXP, "figures")

TOL = 1e-4
CASES = ["case1", "case2", "case3", "case4", "case5", "case6"]
LABEL = {"case1": "C1", "case2": "C2", "case3": "C3", "case4": "C4",
         "case5": "C5", "case6": "C6"}
RUN = {"case1": "case1_poisson2d_scalarA", "case2": "case2_heat1d_twoparam",
       "case3": "case3_semilinear1d", "case4": "case4_wave_spline",
       "case5": "case5_burgers_budget_gap", "case6": "case6_state_constraint"}
ARMS = ["sa_cpitr", "cpitr", "frozen"]


# ------------------------------------------------------------------ paths
def supp_root(arg=None):
    """Absolute path of the supplementary code; puts its src/ on sys.path."""
    root = arg or os.environ.get("SACPITR_SUPP") or os.path.join(EXP, "..", "..")
    root = os.path.abspath(root)
    if not os.path.isfile(os.path.join(root, "src", "solvers", "cases.py")):
        sys.exit(f"supplementary code not found at {root!r}; pass --supp or set SACPITR_SUPP")
    src = os.path.join(root, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return root


def load_module(path, name):
    """Import a module from a file path (used for files that are not packages)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ladder(root):
    """RESOLUTION_LADDER without importing torch (sa_cpitr/__init__ imports the loop)."""
    mod = load_module(os.path.join(root, "src", "sa_cpitr", "hybrid_cert.py"), "_hybrid_cert_rev")
    return mod.RESOLUTION_LADDER


def exact_tools(root):
    """The exact (quadrature-free) terminal evaluators c1_exact ... c5_exact."""
    return load_module(os.path.join(root, "analysis", "anchored_terminal_exact.py"), "_ate_rev")


def reference(root):
    return json.load(open(os.path.join(root, "src", "solvers", "reference_optima.json")))


def summary(root, arm, key):
    return json.load(open(os.path.join(root, "data", "campaign", arm, RUN[key], "summary.json")))


def log_csv(root, arm, key):
    import csv
    path = os.path.join(root, "data", "campaign", arm, RUN[key], "log.csv")
    with open(path) as fh:
        return list(csv.DictReader(fh))


def build_case(root, key, level=0):
    """Reference case with the logged constants at mesh level `level` of the ladder."""
    from solvers.cases import ALL_CASES
    ref = reference(root)
    kw = dict(ref[key]["constants"])
    kw.update(ladder(root)[key][level])
    return ALL_CASES[key](**kw), kw


# ------------------------------------------------------------- feasible sets
def project_box(y, bounds):
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    return np.clip(y, lo, hi)


def project_box_ball(y, bounds, rmax2):
    """argmin |x - y| over {lo <= x <= hi, |x|^2 <= rmax2}.

    For a multiplier s >= 0 of the ball the minimizer is clip(y/(1+s), lo, hi);
    s is found by bisection on |x(s)|^2 = rmax2 (monotone in s)."""
    x = project_box(y, bounds)
    if x @ x <= rmax2:
        return x
    lo_s, hi_s = 0.0, 1.0
    while True:
        xs = project_box(y / (1 + hi_s), bounds)
        if xs @ xs <= rmax2:
            break
        hi_s *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo_s + hi_s)
        xs = project_box(y / (1 + mid), bounds)
        if xs @ xs > rmax2:
            lo_s = mid
        else:
            hi_s = mid
    return project_box(y / (1 + hi_s), bounds)


def project_hyperplane_ball(y, w, rhs, rmax2):
    """argmin |x - y| over {w.x = rhs, |x|^2 <= rmax2} (C5; the box +-6 is
    implied by the ball of radius sqrt(3) and never active)."""
    from scipy.optimize import brentq
    lam = (w @ y - rhs) / (w @ w)
    base = y - lam * w

    def x_of(s):
        # stationarity: x(1+s) = y - mu w with w.x = rhs
        mu = (w @ y - (1 + s) * rhs) / (w @ w)
        return (y - mu * w) / (1 + s)
    x = base
    if x @ x > rmax2:
        s = brentq(lambda t: x_of(t) @ x_of(t) - rmax2, 0.0, 1e6, xtol=1e-18, rtol=1e-15)
        x = x_of(s)
    return x


def project_polyhedron_ball(y, A, b, rmax2, tol=1e-13, itmax=200):
    """argmin |x - y| over {A x <= b, |x|^2 <= rmax2} (C6, the state constraint
    is linear in c because the state equation is linear).

    Active-set method on the linear constraints; the ball is checked after
    convergence and handled by an outer bisection on its multiplier if active.
    Returns (x, kkt_residual)."""

    def proj_lin(yv):
        act = []
        x = yv.copy()
        for _ in range(itmax):
            viol = A @ x - b
            add = [i for i in np.argsort(-viol) if viol[i] > tol and i not in act]
            if add:
                act.append(int(add[0]))
            Aa = A[act] if act else np.zeros((0, len(yv)))
            if act:
                G = Aa @ Aa.T
                mu = np.linalg.lstsq(G, Aa @ yv - b[act], rcond=None)[0]
                neg = np.where(mu < -1e-14)[0]
                if neg.size and not add:
                    act.pop(int(neg[np.argmin(mu[neg])]))
                    continue
                x = yv - Aa.T @ mu
            else:
                x = yv.copy()
            if not add and (A @ x - b).max() <= tol:
                return x
        return x

    x = proj_lin(y)
    if x @ x > rmax2:
        lo_s, hi_s = 0.0, 1.0
        while True:
            xs = proj_lin(y / (1 + hi_s))
            if xs @ xs <= rmax2:
                break
            hi_s *= 2.0
        for _ in range(100):
            mid = 0.5 * (lo_s + hi_s)
            xs = proj_lin(y / (1 + mid))
            if xs @ xs > rmax2:
                lo_s = mid
            else:
                hi_s = mid
        x = proj_lin(y / (1 + hi_s))
    return x


def c6_state_rows(case):
    """u(xS) = A c for C6 (state linear in c); rows of A and the right side."""
    tg = case.tangents(np.zeros(case.p))
    A = np.stack([t.u(case.xS) for t in tg], 1)
    return A, np.full(A.shape[0], case.U_MAX)


def criticality(case, key, c, g, A6=None):
    """chi(c) = |P_C(c - g) - c| on the feasible set of the reference case."""
    c = np.asarray(c, float)
    y = c - np.asarray(g, float)
    if key in ("case1", "case2"):
        x = project_box(y, case.bounds)
    elif key == "case3":
        x = y
    elif key == "case4":
        x = project_box_ball(y, case.bounds, case.E_MAX)
    elif key == "case5":
        x = project_hyperplane_ball(y, case.wk, 0.0, case.P_MAX)
    elif key == "case6":
        A, b = A6 if A6 is not None else c6_state_rows(case)
        x = project_polyhedron_ball(y, A, b, case.P_MAX)
    return float(np.linalg.norm(x - c))


def infeasibility(case, key, c, A6=None):
    """Largest constraint violation of c for the reference case (0 = feasible)."""
    c = np.asarray(c, float)
    v = 0.0
    if case.bounds is not None:
        lo = np.array([b[0] for b in case.bounds]); hi = np.array([b[1] for b in case.bounds])
        v = max(v, float(np.max(np.maximum(lo - c, 0))), float(np.max(np.maximum(c - hi, 0))))
    if key == "case4":
        v = max(v, float(c @ c - case.E_MAX))
    if key == "case5":
        v = max(v, abs(float(case.wk @ c)), float(c @ c - case.P_MAX))
    if key == "case6":
        A, b = A6 if A6 is not None else c6_state_rows(case)
        v = max(v, float(np.max(A @ c - b)), float(c @ c - case.P_MAX))
    return max(v, 0.0)


# --------------------------------------------------------------- anchors
def zero_majorants(key, p):
    if key == "case4":
        return (0.0, 0.0), [(0.0, 0.0)] * p
    return 0.0, np.zeros(p)


def anchored_terminal(case, key, c, A6=None, timer=None):
    """Grid anchored terminal test at c: one state and p tangent solves.

    Returns dict(J, g, eta_J, eta_g, chi, bound, delta_a, t_state, t_tangents)."""
    c = np.asarray(c, float)
    t0 = time.perf_counter()
    u = case.state(c)
    t1 = time.perf_counter()
    w = case.tangents(c, u)
    t2 = time.perf_counter()
    muS = case.M_S(u, c)
    mu_arg = muS[0] if isinstance(muS, tuple) else muS
    muV = [case.M_V(w[j], c, u, mu_arg, j) for j in range(case.p)]
    if not isinstance(muV[0], tuple):
        muV = np.asarray(muV, float)
    out = case.assemble(u, w, c, muS, muV)
    chi = criticality(case, key, c, out["g"], A6)
    return dict(J=float(out["J"]), g=np.asarray(out["g"], float), eta_J=float(out["eta_J"]),
                eta_g=float(out["eta_g"]), chi=chi, bound=chi + float(out["eta_g"]),
                delta_a=muS, t_state=t1 - t0, t_tangents=t2 - t1)


# ----------------------------------------------------------------- output
def platform_note():
    import scipy
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                machine=platform.machine(), processor=platform.processor() or "n/a",
                cpu_count=os.cpu_count())


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_new(path, text):
    """Write a file only if it does not exist yet (no overwriting)."""
    if os.path.exists(path):
        sys.exit(f"{os.path.relpath(path, EXP)} exists; remove it or choose another name")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
    print(f"wrote {os.path.relpath(path, EXP)}")


def write_json(path, obj):
    write_new(path, json.dumps(to_jsonable(obj), indent=1))


def write_csv(path, rows, fields=None):
    import csv
    import io
    fields = fields or list(rows[0].keys())
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    wr.writeheader()
    for r in rows:
        wr.writerow({k: to_jsonable(r.get(k)) for k in fields})
    write_new(path, buf.getvalue())
