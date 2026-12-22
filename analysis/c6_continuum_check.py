#!/usr/bin/env python3
"""C6: continuum feasibility of the returned controls.

The run-time certificate of C6 imposes the tightened state constraint
u <= u_max at the 41 certification nodes of Omega_sc = [0.4, 0.6]; the
certified-feasibility theorem of C6 asks for it on ALL of Omega_sc.  This
script closes that gap for the returned controls of the three arms (frozen
surrogate, solver-free CPITR, SA-CPITR).  For C6 the exact solution map is
available in closed form: -u'' = z with z a cubic B-spline gives
u = Z2(1) x - Z2(x) (Z2 the second antiderivative of z vanishing at 0), a
piecewise quintic polynomial.  The supremum of the true state over Omega_sc
is therefore computed exactly, by root finding on the piecewise-quartic
derivative plus the endpoints, not estimated on a grid.  The candidate has
residual zero up to floating point (recorded), so eps_inf = 0 for it and the
certified-feasibility theorem applies verbatim.

Reads the returned controls from the logged summaries; no optimization or
training is run.  numpy/scipy only, seconds.  The function exact_sup_state
is also used by analysis/c6_convex_gap.py.

Usage (from the root of the supplement):

    python analysis/c6_continuum_check.py

Inputs : data/campaign/{sa_cpitr,cpitr,frozen}/case6_state_constraint/summary.json
Output : results/checks/c6_continuum_check.json;
         data/derived/checks/c6_continuum_check.json is this output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.interpolate import BSpline, PPoly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

U_MAX, S_LO, S_HI = 0.06, 0.4, 0.6
RUN = "case6_state_constraint"


def load_case6():
    from solvers.cases import C6StateConstraint
    return C6StateConstraint()


def exact_sup_state(case, c, lo=S_LO, hi=S_HI):
    """sup of u(x; c) = Z2(1) x - Z2(x) over [lo, hi], exactly.

    u' = Z2(1) - Z1(x) is piecewise polynomial; candidate maxima are its
    roots inside [lo, hi] plus the endpoints.  Returns (sup, argmax,
    max residual of the candidate on the case's quadrature grid).
    """
    z = BSpline(case.kv, np.asarray(c, float).ravel(), 3)
    Z1 = z.antiderivative(1)
    Z2 = z.antiderivative(2)
    A = float(Z2(1.0) - Z2(0.0))

    def u(x):
        return A * np.asarray(x, float) - (Z2(np.asarray(x, float)) - float(Z2(0.0)))

    # u'(x) = A - Z1(x); critical points solve Z1(x) = A (piecewise polynomial)
    P1 = PPoly.from_spline(Z1)
    Pd = PPoly(P1.c.copy(), P1.x.copy())
    Pd.c[-1, :] -= A
    roots = np.atleast_1d(Pd.roots(extrapolate=False))
    if np.iscomplexobj(roots):
        roots = np.real(roots[np.abs(np.imag(roots)) < 1e-12])
    roots = roots[np.isfinite(roots)]
    cand = [lo, hi] + [float(r) for r in roots if lo <= r <= hi]
    vals = u(np.array(cand))
    i = int(np.argmax(vals))
    # residual of the solver candidate on its quadrature grid (should be ~machine eps)
    field = case.state(np.asarray(c, float))
    r = field.dxx(case.x) + case.B @ np.asarray(c, float).ravel()
    return float(vals[i]), float(cand[i]), float(np.max(np.abs(r)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement (holds campaign/)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "checks"), help="output folder")
    A = ap.parse_args(argv)
    case = load_case6()

    def summary(arm_dir):
        return json.load(open(os.path.join(A.data, "campaign", arm_dir, RUN, "summary.json")))

    arms = {"sa": summary("sa_cpitr"), "cpitr": summary("cpitr")}
    if os.path.exists(os.path.join(A.data, "campaign", "frozen", RUN, "summary.json")):
        arms["frozen"] = summary("frozen")

    out = {"u_max": U_MAX, "interval": [S_LO, S_HI], "arms": {}}
    for arm, s in arms.items():
        c = np.array(s["c_final"], float)
        sup, xstar, res = exact_sup_state(case, c)
        grid_max = float(np.max(case.state(c).u(case.xS)))
        feas = sup <= U_MAX
        out["arms"][arm] = {
            "c": c.tolist(), "sup_exact": sup, "argmax": xstar,
            "grid_max_41nodes": grid_max, "slack": U_MAX - sup,
            "candidate_residual_max": res, "feasible_continuum": bool(feas),
        }
        print(f"[{arm:6}] exact sup on [{S_LO},{S_HI}] = {sup:.8f} at x={xstar:.5f}"
              f"  (41-node max {grid_max:.8f}, diff {sup-grid_max:+.2e})"
              f"  slack to u_max: {U_MAX-sup:+.3e}  residual {res:.2e}"
              f"  -> {'FEASIBLE' if feas else 'VIOLATED'} on the continuum")
    os.makedirs(A.out, exist_ok=True)
    path = os.path.join(A.out, "c6_continuum_check.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
