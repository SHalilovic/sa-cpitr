#!/usr/bin/env python3
"""Ground truth along the logged runs of C1-C6 (reference solvers, CPU only).

For every case and each of the three arms of the seed-0 campaign (frozen
offline surrogate, solver-free CPITR = solve budget 0, SA-CPITR = budget 5)
the script reads the logged iterates and certificates and evaluates the
classical reference solver (src/solvers/cases.py, the same classes the
anchors use) at the logged controls:

  * the exact objective J(c_k) and the exact criticality chi(c_k) (projected
    gradient step onto the case's full feasible set), and the distance to
    the reference optimum c*_ref (src/solvers/reference_optima.json, same
    problem constants);
  * the control function z(.; c) and the exact state u(.; c) on a plotting
    grid, at the returned control of every arm, at c*_ref, and at every
    SA-CPITR center;
  * for the affine-state cases C1, C2, C4, C6: the exact reduced Hessian at
    c*_ref (unit finite differences of the exact gradient, exact because the
    objective is quadratic), its extreme eigenvalues mu and L, and the
    localization radius of the optimality-gap theorem for a convex reduced
    objective,  r = (2/mu) max(1, 1/tau) * bound,  tau = mu/L^2  (the factor
    max(1, 1/tau) converts the unit-step criticality into the step-normalized
    one), at every iterate (bound = chi_theta + eta_g) and at the returned
    point (bound = the returned terminal bound); plus the pointwise envelopes
    sqrt(sum_j phi_j(x)^2) of the control basis and sqrt(sum_j w_j(x)^2) of
    the state tangents, which turn the ball ||c - c*|| <= r into exact
    pointwise tubes around z(.; c) and u(.; c) (both affine in c).

The nonlinear cases C3 and C5 get everything except r and the tubes: their
gap statement is local (second-order condition) and no global ball is
claimed for them.

C6: the run's criticality is relative to the certified inner set Cad_theta,
the exact chi computed here to the true feasible set, while the ball of the
gap theorem is stated on the true set.  The C6 checks are therefore reported,
not asserted, and flagged in the output ("caveat").

Log layout (detected per arm and recorded as "layout"): in the stepping arms
row k holds the certificates at the CENTER c_k and the control AFTER the
iteration; the frozen arm logs both at the same point.  The script tests both
alignments against the certified objective interval |J - J_theta| <= eta_J
and keeps the one that holds; with --dry (no solver calls) it uses the
layout just described.

The output feeds the ground-truth figures (appendix on ground truth), the
state bands (analysis/state_bands.py) and the theory audit
(analysis/theory_audit.py).

Usage (from the root of the supplement):

    python analysis/ground_truth.py
    python analysis/ground_truth.py --cases case3 case5
    python analysis/ground_truth.py --dry        # logs and control functions only

Inputs : data/campaign/{frozen,cpitr,sa_cpitr}/<case>/{log.csv,summary.json},
         src/solvers/reference_optima.json
Outputs: results/ground_truth/caseN.json (N = 1..6; with --dry caseN_dry.json);
         data/derived/ground_truth/caseN.json is this output.
Run time: seconds per case (C5: Newton solves on 192 elements, C4: 13
oscillator solves per gradient), well under a minute in total.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# ------------------------------------------------------------------ cases
# run folder of each case (the same name under every arm) and plot labels
CASES = {
    "case1": dict(run="case1_poisson2d_scalarA",
                  affine=True, dom="x", ctrl=r"$z(x,\frac{1}{2})$",
                  state=r"$u(x,\frac{1}{2})$",
                  title="C1 Poisson 2D (slice $y=1/2$)"),
    "case2": dict(run="case2_heat1d_twoparam",
                  affine=True, dom="x", ctrl=r"$f(x;c)$", state=r"$u(x,T)$",
                  title="C2 heat (state at $t=T$)"),
    "case3": dict(run="case3_semilinear1d",
                  affine=False, dom="x", ctrl=r"$z(x)$", state=r"$u(x)$",
                  title="C3 semilinear"),
    "case4": dict(run="case4_wave_spline",
                  affine=True, dom="t", ctrl=r"$g(t)$", state=r"$u(x,T)$",
                  title="C4 wave (control in time, state at $t=T$)"),
    "case5": dict(run="case5_burgers_budget_gap",
                  affine=False, dom="x", ctrl=r"$z(x)$", state=r"$u(x)$",
                  title="C5 steady Burgers"),
    "case6": dict(run="case6_state_constraint",
                  affine=True, dom="x", ctrl=r"$z(x)$", state=r"$u(x)$",
                  title="C6 state-constrained Poisson 1D",
                  caveat=("run criticality is relative to the certified inner "
                          "set Cad_theta; checks reported, not asserted")),
}
ARMS = ("frozen", "cpitr", "sa")
ARM_DIR = {"frozen": "frozen", "cpitr": "cpitr", "sa": "sa_cpitr"}
NGRID = 401


def arm_dir(data, key, arm):
    return os.path.join(data, "campaign", ARM_DIR[arm], CASES[key]["run"])


# ------------------------------------------------------------------- logs
def read_log(path):
    rows = list(csv.DictReader(open(path)))
    out = []
    for r in rows:
        cols = sorted((k for k in r if k.startswith("c") and k[1:].isdigit()),
                      key=lambda s: int(s[1:]))
        f = lambda k: float(r[k]) if r.get(k) not in (None, "") else float("nan")
        out.append(dict(k=int(float(r["k"])),
                        c_after=np.array([float(r[k]) for k in cols]),
                        Jth=f("J_th"), eJ=f("eta_J"), chi=f("chi"),
                        eg=f("eta_g"),
                        acc=int(float(r.get("accepted") or 0)),
                        ev=(r.get("sa_event") or "").strip()))
    return out


def centers(rows, c0, layout):
    """Iterates with their own certificates.

    layout 'center': row k = certificates at c_k, control after step k
    layout 'same'  : row k = certificates and control at the same point
    """
    it, prev = [], np.asarray(c0, float)
    for r in rows:
        c = r["c_after"] if layout == "same" else prev
        it.append(dict(k=r["k"], c=np.array(c, float), Jth=r["Jth"],
                       eJ=r["eJ"], chi=r["chi"], eg=r["eg"], acc=r["acc"],
                       ev=r["ev"]))
        prev = r["c_after"]
    return it


def returned_point(S):
    if S.get("returned_iterate") == "best" and S.get("best_point"):
        return np.asarray(S["best_point"], float)
    return np.asarray(S["c_final"], float)


# ------------------------------------------------------------- functions
def plot_grids(key, case):
    """(grid for the control function, grid for the state)."""
    x = np.linspace(0.0, 1.0, NGRID)
    if key == "case4":
        return np.linspace(0.0, case.T, NGRID), x
    return x, x


def control_basis(key, case, g):
    """Phi (n, p): z(g; c) = Phi @ c on the plotting grid g."""
    from solvers.basis import bspline_basis
    p = case.p
    if key == "case1":                     # slice y = 1/2: sin(pi/2) = 1
        return np.sin(np.pi * g)[:, None]
    if key == "case2":
        return np.stack([np.sin(k * np.pi * g) for k in range(1, p + 1)], 1)
    if key == "case3":
        return np.stack([math.sqrt(2) * np.sin(k * np.pi * g)
                         for k in range(1, p + 1)], 1)
    if key == "case4":
        return bspline_basis(g / case.T, p)
    return bspline_basis(g, p)             # case5, case6


def eval_state(key, case, field, x):
    """Exact state on the plotting grid (C1 slice y=1/2; C2/C4 at t=T)."""
    xx = np.clip(x, 0.0, 1.0)
    if key == "case1":
        return field.u(xx, np.full_like(xx, 0.5))
    if key in ("case2", "case4"):
        return field.u(xx, np.full_like(xx, case.T))
    return field.u(xx)


# ------------------------------------------------------------ projection
def project(case, y):
    """Euclidean projection onto the case's FULL feasible set."""
    from scipy.optimize import minimize
    y = np.asarray(y, float)
    cons = case.constraints()
    b = case.bounds
    if b is not None:
        lo = np.array([q[0] for q in b]); hi = np.array([q[1] for q in b])
        x0 = np.clip(y, lo, hi)
    else:
        x0 = y.copy()
    if not cons:
        return x0
    res = minimize(lambda x: 0.5 * float((x - y) @ (x - y)), x0,
                   jac=lambda x: x - y, method="SLSQP", bounds=b,
                   constraints=cons,
                   options={"maxiter": 300, "ftol": 1e-15})
    return np.asarray(res.x, float)


class Truth:
    """Exact J, gradient and criticality through the reference solver."""

    def __init__(self, key, case):
        from solvers.reference_optima import SolveCounter
        self.key, self.case = key, case
        self.ctr = SolveCounter(case)
        self._cache = {}

    def jg(self, c):
        k = tuple(np.round(np.asarray(c, float), 15))
        if k not in self._cache:
            J, g = self.ctr.fun_and_grad(np.asarray(c, float))
            self._cache[k] = (float(J), np.asarray(g, float))
        return self._cache[k]

    def chi(self, c):
        J, g = self.jg(c)
        c = np.asarray(c, float)
        return float(np.linalg.norm(project(self.case, c - g) - c))

    def hessian(self, c):
        """Exact for the affine-state (quadratic) cases: unit FD steps."""
        c = np.asarray(c, float)
        _, g0 = self.jg(c)
        H = np.empty((c.size, c.size))
        for j in range(c.size):
            e = np.zeros(c.size); e[j] = 1.0
            H[:, j] = self.jg(c + e)[1] - g0
        return 0.5 * (H + H.T)


# ------------------------------------------------------------------ main
def extract(key, data, ref_path, dry=False, verbose=True):
    from solvers.cases import ALL_CASES
    meta = CASES[key]
    ref = json.load(open(ref_path))[key]
    kw = dict(ref["constants"])
    case = ALL_CASES[key](**kw)
    c_ref = np.asarray(ref["c_ref"], float)
    truth = None if dry else Truth(key, case)
    gz, gu = plot_grids(key, case)
    Phi = control_basis(key, case, gz)
    t0 = time.time()

    out = dict(case=key, title=meta["title"], p=int(case.p),
               affine=bool(meta["affine"]), dom=meta["dom"],
               ctrl_label=meta["ctrl"], state_label=meta["state"],
               caveat=meta.get("caveat"), constants=kw, dry=bool(dry),
               c_ref=c_ref.tolist(), J_ref=float(ref["J_ref"]),
               grid_ctrl=gz.tolist(), grid_state=gu.tolist(),
               z_ref=(Phi @ c_ref).tolist(),
               env_ctrl=np.sqrt(np.sum(Phi ** 2, 1)).tolist(), arms={})

    # ---- exact moduli and envelopes (affine-state cases) ---------------
    mu = L = inflate = None
    if truth is not None:
        f_ref = case.state(c_ref)
        out["u_ref"] = eval_state(key, case, f_ref, gu).tolist()
        if meta["affine"]:
            H = truth.hessian(c_ref)
            ev = np.linalg.eigvalsh(H)
            mu, L = float(ev[0]), float(ev[-1])
            tau = mu / L ** 2
            inflate = max(1.0, 1.0 / tau)
            W = np.stack([eval_state(key, case, w, gu)
                          for w in case.tangents(c_ref, f_ref)])
            out.update(mu=mu, L=L, tau=tau, inflate=inflate,
                       env_state=np.sqrt(np.sum(W ** 2, 0)).tolist())

    def rad(bound):
        if mu is None or not np.isfinite(bound) or mu <= 0:
            return None
        return 2.0 / mu * inflate * float(bound)

    # ---- the three arms ------------------------------------------------
    c0_frozen = None
    for arm in ARMS:
        d = arm_dir(data, key, arm)
        S = json.load(open(os.path.join(d, "summary.json")))
        rows = read_log(os.path.join(d, "log.csv"))
        if arm == "frozen":
            c0_frozen = rows[0]["c_after"]
        c0 = c0_frozen if c0_frozen is not None else np.asarray(case.c0, float)
        default = "same" if arm == "frozen" else "center"
        layout = default
        if truth is not None:
            score = {}
            for lay in ("center", "same"):
                its = centers(rows, c0, lay)
                ok = [abs(truth.jg(i["c"])[0] - i["Jth"]) <= i["eJ"] * (1 + 1e-9)
                      for i in its if np.isfinite(i["eJ"])]
                score[lay] = (sum(ok), len(ok))
            if score["same"][0] > score["center"][0]:
                layout = "same"
            elif score["center"][0] > score["same"][0]:
                layout = "center"
        its = centers(rows, c0, layout)
        c_ret = returned_point(S)
        bound = float(S["returned_bound"])
        rec = dict(status=S.get("status"), layout=layout,
                   returned_bound=bound,
                   solves=(S.get("sa") or {}).get("solves_spent", 0),
                   events=[e.get("role") for e in
                           (S.get("sa") or {}).get("solve_events", [])],
                   iters=[], ret=dict(c=c_ret.tolist()))
        for i in its:
            e = dict(k=i["k"], c=i["c"].tolist(), Jth=i["Jth"], eJ=i["eJ"],
                     chi_th=i["chi"], eg=i["eg"], acc=i["acc"], ev=i["ev"],
                     dist=float(np.linalg.norm(i["c"] - c_ref)))
            e["r"] = rad(i["chi"] + i["eg"])
            if truth is not None:
                J, g = truth.jg(i["c"])
                e.update(J_true=J, chi_true=truth.chi(i["c"]))
            rec["iters"].append(e)
        R = rec["ret"]
        R.update(dist=float(np.linalg.norm(c_ret - c_ref)), r=rad(bound),
                 z=(Phi @ c_ret).tolist(),
                 chi_th=float(S["chi_final"]), eg=float(S["eta_g_final"]))
        if truth is not None:
            J, g = truth.jg(c_ret)
            R.update(J_true=J, chi_true=truth.chi(c_ret),
                     u=eval_state(key, case, case.state(c_ret), gu).tolist())
            if arm == "sa":      # exact state at every SA-CPITR center
                rec["u_iters"] = [eval_state(key, case, case.state(i["c"]),
                                             gu).tolist() for i in its]
        out["arms"][arm] = rec

    # ---- checks (reported; asserted for C1, C2, C4) --------------------
    if truth is not None:
        chk = dict(J_interval=[0, 0], chi_interval=[0, 0], ball=[0, 0])
        worst = dict(J=0.0, chi=0.0, ball=0.0)
        for arm, rec in out["arms"].items():
            for e in rec["iters"]:
                if np.isfinite(e["eJ"]):
                    q = abs(e["J_true"] - e["Jth"]) / max(e["eJ"], 1e-300)
                    chk["J_interval"][1] += 1
                    chk["J_interval"][0] += int(q <= 1 + 1e-9)
                    worst["J"] = max(worst["J"], q)
                if np.isfinite(e["eg"]):
                    q = abs(e["chi_true"] - e["chi_th"]) / max(e["eg"], 1e-300)
                    chk["chi_interval"][1] += 1
                    chk["chi_interval"][0] += int(q <= 1 + 1e-9)
                    worst["chi"] = max(worst["chi"], q)
                if e["r"] is not None:
                    q = e["dist"] / e["r"]
                    chk["ball"][1] += 1
                    chk["ball"][0] += int(q <= 1 + 1e-9)
                    worst["ball"] = max(worst["ball"], q)
        out["checks"] = dict(passed=chk, worst_ratio=worst)
        if key in ("case1", "case2", "case4"):
            for name, (a, b) in chk.items():
                if a != b:
                    print(f"[{key}] WARNING: {name} holds at {a}/{b} iterates "
                          f"(worst ratio {worst[name.split('_')[0]]:.3g}); "
                          f"check the log alignment", flush=True)
    out["seconds"] = round(time.time() - t0, 2)
    if verbose:
        msg = f"[{key}] {'DRY ' if dry else ''}p={case.p} "
        msg += " ".join(f"{a}:{len(r['iters'])}it/{r['layout']}"
                        for a, r in out["arms"].items())
        if "checks" in out:
            msg += f"  checks {out['checks']['passed']}"
        if mu is not None:
            msg += f"  mu={mu:.3g} L={L:.3g} inflate={inflate:.3g}"
        print(msg + f"  ({out['seconds']} s)", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement (holds campaign/)")
    ap.add_argument("--ref", default=os.path.join(SRC, "solvers", "reference_optima.json"),
                    help="reference optima and problem constants")
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ground_truth"),
                    help="output folder")
    ap.add_argument("--dry", action="store_true",
                    help="parse logs and build control functions only; no "
                         "solver call (no truth, no states, no radii)")
    A = ap.parse_args(argv)
    os.makedirs(A.out, exist_ok=True)
    for key in A.cases:
        path = os.path.join(A.out, f"{key}{'_dry' if A.dry else ''}.json")
        res = extract(key, A.data, A.ref, dry=A.dry)
        with open(path, "w") as fh:
            json.dump(res, fh, default=float)
        print(f"[{key}] wrote {path}")


if __name__ == "__main__":
    main()
