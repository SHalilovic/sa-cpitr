"""Classical solver-in-the-loop optimization with certified stopping.

The optimizer is SciPy's SLSQP on the reference case (the solver and mesh
level that SA-CPITR's anchors use), with the settings of the reference
optima of the paper (ftol 1e-14, maxiter 300); SciPy's trust-constr with a
BFGS Hessian approximation can be selected instead (method="trust-constr").  Objective and gradient are
passed separately, so that SLSQP's line-search evaluations cost one state
solve and only the iterates at which SLSQP asks for a gradient cost the
gradient solves.  Every solve is counted and timed.

Certified stopping.  After every SLSQP iteration the anchored terminal test
of the paper is evaluated at the new iterate c_k with the solver output
there:  chi_a(c_k) + eta_g^a(c_k) <= tol, where g_a is the solver gradient,
eta_g^a its certificate (the assembly theorem applied to the solver state
and tangents with their own majorants), and chi_a the projected-gradient
criticality on the feasible set.  The run stops at the first feasible
iterate that passes.  Two cost conventions are recorded:

  tangent  every gradient costs p tangent solves, and the certificate at
           c_k reuses them (no extra solve);
  adjoint  every gradient costs one adjoint solve; the certificate needs
           the p tangents, which are solved only at iterates whose
           (uncertified) criticality chi_a already meets tol, a necessary
           condition for chi_a + eta_g^a <= tol.

The iterates are the same in both conventions (the adjoint gradient of the
discrete objective equals the tangent gradient), so one run gives both
counts.  The adjoint solves themselves are not implemented here; their
number is counted.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from common import TOL, anchored_terminal, criticality, infeasibility, zero_majorants


class CountingProblem:
    """Objective, gradient and certificate of a reference case with solve accounting."""

    def __init__(self, case, key, A6=None):
        self.case, self.key, self.A6 = case, key, A6
        self.p = case.p
        self._state = {}           # bytes(c) -> state field
        self._grad = {}            # bytes(c) -> (J, g)
        self._tang = {}            # bytes(c) -> tangents
        self.n_state = 0           # state solves
        self.n_grad = 0            # gradient evaluations (p tangents or 1 adjoint each)
        self.t_state = []          # seconds per state solve
        self.t_tangent = []        # seconds per tangent solve (time of p tangents / p)
        self.trace = []

    def _k(self, c):
        return np.asarray(c, float).tobytes()

    def state(self, c):
        k = self._k(c)
        if k not in self._state:
            t0 = time.perf_counter()
            self._state[k] = self.case.state(np.asarray(c, float))
            self.t_state.append(time.perf_counter() - t0)
            self.n_state += 1
        return self._state[k]

    def tangents(self, c):
        k = self._k(c)
        if k not in self._tang:
            u = self.state(c)
            t0 = time.perf_counter()
            self._tang[k] = self.case.tangents(np.asarray(c, float), u)
            self.t_tangent.append((time.perf_counter() - t0) / self.p)
        return self._tang[k]

    def fun(self, c):
        u = self.state(c)
        muS, muV = zero_majorants(self.key, self.p)
        # J needs no tangents; assemble with an empty tangent list
        out = self.case.assemble(u, [], np.asarray(c, float), muS, muV)
        return float(out["J"])

    def jac(self, c):
        k = self._k(c)
        if k not in self._grad:
            u = self.state(c)
            w = self.tangents(c)
            muS, muV = zero_majorants(self.key, self.p)
            out = self.case.assemble(u, w, np.asarray(c, float), muS, muV)
            self._grad[k] = (float(out["J"]), np.asarray(out["g"], float))
            self.n_grad += 1
        return self._grad[k][1]

    def certificate(self, c):
        """Anchored terminal test at c from the cached solver outputs."""
        c = np.asarray(c, float)
        u = self.state(c)
        w = self.tangents(c)
        muS = self.case.M_S(u, c)
        mu_arg = muS[0] if isinstance(muS, tuple) else muS
        muV = [self.case.M_V(w[j], c, u, mu_arg, j) for j in range(self.p)]
        if not isinstance(muV[0], tuple):
            muV = np.asarray(muV, float)
        out = self.case.assemble(u, w, c, muS, muV)
        chi = criticality(self.case, self.key, c, out["g"], self.A6)
        return dict(J=float(out["J"]), chi=chi, eta_g=float(out["eta_g"]),
                    eta_J=float(out["eta_J"]), bound=chi + float(out["eta_g"]))


def counted_constraints(P):
    """The case's constraints in SciPy form, with every state solve counted.

    C6 is the only case whose constraint needs the state (u <= u_max at the
    41 points of the reference solver).  The case's own constraint calls the
    solver without counting and has no Jacobian, so here it is evaluated
    through the counting cache, with the exact Jacobian -A6 (the state is
    affine in c, so its Jacobian is the matrix of tangent values, which does
    not depend on c)."""
    case, key = P.case, P.key
    cons = case.constraints()
    if key != "case6":
        return cons
    A6, b6 = P.A6
    xS = case.xS
    state_con = {"type": "ineq",
                 "fun": lambda z: b6 - P.state(z).u(xS),
                 "jac": lambda z: -A6}
    return [state_con] + [c for c in cons[1:]]


def run_certified_slsqp(case, key, x0, A6=None, tol=TOL, maxiter=300, ftol=1e-14,
                        stop_on_certificate=True, method="SLSQP"):
    """SLSQP from x0 with the certified stopping test after every iteration.

    Returns a dict with the stop point, the per-iteration trace and the
    solve counts in the tangent and adjoint conventions."""
    P = CountingProblem(case, key, A6)
    cons = counted_constraints(P)
    x0 = np.asarray(x0, float)
    p = case.p
    state = dict(stopped=False, k=0, n_trigger=0, stop=None)

    def record(x, k):
        # chi from the gradient alone (what an adjoint-based run has), then the certificate
        g = P.jac(x)
        chi = criticality(case, key, x, g, A6)
        viol = infeasibility(case, key, x, A6)
        trig = chi <= tol and viol <= 1e-10
        if trig:
            state["n_trigger"] += 1
        cert = P.certificate(x)
        row = dict(k=k, J=cert["J"], chi=cert["chi"], eta_g=cert["eta_g"], eta_J=cert["eta_J"],
                   bound=cert["bound"], infeas=viol, trigger=bool(trig),
                   n_state=P.n_state, n_grad=P.n_grad, n_trigger=state["n_trigger"],
                   c=np.asarray(x, float).tolist())
        P.trace.append(row)
        return row

    t0 = time.perf_counter()
    r0 = record(x0, 0)
    if stop_on_certificate and r0["bound"] <= tol and r0["infeas"] <= 1e-10:
        state.update(stopped=True, stop=r0)

    def cb(intermediate_result):
        state["k"] += 1
        row = record(intermediate_result.x, state["k"])
        if stop_on_certificate and not state["stopped"] and row["bound"] <= tol and row["infeas"] <= 1e-10:
            state.update(stopped=True, stop=row)
            raise StopIteration

    res = None
    if not state["stopped"]:
        if method == "SLSQP":
            opts = {"maxiter": maxiter, "ftol": ftol}
        else:                       # trust-constr with a quasi-Newton (BFGS) Hessian
            opts = {"maxiter": maxiter, "gtol": 1e-12, "xtol": 1e-14}
        kw = {}
        if method == "trust-constr":
            from scipy.optimize import BFGS
            kw["hess"] = BFGS()
        res = minimize(P.fun, x0, jac=P.jac, method=method, bounds=case.bounds, constraints=cons,
                       callback=cb, options=opts, **kw)
    wall = time.perf_counter() - t0
    if not state["stopped"]:
        # SLSQP converged (or hit maxiter) without a certified iterate: test the final point
        xf = res.x
        row = record(xf, state["k"] + 1)
        state["stop"] = row
    stop = state["stop"]
    n_state, n_grad = stop["n_state"], stop["n_grad"]
    # tangent convention: 1 state solve per evaluation, p tangent solves per gradient
    tangent_total = n_state + p * n_grad
    # adjoint convention: 1 adjoint solve per gradient, p tangent solves at each trigger
    if stop_on_certificate:
        adjoint_total = n_state + n_grad + p * stop["n_trigger"]
    else:
        # run to the optimizer's own convergence; one certificate at the final point
        adjoint_total = n_state + n_grad + p
    # for p = 1 a tangent costs the same as an adjoint, so the cheaper count is reported
    adjoint_total = min(adjoint_total, tangent_total)
    return dict(case=key, p=p, method=method, x0=x0.tolist(), certified=bool(stop["bound"] <= tol and stop["infeas"] <= 1e-10),
                stop_k=int(stop["k"]), c_stop=stop["c"], J_stop=stop["J"], chi_stop=stop["chi"],
                eta_g_stop=stop["eta_g"], bound_stop=stop["bound"], infeas_stop=stop["infeas"],
                n_state=int(n_state), n_grad=int(n_grad), n_trigger=int(stop["n_trigger"]),
                solves_tangent_convention=int(tangent_total),
                solves_adjoint_convention=int(adjoint_total),
                slsqp_message=None if res is None else str(res.message),
                slsqp_nit=None if res is None else int(res.nit),
                wall_seconds=wall,
                t_state_median=float(np.median(P.t_state)) if P.t_state else None,
                t_tangent_median=float(np.median(P.t_tangent)) if P.t_tangent else None,
                trace=P.trace)
