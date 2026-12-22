#!/usr/bin/env python3
"""Exact (quadrature-free) evaluation of the solver-side terminal certificates.

The campaign evaluates every certificate on a fixed Gauss grid.  For the
solver branch this is not necessary: every anchor reconstruction is a
piecewise polynomial (quintic splines in t for C2/C4, in x for C5) or a
finite sine series (C1, C3), the loads are B-splines or sines and the
targets are modal fields or a sin(pi x), so every quantity consumed by the
anchored terminal test  chi_a + eta_g^a <= tol  can be integrated exactly up
to floating point: Gauss rules aligned with the spline breakpoints at a
degree that makes them exact, Parseval for sine series, root finding for sup
norms and for int |rho|.  The quadrature remainder is then zero by
construction and no derivative bound is needed.  This supports the paper's
statement (certificate-validity paragraph and the appendix on exact
verification) that the anchored C2, C4 and C5 terminal certificates, and
verification anchors at the returned C1 and C3 controls, pass the terminal
test with exact integrals.

Anchored terminal certificates of the runs.  For the three SA-CPITR runs
that certified at a gradient anchor (C2, C4, C5) the anchor is rebuilt at
the logged control and mesh level with the deterministic reference solver
(the class the run used), the run's grid evaluation is reproduced first (a
check of the rebuild against the logged chi_a and eta_g^a), and then every
term is recomputed exactly: delta_a, delta_{a,j}, ||u_h - u_d||, ||w_{h,j}||,
g_a, chi_a, eta_g^a and the terminal inequality, next to the grid values.

Verification anchors (default on; --no_verification_anchors skips them).  C1
and C3 were certified by the surrogate alone.  A terminal verification anchor
is built post hoc at the returned control (C1: one state + one tangent
solve; C3: one state + four tangent solves) and its terminal test is
evaluated exactly.  These solves are not part of the runs' solve accounting
and are reported as a separate verification mode ("post_hoc").

C5 detail.  The run's equality constraint sum_k c_k w_k = 0 uses w_k = the
mean of B_k over the 192 midpoints of the certification grid (the surrogate
code's convention), whereas the exact coefficients are int B_k dx.  The
returned control satisfies the run's equality exactly and the exact one to
1.9e-5.  Both chi_a are reported: relative to the run's set (reproduces the
log) and relative to the exact feasible set.  Since the returned control is
not itself in the exact set, the strict statement is made at its projection
c_bar onto that set (7.4e-5 away), with a fresh anchor built there (1 + p
PDE solves, post hoc) and the exact terminal test evaluated at c_bar.

Floating point is the only remaining error: every Gauss rule used is exact
for the polynomial degree it meets (n points: degree 2n - 1); the C5
sine-times-spline integrals carry an explicit remainder bound (recorded,
about 1e-70).  numpy/scipy only, seconds.

Usage (from the root of the supplement):

    python analysis/anchored_terminal_exact.py
    python analysis/anchored_terminal_exact.py --no_verification_anchors   # C2, C4, C5 only

Inputs : data/campaign/sa_cpitr/<case>/summary.json (logged terminal anchor
         attempts and solve events), src/solvers/reference_optima.json
         (problem constants)
Output : results/checks/anchored_terminal_exact.json;
         data/derived/checks/anchored_terminal_exact.json is this output.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy.interpolate import BSpline, PPoly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

PI = math.pi
TOL = 1e-4


# ----------------------------------------------------------- polynomial tools
def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def piece_nodes(breaks, n):
    """Composite Gauss nodes/weights on consecutive breakpoints (exact to degree 2n-1 per piece)."""
    xg, wg = gauss(n)
    a, b = breaks[:-1], breaks[1:]
    mid, half = 0.5 * (a + b), 0.5 * (b - a)
    X = (mid[:, None] + half[:, None] * xg[None, :]).ravel()
    W = (half[:, None] * wg[None, :]).ravel()
    return X, W


def unique_breaks(*arrays, lo=0.0, hi=1.0):
    b = np.unique(np.concatenate([np.asarray(a, float).ravel() for a in arrays]))
    b = b[(b >= lo - 1e-15) & (b <= hi + 1e-15)]
    b[0], b[-1] = lo, hi
    return b


def pp_of_bspline(spl):
    return PPoly.from_spline(spl)


def int_abs_poly(c, a, b):
    """int_a^b |p(s)| ds for p(s) = sum c_n s^n, exactly (split at real roots)."""
    coef = np.array(c, float)
    if np.all(coef == 0):
        return 0.0
    cut = [a, b]
    if coef.size > 1:
        r = np.roots(coef[::-1])
        r = r[np.abs(r.imag) < 1e-12 * max(1.0, np.abs(r).max())].real
        cut += [float(x) for x in r if a < x < b]
    cut = sorted(set(cut))
    anti = np.concatenate([[0.0], coef / np.arange(1, coef.size + 1)])
    total = 0.0
    for u, v in zip(cut[:-1], cut[1:]):
        total += abs(np.polyval(anti[::-1], v) - np.polyval(anti[::-1], u))
    return total


def sup_abs_pp(pp, lo=0.0, hi=1.0):
    """Exact sup |p| of a piecewise polynomial on [lo,hi]: roots of p' plus breakpoints."""
    cand = [lo, hi] + [float(x) for x in np.atleast_1d(pp.derivative().roots(extrapolate=False)) if np.isreal(x) and lo <= x.real <= hi]
    cand += [float(x) for x in pp.x if lo <= x <= hi]
    return float(np.max(np.abs(pp(np.array(cand)))))


# --------------------------------------------------------------- projections
def project_box(y, bounds):
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    return np.clip(y, lo, hi)


def project_hyperplane_ball(y, w, rhs, P, bounds):
    """argmin 1/2|x-y|^2 s.t. w.x = rhs, |x|^2 <= P (box asserted inactive)."""
    from scipy.optimize import brentq

    def x_of(sig):
        lam = (w @ y - rhs) / (w @ w)
        return (y - lam * w) / (1 + 2 * sig)
    x = x_of(0.0)
    if x @ x > P:
        sg = brentq(lambda t: x_of(t) @ x_of(t) - P, 0.0, 10.0, xtol=1e-18)
        x = x_of(sg)
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    assert np.all(x >= lo - 1e-12) and np.all(x <= hi + 1e-12), "box active: not handled"
    return x


# ------------------------------------------------------------------- C2 exact
def c2_exact(case, c, CF):
    """Anchored terminal quantities for C2 with exact time integration."""
    st = case.state(c)                       # ModalTimeField, splines per mode
    tg = case.tangents(c)
    tgt = case._modal(case.A_TARGET)
    D, lam, T = case.D, case.lam, case.T
    p = case.p
    pps = [pp_of_bspline(s) for s in st.spl]
    br = unique_breaks(*[pp.x for pp in pps], lo=0.0, hi=T)
    X, W = piece_nodes(br, 8)                # rho degree 5 -> rho^2 degree 10, exact
    c = np.asarray(c, float)

    def mode_vals(field):
        q = np.stack([s(X) for s in field.spl], 1)
        dq = np.stack([s(X) for s in field.dspl], 1)
        return q, dq
    q, dq = mode_vals(st)
    qt, _ = mode_vals(tgt)
    # residual per mode: rho_k = c_k - q_k' - lam_k q_k, lam_k = D (k pi)^2 as stored by the case
    # (the x-integral of sin^2 is 1/2)
    rho = c[None, :] - dq - lam[None, :] * q
    nr2 = 0.5 * float(np.sum(W[:, None] * rho ** 2))
    delta_a = CF ** 2 / D * math.sqrt(nr2)
    um2 = 0.5 * float(np.sum(W[:, None] * (q - qt) ** 2))
    um = math.sqrt(um2)
    g = np.empty(p); nw = np.empty(p); daj = np.empty(p)
    for j, tf in enumerate(tg):
        wq, dwq = mode_vals(tf)
        e = np.zeros(p); e[j] = 1.0
        rhoj = e[None, :] - dwq - lam[None, :] * wq
        daj[j] = CF ** 2 / D * math.sqrt(0.5 * float(np.sum(W[:, None] * rhoj ** 2)))
        nw[j] = math.sqrt(0.5 * float(np.sum(W[:, None] * wq ** 2)))
        g[j] = 2 * case.obj_w * 0.5 * float(np.sum(W[:, None] * (q - qt) * wq)) + case.alpha * c[j]
    eg = 2 * case.obj_w * (delta_a * nw + (um + delta_a) * daj)
    eta_g = float(np.sqrt(np.sum(eg ** 2)))
    chi = float(np.linalg.norm(project_box(c - g, case.bounds) - c))
    return dict(delta_a=delta_a, delta_a_j=daj.tolist(), um=um, nw=nw.tolist(), g=g.tolist(),
                eta_g=eta_g, chi=chi, bound=chi + eta_g, n_pieces=int(len(br) - 1),
                method="quintic splines in t x sine modes; 8-point Gauss per spline piece (exact to degree 15; integrands degree <= 10); x-integrals analytic")


# ------------------------------------------------------------------- C4 exact
def c4_exact(case, c, CF):
    from solvers.cases import control_knots
    c = np.asarray(c, float)
    st = case.state(c)
    tg = case.tangents(c)
    T, a_sp, om, p = case.T, case.a, case.omega, case.p
    kv = control_knots(p)
    # continuous forcing g(t) = sum_k c_k B_k(t/T) as a scipy BSpline in t/T
    Bs = [BSpline(kv, np.eye(p)[k], 3, extrapolate=False) for k in range(p)]
    # check that the project's Cox-de Boor basis equals scipy's on random points
    from solvers.basis import bspline_basis
    tt = np.random.default_rng(1).uniform(0, 1, 50)
    Bmat = bspline_basis(tt, p)
    assert np.allclose(Bmat, np.stack([np.nan_to_num(B(tt)) for B in Bs], 1), atol=1e-12)

    def R_of(field, coef):
        """R = int_0^T |q'' + om^2 q - g(t)| dt * ||sin||, exactly."""
        pq = pp_of_bspline(field.spl[0])
        pg = pp_of_bspline(BSpline(kv, np.asarray(coef, float), 3))   # in s = t/T
        br = unique_breaks(pq.x, pg.x * T, lo=0.0, hi=T)
        total = 0.0
        for a, b in zip(br[:-1], br[1:]):
            tm = 0.5 * (a + b)
            # Taylor coefficients about tm of q'' + om^2 q (degree 5) and of g (degree 3, in t)
            cq = np.array([float(pq.derivative(n + 2)(tm)) / math.factorial(n) if n <= 3 else 0.0 for n in range(6)])
            cq += om ** 2 * np.array([float(pq.derivative(n)(tm)) / math.factorial(n) for n in range(6)])
            cg = np.array([float(pg.derivative(n)(tm / T)) / (T ** n) / math.factorial(n) if n <= 3 else 0.0 for n in range(6)])
            total += int_abs_poly(cq - cg, a - tm, b - tm)
        return total * case.sin_l2, int(len(br) - 1)
    R, npc = R_of(st, c)
    mu0, mu1 = CF * R / a_sp, R
    qT, dqT = float(st.spl[0](T)), float(st.dspl[0](T))
    s2 = math.sqrt(0.5)                      # ||sin(pi x)||
    sm, vm = abs(qT - 0.15) * s2, abs(dqT) * s2
    g = np.empty(p); eg = np.empty(p); muV = []
    for k, tf in enumerate(tg):
        Rk, _ = R_of(tf, np.eye(p)[k])
        m0, m1 = CF * Rk / a_sp, Rk
        muV.append((m0, m1))
        wT, dwT = float(tf.spl[0](T)), float(tf.dspl[0](T))
        nk, nkt = abs(wT) * s2, abs(dwT) * s2
        g[k] = 0.5 * ((qT - 0.15) * wT + dqT * dwT) + case.alpha * c[k]
        eg[k] = (mu0 * nk + (sm + mu0) * m0) + (mu1 * nkt + (vm + mu1) * m1)
    eta_g = float(np.sqrt(np.sum(eg ** 2)))
    y = c - g
    x = project_box(y, case.bounds)
    assert x @ x <= case.E_MAX, "energy ball active: not handled"
    chi = float(np.linalg.norm(x - c))
    return dict(delta_a=[mu0, mu1], delta_a_j=[list(m) for m in muV], um=sm, vm=vm, g=g.tolist(),
                eta_g=eta_g, chi=chi, bound=chi + eta_g, n_pieces=npc,
                method="quintic spline q(t); rho = q''+om^2 q - g(t) exact polynomial per piece (union of spline breakpoints and control knots); int|rho| by exact root splitting; terminal norms analytic")


# ------------------------------------------------------------------- C5 exact
def c5_exact(case, c, CF, w_run):
    from solvers.cases import control_knots
    c = np.asarray(c, float)
    st = case.state(c)
    tg = case.tangents(c, st)
    nu, p, sp = case.nu, case.p, case.space
    kvc = control_knots(p)

    def pp_field(f):
        a_full = np.zeros(sp.n_all); a_full[sp.dof] = f.a
        return pp_of_bspline(BSpline(sp.kv, a_full, sp.degree))
    pu = pp_field(st)
    pz = pp_of_bspline(BSpline(kvc, c, 3))
    br = unique_breaks(pu.x, pz.x)
    X, W = piece_nodes(br, 10)               # rho degree 9 -> rho^2 degree 18: exact
    Xs, Ws = piece_nodes(br, 12)             # spline x sin(pi x) with remainder bound
    u, ux, uxx = pu(X), pu.derivative(1)(X), pu.derivative(2)(X)
    z = pz(X)
    rho = nu * uxx - u * ux + z
    nr = math.sqrt(float(np.sum(W * rho ** 2)))
    U = sup_abs_pp(pu)
    b = nu - U * CF
    disc = b ** 2 - CF ** 2 * nr
    assert b > 0 and disc >= 0, "verified fixed point fails with exact values"
    d_minus = (b - math.sqrt(disc)) / CF
    kappa = b - 0.5 * CF * d_minus
    assert kappa > 0
    delta_a = CF ** 2 * nr / kappa
    kappa_lin = nu - (U + d_minus) * CF
    assert kappa_lin > 0
    # misfit with u_d = 0.30 sin(pi x): int u^2 exact; int u sin(pi x) by 12-point Gauss + remainder bound
    int_u2 = float(np.sum(W * u ** 2))
    int_us = float(np.sum(Ws * pu(Xs) * np.sin(PI * Xs)))
    # remainder bound per piece for f = p(x) sin(pi x), p of degree 5 (Taylor coefficient bound)
    n = 12
    hmax = float(np.max(np.diff(br)))
    Egl = hmax ** (2 * n + 1) * math.factorial(n) ** 4 / ((2 * n + 1) * math.factorial(2 * n) ** 3)
    # |f^(2n)| <= sum_m C(2n,m) |p^(m)| pi^(2n-m), |p^(m)| bounded by the exact sup of each derivative
    dsup = [sup_abs_pp(pu.derivative(m)) if m <= 5 else 0.0 for m in range(6)]
    f2n = sum(math.comb(2 * n, m) * dsup[m] * PI ** (2 * n - m) for m in range(6))
    rem_bound = Egl * f2n * (len(br) - 1)
    um2 = int_u2 - 2 * 0.30 * int_us + 0.30 ** 2 * 0.5
    um = math.sqrt(um2)
    g = np.empty(p); nw = np.empty(p); daj = np.empty(p)
    rem_total = rem_bound
    for j, tf in enumerate(tg):
        pw = pp_field(tf)
        wv, wx, wxx = pw(X), pw.derivative(1)(X), pw.derivative(2)(X)
        Bj = pp_of_bspline(BSpline(kvc, np.eye(p)[j], 3))(X)
        rhoj = nu * wxx - (u * wx + ux * wv) + Bj
        nrj = math.sqrt(float(np.sum(W * rhoj ** 2)))
        Winf = sup_abs_pp(pw)
        daj[j] = CF * (CF * nrj + Winf * delta_a) / kappa_lin
        nw[j] = math.sqrt(float(np.sum(W * wv ** 2)))
        int_uw = float(np.sum(W * u * wv))
        int_ws = float(np.sum(Ws * pw(Xs) * np.sin(PI * Xs)))
        dsw = [sup_abs_pp(pw.derivative(m)) for m in range(6)]
        rem_total += Egl * sum(math.comb(2 * n, m) * dsw[m] * PI ** (2 * n - m) for m in range(6)) * (len(br) - 1)
        g[j] = 2 * case.obj_w * (int_uw - 0.30 * int_ws) + case.alpha * c[j]
    eg = 2 * case.obj_w * (delta_a * nw + (um + delta_a) * daj)
    eta_g = float(np.sqrt(np.sum(eg ** 2)))
    y = c - g
    # (a) the run's feasible set: equality with the midpoint-grid coefficients
    x_run = project_hyperplane_ball(y, w_run, float(w_run @ c), case.P_MAX, case.bounds)
    chi_run = float(np.linalg.norm(x_run - c))
    # (b) the exact feasible set: int B_k dx coefficients, rhs 0
    x_ex = project_hyperplane_ball(y, case.wk, 0.0, case.P_MAX, case.bounds)
    chi_ex = float(np.linalg.norm(x_ex - c))
    infeas = float(np.linalg.norm(project_hyperplane_ball(c, case.wk, 0.0, case.P_MAX, case.bounds) - c))
    return dict(delta_a=delta_a, delta_a_j=daj.tolist(), um=um, nw=nw.tolist(), g=g.tolist(),
                nr=nr, U=U, kappa=kappa, kappa_lin=kappa_lin, d_minus=d_minus,
                eta_g=eta_g, chi_run_set=chi_run, chi_exact_set=chi_ex,
                bound_run_set=chi_run + eta_g, bound_exact_set=chi_ex + eta_g,
                chi=chi_ex, bound=chi_ex + eta_g,
                eq_residual_exact=float(case.wk @ c), eq_residual_run=float(w_run @ c),
                infeasibility_exact_set=infeas, gauss_sine_remainder_bound=rem_total,
                n_pieces=int(len(br) - 1),
                method="quintic B-spline state/tangents; residuals degree 9 on the union of spline and control knots; 10-point Gauss per piece (exact to degree 19); sup norms by exact root finding; sine-times-spline integrals 12-point Gauss with printed remainder bound")


# ------------------------------------------------ C1, C3 verification anchors
def c1_exact(case, c, CF2):
    c = np.asarray(c, float)
    # -Delta u = A sin sin: u = A phi/(2 pi^2) exactly, residual 0; ||phi|| = 1/2
    A = c[0]
    um = abs(A - case.A_TARGET) / (2 * PI ** 2) * 0.5
    nw = 1.0 / (2 * PI ** 2) * 0.5
    g = np.array([2 * case.obj_w * ((A - case.A_TARGET) / (2 * PI ** 2)) * (1.0 / (2 * PI ** 2)) * 0.25 + case.alpha * A])
    delta_a, daj = 0.0, np.zeros(1)
    eg = 2 * case.obj_w * (delta_a * nw + (um + delta_a) * daj)
    eta_g = float(np.sqrt(np.sum(eg ** 2)))
    chi = float(np.linalg.norm(project_box(c - g, case.bounds) - c))
    return dict(delta_a=delta_a, delta_a_j=daj.tolist(), um=um, nw=[nw], g=g.tolist(), eta_g=eta_g,
                chi=chi, bound=chi + eta_g, solves=2,
                method="single-mode modal solution is exact (residual identically zero); all norms analytic")


def c3_exact(case, c, CF, CINF):
    c = np.asarray(c, float)
    st = case.state(c)
    tg = case.tangents(c, st)
    N, p = case.N, case.p
    a = st.a
    k = np.arange(1, N + 1)
    M = 2048                                  # DST grid: exact for sine polynomials of degree < M
    x = np.arange(1, M) / M
    S = np.sin(np.outer(x, np.arange(1, M) * PI))   # (M-1) x (M-1)

    def sine_coeffs(f_vals):
        return (2.0 / M) * (S.T @ f_vals)     # exact discrete sine transform
    v = np.sin(np.outer(x, k * PI)) @ a
    # residual r = v'' - v^3 + z, all sine series; z = sum_j c_j sqrt2 sin((j+1) pi x)
    r_coef = np.zeros(M - 1)
    r_coef[:N] += -(k * PI) ** 2 * a
    r_coef[:p] += math.sqrt(2) * c
    cube = sine_coeffs(v ** 3)                # degree <= 3N < M
    assert np.max(np.abs(cube[3 * N + 2:])) < 1e-13
    r_coef -= cube
    nr = math.sqrt(0.5 * float(np.sum(r_coef ** 2)))
    delta_a = CF ** 2 * nr
    einf = CINF * CF * nr
    vinf = float(np.sum(np.abs(a)))           # rigorous sup bound
    Mv = 2 * vinf + einf
    ud = np.zeros(M - 1); ud[0] = 0.2
    mis = np.zeros(M - 1); mis[:N] = a; mis -= ud
    um = math.sqrt(0.5 * float(np.sum(mis ** 2)))
    g = np.empty(p); nw = np.empty(p); daj = np.empty(p)
    for j, tf in enumerate(tg):
        w_a = tf.a
        wv = np.sin(np.outer(x, k * PI)) @ w_a
        rv = np.zeros(M - 1)
        rv[:N] += -(k * PI) ** 2 * w_a
        rv[j] += math.sqrt(2)
        rv -= 3 * sine_coeffs(v ** 2 * wv)
        nrv = math.sqrt(0.5 * float(np.sum(rv ** 2)))
        Winf = float(np.sum(np.abs(w_a)))
        daj[j] = CF ** 2 * (nrv + 3 * Mv * Winf * delta_a)
        nw[j] = math.sqrt(0.5 * float(np.sum(w_a ** 2)))
        g[j] = 2 * case.obj_w * 0.5 * float(np.sum(mis[:N] * w_a)) + case.alpha * c[j]
    eg = 2 * case.obj_w * (delta_a * nw + (um + delta_a) * daj)
    eta_g = float(np.sqrt(np.sum(eg ** 2)))
    chi = float(np.linalg.norm(g))            # unconstrained
    return dict(delta_a=delta_a, delta_a_j=daj.tolist(), um=um, nw=nw.tolist(), g=g.tolist(), eta_g=eta_g,
                chi=chi, bound=chi + eta_g, solves=1 + p, sup_bound_note="||v||_inf, ||w||_inf bounded by sum|a_k| (rigorous, not sharp)",
                method="48-mode sine Galerkin solution; v^3 and v^2 w expanded exactly by a discrete sine transform (M=2048 > 3N); all norms by Parseval")


# -------------------------------------------------------------------- driver
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement (holds campaign/)")
    ap.add_argument("--ref", default=os.path.join(SRC, "solvers", "reference_optima.json"),
                    help="reference optima and problem constants")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "checks"), help="output folder")
    ap.add_argument("--no_verification_anchors", action="store_true",
                    help="skip the post-hoc terminal verification anchors for C1 and C3")
    A = ap.parse_args(argv)
    from solvers.cases import ALL_CASES, CF_1D, CF_2D, CINF
    from solvers.anchors import make_anchor
    from solvers.basis import bspline_basis
    from sa_cpitr.hybrid_cert import RESOLUTION_LADDER
    ref = json.load(open(A.ref))
    RUN = {"case1": "case1_poisson2d_scalarA", "case2": "case2_heat1d_twoparam",
           "case3": "case3_semilinear1d", "case4": "case4_wave_spline",
           "case5": "case5_burgers_budget_gap"}
    results = []

    def run_summary(key):
        return json.load(open(os.path.join(A.data, "campaign", "sa_cpitr", RUN[key], "summary.json")))

    def grid_terminal(case, c):
        a = make_anchor(case, c, role="R2")
        out = case.assemble(a.state, a.tangents, c, a.delta_a, a.delta_a_j)
        return a, out

    # ---- anchored terminal certificates of the runs: C2, C4, C5 ----------
    for key in ["case2", "case4", "case5"]:
        S = run_summary(key)
        att = S["sa"]["r3_attempts"][-1]      # the terminal anchor attempt that certified
        level = int(att["level"])
        kw = dict(ref[key]["constants"]); kw.update(RESOLUTION_LADDER[key][level])
        case = ALL_CASES[key](**kw)
        c = np.array(S["sa"]["solve_events"][-1]["c"], float)
        assert np.allclose(c, np.array(S["c_final"]), atol=0), "anchor control differs from c_final"
        a, grid = grid_terminal(case, c)
        # the run's projection convention for chi
        if key == "case5":
            n_mid = 192
            xm = (np.arange(n_mid) + 0.5) / n_mid
            w_run = bspline_basis(xm, case.p).mean(0)
            chi_grid = float(np.linalg.norm(project_hyperplane_ball(c - grid["g"], w_run, float(w_run @ c), case.P_MAX, case.bounds) - c))
        else:
            chi_grid = float(np.linalg.norm(project_box(c - grid["g"], case.bounds) - c))
        rebuilt = dict(chi_a=chi_grid, eta_g_h=float(grid["eta_g"]), bound=chi_grid + float(grid["eta_g"]))
        if key == "case2":
            ex = c2_exact(case, c, CF_1D)
        elif key == "case4":
            ex = c4_exact(case, c, CF_1D)
        else:
            ex = c5_exact(case, c, CF_1D, w_run)
        extra = {}
        if key == "case5":
            # the returned control is 7.4e-5 outside the exact feasible set; the strict
            # statement is made at its projection c_bar (feasible), with a fresh anchor there
            c_bar = project_hyperplane_ball(c, case.wk, 0.0, case.P_MAX, case.bounds)
            ex_bar = c5_exact(case, c_bar, CF_1D, w_run)
            extra = dict(projected_point=dict(c_bar=c_bar.tolist(), dist=float(np.linalg.norm(c_bar - c)),
                                              exact=ex_bar, solves=1 + case.p,
                                              terminal_passes_exact=bool(ex_bar["bound_exact_set"] <= TOL)))
            print(f"   projected feasible point c_bar (|c_bar-c|={extra['projected_point']['dist']:.2e}, {1 + case.p} PDE solves): "
                  f"chi_a(exact set)={ex_bar['chi_exact_set']:.6e} eta_g^a={ex_bar['eta_g']:.3e} bound={ex_bar['bound_exact_set']:.6e} <= tol: {ex_bar['bound_exact_set'] <= TOL}")
        rec = dict(case=key, arm="sa", k=int(att["k"]), level=level, constants=kw, c=c.tolist(),
                   logged=dict(chi_a=att["chi_a"], eta_g_h=att["eta_g_h"], bound=att["bound"]),
                   rebuilt_grid=rebuilt, exact=ex, **extra,
                   rebuild_matches_log=bool(abs(rebuilt["chi_a"] - att["chi_a"]) <= 1e-9 * max(1.0, att["chi_a"]) * 1e3
                                            and abs(rebuilt["eta_g_h"] - att["eta_g_h"]) <= 1e-6 * max(att["eta_g_h"], 1e-12) + 1e-14),
                   terminal_passes_exact=bool(ex["bound"] <= TOL))
        results.append(rec)
        print(f"{key} k={att['k']} level={level}")
        print(f"   logged   : chi_a={att['chi_a']:.6e} eta_g^a={att['eta_g_h']:.3e} bound={att['bound']:.6e}")
        print(f"   rebuilt  : chi_a={rebuilt['chi_a']:.6e} eta_g^a={rebuilt['eta_g_h']:.3e} bound={rebuilt['bound']:.6e}   match={rec['rebuild_matches_log']}")
        if key == "case5":
            print(f"   exact    : chi_a(run set)={ex['chi_run_set']:.6e} chi_a(exact set)={ex['chi_exact_set']:.6e} eta_g^a={ex['eta_g']:.3e} "
                  f"bound(exact set)={ex['bound_exact_set']:.6e} <= tol: {ex['bound_exact_set'] <= TOL}; eq residual exact {ex['eq_residual_exact']:.2e}, run {ex['eq_residual_run']:.2e}; sine remainder <= {ex['gauss_sine_remainder_bound']:.1e}")
        else:
            print(f"   exact    : chi_a={ex['chi']:.6e} eta_g^a={ex['eta_g']:.3e} bound={ex['bound']:.6e} <= tol: {ex['bound'] <= TOL}")
        print(f"   delta_a grid={a.delta_a} exact={ex['delta_a']}")

    # ---- verification anchors at the returned C1 and C3 controls ---------
    if not A.no_verification_anchors:
        for key in ["case1", "case3"]:
            S = run_summary(key)
            kw = dict(ref[key]["constants"]); kw.update(RESOLUTION_LADDER[key][0])
            case = ALL_CASES[key](**kw)
            c = np.array(S["c_final"], float)
            a, grid = grid_terminal(case, c)
            chi_grid = float(np.linalg.norm(project_box(c - grid["g"], case.bounds) - c)) if case.bounds else float(np.linalg.norm(grid["g"]))
            ex = c1_exact(case, c, CF_2D) if key == "case1" else c3_exact(case, c, CF_1D, CINF)
            rec = dict(case=key, arm="sa", post_hoc=True, level=0, constants=kw, c=c.tolist(),
                       surrogate_bound=S["returned_bound"],
                       rebuilt_grid=dict(chi_a=chi_grid, eta_g_h=float(grid["eta_g"]), bound=chi_grid + float(grid["eta_g"])),
                       exact=ex, terminal_passes_exact=bool(ex["bound"] <= TOL))
            results.append(rec)
            print(f"{key} verification anchor at the returned control ({ex['solves']} PDE solves)")
            print(f"   surrogate certificate (grid): {S['returned_bound']:.6e}")
            print(f"   anchor grid : chi_a={chi_grid:.6e} eta_g^a={grid['eta_g']:.3e}")
            print(f"   anchor exact: chi_a={ex['chi']:.6e} eta_g^a={ex['eta_g']:.3e} bound={ex['bound']:.6e} <= tol: {ex['bound'] <= TOL}")

    os.makedirs(A.out, exist_ok=True)
    path = os.path.join(A.out, "anchored_terminal_exact.json")
    json.dump(results, open(path, "w"), indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
