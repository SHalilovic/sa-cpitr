"""Reference solvers and majorant functionals for the six test cases C1-C6.

Each class here provides, for one case:

  state(c)                 -> conforming candidate field (solver output u_h)
  tangents(c, state)       -> list of conforming tangent candidates w_{h,j}
  M_S(field, c)            -> functional state majorant (ANY conforming field)
  M_V(tfield, c, field, mu)-> tangent majorant
  assemble(...)            -> (J, g, eta_J, eta_g) by the assembly theorem
  reduced(c)               -> (J, grad) of the reduced objective at solver accuracy
  bounds / constraints()   -> feasible set in scipy form

The majorant functionals never inspect where a field came from: this is the
fidelity-agnosticism the theory requires, and it is what lets one formula
certify both the neural surrogate and the solver output.

Problem data match the PINN case scripts exactly (controls, targets,
constraints, D = 0.1, nu = 0.2, T = 1, ...), so reference optima are directly
comparable with certified iterates.  The default alpha = 1e-2 is overridden by
the run's --alpha where a case sets its own value (see SOLVER_ARG_MAP in
sa_cpitr/hybrid_cert.py).  ALL_CASES maps 'case1'..'case6' to the classes.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from scipy.interpolate import BSpline

from .basis import (PI, ModalTimeField, SineField1D, SineField2D,
                    bspline_basis, bspline_knot_cells, gauss_legendre_01,
                    l2_inner, l2_norm, sine_coeffs_1d, sine_coeffs_2d,
                    tensor_quad_2d)
from .splines import (LinearPoisson1DField, Spline1DField, SplineSpace,
                      TensorSpline2DField, poisson2d_tensor, rhs_2d)


def control_knots(p: int, degree: int = 3) -> np.ndarray:
    """Knot vector of the project's open-uniform control B-spline basis."""
    n_knots = p + degree + 1
    return np.concatenate([np.zeros(degree),
                           np.linspace(0.0, 1.0, n_knots - 2 * degree),
                           np.ones(degree)])

CF_1D = 1.0 / PI
CF_2D = 1.0 / (PI * math.sqrt(2.0))
CINF = 0.5            # sharp H^1_0(0,1) -> L^inf constant: ||v||_inf <= 1/2 ||v'||
ALPHA = 1e-2


# ======================================================================= base
class CaseBase:
    name = "base"
    p = 1
    alpha = 0.0
    obj_w = 1.0          # J = obj_w * ||u - u_d||^2 + (alpha/2)|c|^2
    bounds = None

    def constraints(self):
        return []

    # ---- assembly (Template A) -----------------------------------------
    def assemble(self, field, tangents, c, muS, muV, reg_mask=None):
        """Assembly theorem: certified J, g and their error bounds."""
        return self.assemble_values(self._misfit(field),
                                    [self._tangent_vals(t) for t in tangents],
                                    c, muS, muV, reg_mask)

    def assemble_values(self, mis, tvals, c, muS, muV, reg_mask=None):
        """Same, from raw misfit/tangent VALUES on this case's quadrature grid.

        Used by the hybrid layer, where the values come from the surrogate and
        the majorants from an anchor: the assembly theorem does not care where
        either input came from.
        """
        um = l2_norm(mis, self._w)
        w = self.obj_w
        c = np.asarray(c, float)
        reg = np.zeros(self.p) if reg_mask is None else np.asarray(reg_mask, float)
        J = w * um ** 2 + 0.5 * self.alpha * float(c @ (c * (reg if reg.any() else 1.0)))
        g = np.empty(self.p)
        eg = np.empty(self.p)
        for j, tv in enumerate(tvals):
            nt = l2_norm(tv, self._w)
            g[j] = 2 * w * l2_inner(mis, tv, self._w) + self.alpha * c[j] * (
                reg[j] if reg.any() else 1.0)
            eg[j] = 2 * w * (muS * nt + (um + muS) * muV[j])
        eta_J = w * (2 * um + muS) * muS
        eta_g = float(np.sqrt(np.sum(eg ** 2)))
        return dict(J=float(J), g=g, eta_J=float(eta_J), eta_g=eta_g,
                    eta_g_j=eg, mu_S=float(muS), mu_V=np.asarray(muV, float))

    def target_values(self) -> np.ndarray:
        """The tracking target on this case's quadrature grid (flat).

        Lets the hybrid layer form the misfit from surrogate values without
        knowing which attribute a given case stores its target in.
        """
        for attr in ("goal", "target", "ud"):
            if hasattr(self, attr):
                return np.asarray(getattr(self, attr), float).ravel()
        raise AttributeError(f"{self.name}: no tracking target found")

    def reduced(self, c):
        """Reduced objective and gradient at solver accuracy (offline reference)."""
        f = self.state(c)
        t = self.tangents(c, f)
        out = self.assemble(f, t, c, 0.0, np.zeros(self.p))
        return out["J"], out["g"]


# ================================================================== C1 Poisson
class C1Poisson2D(CaseBase):
    """-Delta u = A sin(pi x) sin(pi y) on (0,1)^2, box A in [1,10].

    J = ||u - u_goal||^2, u_goal from A* = 7.5.  Spectral solution is EXACT
    (the load is a single eigenmode), so the solver's own majorant is 0 up to
    quadrature -- an ideal anchor.
    """
    name, p = "case1_poisson2d", 1
    A_TARGET = 7.5
    bounds = [(1.0, 10.0)]
    c0 = np.array([1.0])

    def __init__(self, nq=100, nmode=8):
        self.X, self.Y, self._w = tensor_quad_2d(nq, 4)
        self.nmode = nmode
        self.phi = np.sin(PI * self.X) * np.sin(PI * self.Y)
        self.goal = self.A_TARGET * self.phi / (2 * PI ** 2)

    # -- solver ----------------------------------------------------------
    def state(self, c):
        A = np.zeros((self.nmode, self.nmode))
        A[0, 0] = float(np.asarray(c).ravel()[0]) / (2 * PI ** 2)
        return SineField2D(A)

    def tangents(self, c, field=None):
        A = np.zeros((self.nmode, self.nmode))
        A[0, 0] = 1.0 / (2 * PI ** 2)
        return [SineField2D(A)]

    # -- majorant functionals -------------------------------------------
    def M_S(self, field, c):
        A = float(np.asarray(c).ravel()[0])
        r = field.lap(self.X, self.Y) + A * self.phi
        return CF_2D ** 2 * l2_norm(r, self._w)

    def M_V(self, tfield, c, field=None, mu=0.0, j=0):
        r = tfield.lap(self.X, self.Y) + self.phi
        return CF_2D ** 2 * l2_norm(r, self._w)

    # -- objective glue --------------------------------------------------
    def _misfit(self, field):
        return field.u(self.X, self.Y) - self.goal

    def _tangent_vals(self, tfield):
        return tfield.u(self.X, self.Y)


# ===================================================================== C2 heat
class C2Heat1D(CaseBase):
    """u_t - D u_xx = A1 sin(pi x) + A2 sin(2 pi x) on Q=(0,1)^2, D = 0.1.

    J = ||u - u_target||^2_{L2(Q)}, A* = (5,2).  Modal solution is exact.
    """
    name, p = "case2_heat1d", 2
    A_TARGET = np.array([5.0, 2.0])
    bounds = [(-1.0, 7.0), (-1.0, 4.0)]
    c0 = np.array([1.0, 1.0])

    def __init__(self, D=0.1, T=1.0, nq=120, nt=1201):
        self.D, self.T = D, T
        x, wx = gauss_legendre_01(nq, 4)
        t, wt = gauss_legendre_01(nq, 4)
        X, Tt = np.meshgrid(x, t * T, indexing="ij")
        self.X, self.Tt = X.ravel(), Tt.ravel()
        self._w = np.outer(wx, wt * T).ravel()
        self.tg = np.linspace(0.0, T, nt)
        self.modes = np.array([1, 2])
        self.lam = self.D * (self.modes * PI) ** 2
        self.target = self._modal(self.A_TARGET).u(self.X, self.Tt)

    def _modal(self, A):
        A = np.asarray(A, float).ravel()
        Q = np.stack([A[i] * (1 - np.exp(-self.lam[i] * self.tg)) / self.lam[i]
                      for i in range(2)])
        return ModalTimeField(self.tg, Q, self.modes, self.T)

    def state(self, c):
        return self._modal(c)

    def tangents(self, c, field=None):
        out = []
        for i in range(2):
            e = np.zeros(2)
            e[i] = 1.0
            out.append(self._modal(e))
        return out

    def _load(self, c):
        c = np.asarray(c, float).ravel()
        return sum(c[i] * np.sin(self.modes[i] * PI * self.X) for i in range(2))

    def M_S(self, field, c):
        r = self._load(c) - field.dt(self.X, self.Tt) + self.D * field.dxx(self.X, self.Tt)
        return CF_1D ** 2 / self.D * l2_norm(r, self._w)

    def M_V(self, tfield, c, field=None, mu=0.0, j=0):
        load = np.sin(self.modes[j] * PI * self.X)
        r = load - tfield.dt(self.X, self.Tt) + self.D * tfield.dxx(self.X, self.Tt)
        return CF_1D ** 2 / self.D * l2_norm(r, self._w)

    def _misfit(self, field):
        return field.u(self.X, self.Tt) - self.target

    def _tangent_vals(self, tfield):
        return tfield.u(self.X, self.Tt)


# =============================================================== C3 semilinear
class C3Semilinear1D(CaseBase):
    """-u'' + u^3 = z, z = sum_k c_k sqrt2 sin(k pi x), p = 4.

    J = 1/2||u - u_d||^2 + alpha/2 |c|^2, u_d = 0.2 sin(pi x), alpha = 1e-2.
    Sine-Galerkin + Newton; the cubic term makes the solver residual nonzero
    (and computable), so this is the first genuinely non-trivial majorant.
    """
    name, p = "case3_semilinear1d", 4
    alpha, obj_w = ALPHA, 0.5
    c0 = np.zeros(4)
    bounds = None

    def __init__(self, N=48, nq=300, alpha=ALPHA):
        self.alpha = float(alpha)          # set from the run's --alpha
        self.N = N
        self.x, self._w = gauss_legendre_01(nq, 5)
        self.S = np.sin(np.outer(self.x, np.arange(1, N + 1) * PI))
        self.k2 = (np.arange(1, N + 1) * PI) ** 2
        self.ud = 0.2 * np.sin(PI * self.x)
        self.phis = [math.sqrt(2) * np.sin((k + 1) * PI * self.x) for k in range(self.p)]

    def _z(self, c):
        c = np.asarray(c, float).ravel()
        return sum(c[k] * self.phis[k] for k in range(self.p))

    def state(self, c, tol=1e-13, itmax=50):
        z = self._z(c)
        zc = sine_coeffs_1d(z, self.x, self._w, self.N) * 0.5   # <z,phi_j>
        a = np.zeros(self.N)
        for _ in range(itmax):
            u = self.S @ a
            F = 0.5 * self.k2 * a + (self.S.T @ (self._w * u ** 3)) - zc
            Jac = 0.5 * np.diag(self.k2) + self.S.T @ ((self._w * 3 * u ** 2)[:, None] * self.S)
            da = np.linalg.solve(Jac, -F)
            a += da
            if np.max(np.abs(da)) < tol:
                break
        return SineField1D(a)

    def tangents(self, c, field):
        u = field.u(self.x)
        A = 0.5 * np.diag(self.k2) + self.S.T @ ((self._w * 3 * u ** 2)[:, None] * self.S)
        out = []
        for k in range(self.p):
            rhs = self.S.T @ (self._w * self.phis[k])
            out.append(SineField1D(np.linalg.solve(A, rhs)))
        return out

    def M_S(self, field, c):
        u = field.u(self.x)
        r = field.dxx(self.x) - u ** 3 + self._z(c)
        return CF_1D ** 2 * l2_norm(r, self._w)

    def _einf(self, field, c):
        u = field.u(self.x)
        r = field.dxx(self.x) - u ** 3 + self._z(c)
        return CINF * CF_1D * l2_norm(r, self._w)

    def M_V(self, tfield, c, field=None, mu=0.0, j=0):
        u = field.u(self.x)
        w = tfield.u(self.x)
        rv = tfield.dxx(self.x) - 3 * u ** 2 * w + self.phis[j]
        M_v = 2 * float(np.max(np.abs(u))) + self._einf(field, c)
        W_inf = float(np.max(np.abs(w)))
        return CF_1D ** 2 * (l2_norm(rv, self._w) + 3 * M_v * W_inf * mu)

    def _misfit(self, field):
        return field.u(self.x) - self.ud

    def _tangent_vals(self, tfield):
        return tfield.u(self.x)

    def assemble(self, field, tangents, c, muS, muV, reg_mask=None):
        return super().assemble(field, tangents, c, muS, muV,
                                reg_mask=np.ones(self.p))


# ===================================================================== C4 wave
class C4Wave1D(CaseBase):
    """u_tt - a^2 u_xx = g(t) sin(pi x), g = sum_k a_k B_k(t), p = 12.

    J = 1/2||u(T)-u_d||^2 + 1/2||u_t(T)||^2 + alpha/2|a|^2, |a|^2 <= 9.
    Only the first spatial mode is excited, so the state reduces to a forced
    oscillator, solved to tight tolerance and reconstructed as a quintic
    spline (C^4, so the strong residual is available pointwise).
    """
    name, p = "case4_wave_spline", 12
    alpha = ALPHA
    E_MAX = 9.0
    c0 = np.zeros(12)

    def __init__(self, a_speed=1.0, T=1.0, nt=4001, nq=200, alpha=ALPHA):
        self.alpha = float(alpha)          # set from the run's --alpha
        self.a, self.T = a_speed, T
        self.bounds = [(-4.0, 4.0)] * self.p
        self.tg = np.linspace(0.0, T, nt)
        self.omega = a_speed * PI
        self.B_t = bspline_basis(self.tg / T, self.p)          # (nt, p)
        x, wx = gauss_legendre_01(nq, 5)
        self.x, self.wx = x, wx
        self._w = wx                                            # slice at t=T
        t, wt = gauss_legendre_01(bspline_knot_cells(self.p), 5)
        self.tq, self.wtq = t * T, wt * T
        self.Bq = bspline_basis(self.tq / T, self.p)
        self.ud = 0.15 * np.sin(PI * x)
        self.sin_l2 = math.sqrt(0.5)                            # ||sin(pi x)||_{L2(0,1)}

    def constraints(self):
        return [{"type": "ineq",
                 "fun": lambda z: np.array([self.E_MAX - float(z @ z)]),
                 "jac": lambda z: (-2.0 * np.asarray(z, float))[None, :]}]

    # -- forced oscillator, Duhamel with dense quadrature ------------------
    def _oscillator(self, g_vals):
        """q'' + omega^2 q = g(t), q(0)=q'(0)=0, by exact per-step integration
        of a linearly interpolated forcing (2nd order, dt = 2.5e-4)."""
        t = self.tg
        dt = t[1] - t[0]
        w = self.omega
        c, s = math.cos(w * dt), math.sin(w * dt)
        q = np.zeros_like(t)
        v = np.zeros_like(t)
        # particular solution for g(t) = g0 + g1*(t-t_n) on each step
        for n in range(len(t) - 1):
            g0 = g_vals[n]
            g1 = (g_vals[n + 1] - g_vals[n]) / dt
            # homogeneous part
            qh = q[n] * c + (v[n] / w) * s
            vh = -q[n] * w * s + v[n] * c
            # particular part (integrating factor, exact for affine forcing)
            qp = (g0 / w ** 2) * (1 - c) + (g1 / w ** 3) * (w * dt - s)
            vp = (g0 / w) * s + (g1 / w ** 2) * (1 - c)
            q[n + 1] = qh + qp
            v[n + 1] = vh + vp
        return q

    def state(self, c):
        g = self.B_t @ np.asarray(c, float).ravel()
        q = self._oscillator(g)
        return ModalTimeField(self.tg, q[None, :], np.array([1]), self.T)

    def tangents(self, c, field=None):
        out = []
        for k in range(self.p):
            q = self._oscillator(self.B_t[:, k])
            out.append(ModalTimeField(self.tg, q[None, :], np.array([1]), self.T))
        return out

    # -- energy majorant: R = int_0^T ||r(.,t)|| dt -------------------------
    def _R(self, field, g_of_t):
        """r = u_tt - a^2 u_xx - g(t) sin(pi x); ||r(.,t)|| = |rho(t)|*||sin||."""
        xs = np.array([0.5])          # single mode: separate space out exactly
        one = np.ones_like(self.tq)
        qtt = field.dtt(np.full_like(self.tq, 0.5), self.tq) / math.sin(PI * 0.5)
        qxx = field.dxx(np.full_like(self.tq, 0.5), self.tq) / math.sin(PI * 0.5)
        rho = qtt - self.a ** 2 * qxx - g_of_t
        return float(np.dot(self.wtq, np.abs(rho))) * self.sin_l2

    def M_S(self, field, c):
        """Returns (mu0, mu1) = bounds on ||e(T)||, ||e_t(T)||."""
        g = self.Bq @ np.asarray(c, float).ravel()
        R = self._R(field, g)
        return (CF_1D * R / self.a, R)

    def M_V(self, tfield, c, field=None, mu=0.0, j=0):
        R = self._R(tfield, self.Bq[:, j])
        return (CF_1D * R / self.a, R)

    # -- Template B assembly ------------------------------------------------
    def assemble(self, field, tangents, c, muS, muV, reg_mask=None):
        mu0, mu1 = muS
        c = np.asarray(c, float).ravel()
        uT = field.u(self.x, np.full_like(self.x, self.T)) - self.ud
        vT = field.dt(self.x, np.full_like(self.x, self.T))
        sm, vm = l2_norm(uT, self.wx), l2_norm(vT, self.wx)
        g = np.empty(self.p)
        eg = np.empty(self.p)
        for k, tf in enumerate(tangents):
            wk = tf.u(self.x, np.full_like(self.x, self.T))
            wkt = tf.dt(self.x, np.full_like(self.x, self.T))
            nk, nkt = l2_norm(wk, self.wx), l2_norm(wkt, self.wx)
            m0, m1 = muV[k]
            g[k] = (l2_inner(uT, wk, self.wx) + l2_inner(vT, wkt, self.wx)
                    + self.alpha * c[k])
            eg[k] = (mu0 * nk + (sm + mu0) * m0) + (mu1 * nkt + (vm + mu1) * m1)
        eta_J = (sm + 0.5 * mu0) * mu0 + (vm + 0.5 * mu1) * mu1
        J = 0.5 * sm ** 2 + 0.5 * vm ** 2 + 0.5 * self.alpha * float(c @ c)
        return dict(J=float(J), g=g, eta_J=float(eta_J),
                    eta_g=float(np.sqrt(np.sum(eg ** 2))), eta_g_j=eg,
                    mu_S=mu0, mu_S1=mu1, mu_V=muV)

    def assemble_values(self, vals, tvals, c, muS, muV, reg_mask=None):
        """Template B from raw final-time values.

        vals  = (u(T) - u_d, u_t(T)) on this case's quadrature grid
        tvals = list of (w_k(T), w_k,t(T))
        """
        mu0, mu1 = muS
        c = np.asarray(c, float).ravel()
        uT, vT = vals
        sm, vm = l2_norm(uT, self.wx), l2_norm(vT, self.wx)
        g = np.empty(self.p)
        eg = np.empty(self.p)
        for k, (wk, wkt) in enumerate(tvals):
            nk, nkt = l2_norm(wk, self.wx), l2_norm(wkt, self.wx)
            m0, m1 = muV[k]
            g[k] = (l2_inner(uT, wk, self.wx) + l2_inner(vT, wkt, self.wx)
                    + self.alpha * c[k])
            eg[k] = (mu0 * nk + (sm + mu0) * m0) + (mu1 * nkt + (vm + mu1) * m1)
        eta_J = (sm + 0.5 * mu0) * mu0 + (vm + 0.5 * mu1) * mu1
        J = 0.5 * sm ** 2 + 0.5 * vm ** 2 + 0.5 * self.alpha * float(c @ c)
        return dict(J=float(J), g=g, eta_J=float(eta_J),
                    eta_g=float(np.sqrt(np.sum(eg ** 2))), eta_g_j=eg,
                    mu_S=mu0, mu_S1=mu1, mu_V=muV)

    def reduced(self, c):
        f = self.state(c)
        t = self.tangents(c, f)
        out = self.assemble(f, t, c, (0.0, 0.0), [(0.0, 0.0)] * self.p)
        return out["J"], out["g"]


# ================================================================== C5 Burgers
class C5Burgers1D(CaseBase):
    """-nu u'' + (u^2/2)' = z, nu = 0.2, z = sum_k c_k B_k(x), p = 16.

    J = 1/2||u-u_d||^2 + alpha/2|c|^2, u_d = 0.30 sin(pi x);
    equality sum_k c_k w_k = 0, power |c|^2 <= 3, box +-6.
    Conditional certificate with the verified fixed-point closure.
    """
    name, p = "case5_burgers_budget", 16
    alpha, obj_w = ALPHA, 0.5
    P_MAX = 3.0
    c0 = np.zeros(16)

    def __init__(self, nu=0.2, n_int=192, degree=5, alpha=ALPHA):
        self.alpha = float(alpha)          # set from the run's --alpha
        self.nu = nu
        self.space = SplineSpace(n_int=n_int, degree=degree, n_gauss=6)
        self.x, self._w = self.space.xq, self.space.wq
        self.Phi, self.Phi1, self.Phi2 = (self.space.Phi, self.space.Phi1,
                                          self.space.Phi2)
        self.bounds = [(-6.0, 6.0)] * self.p
        self.B = bspline_basis(self.x, self.p)
        self.wk = self.B.T @ self._w                     # int B_k dx
        self.ud = 0.30 * np.sin(PI * self.x)

    def constraints(self):
        w = self.wk
        return [{"type": "eq",
                 "fun": lambda z, w=w: np.array([float(z @ w)]),
                 "jac": lambda z, w=w: w[None, :].copy()},
                {"type": "ineq",
                 "fun": lambda z: np.array([self.P_MAX - float(z @ z)]),
                 "jac": lambda z: (-2.0 * np.asarray(z, float))[None, :]}]

    def _z(self, c):
        return self.B @ np.asarray(c, float).ravel()

    def _newton_matrix(self, u, ux):
        """nu K + <phi_j u' + u phi_j', phi_i>  (Newton and tangent operator)."""
        return (self.nu * self.space.K
                + self.Phi.T @ ((self._w)[:, None]
                                * (ux[:, None] * self.Phi + u[:, None] * self.Phi1)))

    def state(self, c, tol=1e-13, itmax=60):
        z = self._z(c)
        rhs = self.Phi.T @ (self._w * z)
        a = np.zeros(self.space.n)
        for _ in range(itmax):
            u = self.Phi @ a
            ux = self.Phi1 @ a
            F = self.nu * (self.space.K @ a) + self.Phi.T @ (self._w * u * ux) - rhs
            da = np.linalg.solve(self._newton_matrix(u, ux), -F)
            a += da
            if np.max(np.abs(da)) < tol:
                break
        return Spline1DField(self.space, a)

    def tangents(self, c, field):
        """-nu w'' + (u w)' = B_k, same linear operator as the Newton step."""
        u, ux = field.u(self.x), field.dx(self.x)
        A = self._newton_matrix(u, ux)
        lu = np.linalg.inv(A) if self.p > 6 else None
        out = []
        for k in range(self.p):
            rhs = self.Phi.T @ (self._w * self.B[:, k])
            a = lu @ rhs if lu is not None else np.linalg.solve(A, rhs)
            out.append(Spline1DField(self.space, a))
        return out

    # -- conditional certificate ------------------------------------------
    def _kappa(self, field, c):
        """Verified fixed point: returns (valid, kappa, d_minus, ||r||)."""
        u = field.u(self.x)
        r = self.nu * field.dxx(self.x) - u * field.dx(self.x) + self._z(c)
        nr = l2_norm(r, self._w)
        U = float(np.max(np.abs(u)))
        b = self.nu - U * CF_1D                       # kappa(d) = b - (CF/2) d
        disc = b ** 2 - CF_1D ** 2 * nr
        if b <= 0 or disc < 0:
            return False, 0.0, np.inf, nr
        d_minus = (b - math.sqrt(disc)) / CF_1D
        kappa = b - 0.5 * CF_1D * d_minus
        if kappa <= 0:
            return False, 0.0, np.inf, nr
        return True, kappa, d_minus, nr

    def valid(self, field, c):
        ok, kappa, d, nr = self._kappa(field, c)
        if not ok:
            return False
        U = float(np.max(np.abs(field.u(self.x))))
        return (self.nu - (U + d) * CF_1D) > 0        # kappa_lin > 0 (tangent)

    def M_S(self, field, c):
        ok, kappa, d, nr = self._kappa(field, c)
        if not ok:
            return np.inf
        return CF_1D ** 2 * nr / kappa

    def M_V(self, tfield, c, field=None, mu=0.0, j=0):
        ok, kappa, d, nr = self._kappa(field, c)
        if not ok:
            return np.inf
        u = field.u(self.x)
        U = float(np.max(np.abs(u)))
        kappa_lin = self.nu - (U + d) * CF_1D
        if kappa_lin <= 0:
            return np.inf
        w = tfield.u(self.x)
        rv = self.nu * tfield.dxx(self.x) - (u * tfield.dx(self.x) + field.dx(self.x) * w) \
            + self.B[:, j]
        W_inf = float(np.max(np.abs(w)))
        return CF_1D * (CF_1D * l2_norm(rv, self._w) + W_inf * mu) / kappa_lin

    def _misfit(self, field):
        return field.u(self.x) - self.ud

    def _tangent_vals(self, tfield):
        return tfield.u(self.x)

    def assemble(self, field, tangents, c, muS, muV, reg_mask=None):
        return super().assemble(field, tangents, c, muS, muV,
                                reg_mask=np.ones(self.p))


# ========================================================= C6 state constraint
class C6StateConstraint(CaseBase):
    """-u'' = z, z = sum_k c_k B_k(x), p = 10, with u <= u_max on S=[0.4,0.6].

    J = 1/2||u-u_d||^2 + alpha/2|c|^2, u_d = 0.15 sin(pi x), |c|^2 <= 64.
    Certified feasibility uses the sharp margin eps_inf = (1/2) C_F ||r||.
    """
    name, p = "case6_state_constraint", 10
    alpha, obj_w = ALPHA, 0.5
    U_MAX, S_LO, S_HI, P_MAX = 0.06, 0.4, 0.6, 64.0
    c0 = np.zeros(10)

    def __init__(self, nq=None, u_target=0.15, alpha=ALPHA):
        self.alpha = float(alpha)          # set from the run's --alpha
        nq = nq or bspline_knot_cells(self.p)
        self.x, self._w = gauss_legendre_01(nq, 6)
        self.bounds = [(-8.0, 8.0)] * self.p
        self.B = bspline_basis(self.x, self.p)
        self.kv = control_knots(self.p)
        self.ud = float(u_target) * np.sin(PI * self.x)
        self.xS = np.linspace(self.S_LO, self.S_HI, 41)
        self.BS = bspline_basis(self.xS, self.p)

    def _z(self, c):
        return self.B @ np.asarray(c, float).ravel()

    def state(self, c):
        """EXACT: u = Z2(1) x - Z2(x) with Z2 the 2nd antiderivative of z."""
        return LinearPoisson1DField(BSpline(self.kv, np.asarray(c, float).ravel(), 3))

    def tangents(self, c, field=None):
        return [LinearPoisson1DField(BSpline(self.kv, np.eye(self.p)[k], 3))
                for k in range(self.p)]

    def M_S(self, field, c):
        r = field.dxx(self.x) + self._z(c)
        return CF_1D ** 2 * l2_norm(r, self._w)

    def eps_inf(self, field, c):
        r = field.dxx(self.x) + self._z(c)
        return CINF * CF_1D * l2_norm(r, self._w)

    def M_V(self, tfield, c, field=None, mu=0.0, j=0):
        r = tfield.dxx(self.x) + self.B[:, j]
        return CF_1D ** 2 * l2_norm(r, self._w)

    def constraints(self, field_fn=None, margin=0.0):
        """State constraint (tightened by `margin`) plus the power budget."""
        def state_con(z):
            f = self.state(z)
            return self.U_MAX - f.u(self.xS) - margin

        return [{"type": "ineq", "fun": state_con},
                {"type": "ineq",
                 "fun": lambda z: np.array([self.P_MAX - float(z @ z)]),
                 "jac": lambda z: (-2.0 * np.asarray(z, float))[None, :]}]

    def _misfit(self, field):
        return field.u(self.x) - self.ud

    def _tangent_vals(self, tfield):
        return tfield.u(self.x)

    def assemble(self, field, tangents, c, muS, muV, reg_mask=None):
        return super().assemble(field, tangents, c, muS, muV,
                                reg_mask=np.ones(self.p))


ALL_CASES = {
    "case1": C1Poisson2D,
    "case2": C2Heat1D,
    "case3": C3Semilinear1D,
    "case4": C4Wave1D,
    "case5": C5Burgers1D,
    "case6": C6StateConstraint,
}
