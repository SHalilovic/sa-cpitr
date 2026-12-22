"""Quadrature, sine (spectral) fields and cubic B-splines.

The spectral fields defined here are *conforming reconstructions*: they
satisfy the essential boundary/initial conditions exactly and are
C-infinity, so the strong residual is defined pointwise and the case
majorants (solvers/cases.py) can be evaluated on them directly.  Nothing in
this module knows whether a field came from a solver, a network, or thin air
-- that is the whole point (fidelity-agnosticism).

CPU only: numpy/scipy.  Problem sizes here are tiny (<= 1e4 DOF).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import make_interp_spline

PI = np.pi

# ----------------------------------------------------------------- quadrature


def gauss_legendre_01(n_cell: int = 200, n_node: int = 5):
    """Composite Gauss-Legendre nodes/weights on (0,1).

    Composite (rather than a single high-order rule) so that piecewise
    polynomials -- B-spline loads -- are integrated to machine precision when
    the cell boundaries resolve the knots, which they do for the knot vectors
    used here.
    """
    xg, wg = np.polynomial.legendre.leggauss(n_node)
    edges = np.linspace(0.0, 1.0, n_cell + 1)
    h = edges[1] - edges[0]
    mid = 0.5 * (edges[:-1] + edges[1:])
    x = (mid[:, None] + 0.5 * h * xg[None, :]).ravel()
    w = np.tile(0.5 * h * wg, n_cell)
    return x, w


def tensor_quad_2d(n_cell: int = 120, n_node: int = 4):
    """Tensor composite GL rule on (0,1)^2 -> (X, Y, W) flattened."""
    x, w = gauss_legendre_01(n_cell, n_node)
    X, Y = np.meshgrid(x, x, indexing="ij")
    W = np.outer(w, w)
    return X.ravel(), Y.ravel(), W.ravel()


def l2_norm(vals: np.ndarray, w: np.ndarray) -> float:
    """||v||_{L2} via the supplied quadrature weights."""
    return float(np.sqrt(np.maximum(np.dot(w, vals.ravel() ** 2), 0.0)))


def l2_inner(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    return float(np.dot(w, a.ravel() * b.ravel()))


# ------------------------------------------------------------- 1-D sine field


class SineField1D:
    """u(x) = sum_{k=1..N} a_k sin(k pi x) on (0,1).

    Exactly zero at x in {0,1}; C-infinity; all derivatives analytic.
    """

    __slots__ = ("a", "k")

    def __init__(self, a: np.ndarray):
        self.a = np.asarray(a, float)
        self.k = np.arange(1, len(self.a) + 1)

    # -- evaluation -------------------------------------------------------
    def _S(self, x):
        return np.sin(np.outer(np.asarray(x, float).ravel(), self.k * PI))

    def _C(self, x):
        return np.cos(np.outer(np.asarray(x, float).ravel(), self.k * PI))

    def u(self, x):
        return self._S(x) @ self.a

    def dx(self, x):
        return self._C(x) @ (self.a * self.k * PI)

    def dxx(self, x):
        return -(self._S(x) @ (self.a * (self.k * PI) ** 2))

    # -- convenience ------------------------------------------------------
    def linf(self, x):
        return float(np.max(np.abs(self.u(x))))

    def __add__(self, other):
        n = max(len(self.a), len(other.a))
        a = np.zeros(n)
        a[: len(self.a)] += self.a
        a[: len(other.a)] += other.a
        return SineField1D(a)

    def scaled(self, s: float):
        return SineField1D(self.a * s)


def sine_coeffs_1d(f_vals: np.ndarray, x: np.ndarray, w: np.ndarray, N: int):
    """b_k = 2 int_0^1 f(x) sin(k pi x) dx, k = 1..N."""
    S = np.sin(np.outer(x, np.arange(1, N + 1) * PI))
    return 2.0 * (S.T @ (w * f_vals))


def project_sine_1d(f_vals, x, w, N) -> SineField1D:
    return SineField1D(sine_coeffs_1d(f_vals, x, w, N))


# ------------------------------------------------------------- 2-D sine field


class SineField2D:
    """u(x,y) = sum_{m,n} A_{mn} sin(m pi x) sin(n pi y) on (0,1)^2."""

    __slots__ = ("A", "M", "N")

    def __init__(self, A: np.ndarray):
        self.A = np.asarray(A, float)
        self.M, self.N = self.A.shape

    def _bases(self, x, y):
        Sx = np.sin(np.outer(np.asarray(x).ravel(), np.arange(1, self.M + 1) * PI))
        Sy = np.sin(np.outer(np.asarray(y).ravel(), np.arange(1, self.N + 1) * PI))
        return Sx, Sy

    def u(self, x, y):
        Sx, Sy = self._bases(x, y)
        return np.einsum("pm,mn,pn->p", Sx, self.A, Sy)

    def lap(self, x, y):
        m = np.arange(1, self.M + 1) * PI
        n = np.arange(1, self.N + 1) * PI
        L = -(m[:, None] ** 2 + n[None, :] ** 2) * self.A
        Sx, Sy = self._bases(x, y)
        return np.einsum("pm,mn,pn->p", Sx, L, Sy)


def sine_coeffs_2d(f_vals, X, Y, W, M, N):
    """A_{mn} = 4 int int f sin(m pi x) sin(n pi y)."""
    Sx = np.sin(np.outer(X, np.arange(1, M + 1) * PI))
    Sy = np.sin(np.outer(Y, np.arange(1, N + 1) * PI))
    fw = W * f_vals
    return 4.0 * np.einsum("pm,p,pn->mn", Sx, fw, Sy)


# ------------------------------------------------------------- separable time


class ModalTimeField:
    """u(x,t) = sum_k q_k(t) sin(k pi x) on (0,1) x (0,T).

    q_k are quintic splines through accurate values on a fine time grid, so
    q, q', q'' are all available and smooth.  Zero lateral BCs are exact;
    initial conditions are exact iff the q_k satisfy them (they do, by
    construction of the solvers).
    """

    def __init__(self, t_grid: np.ndarray, Q: np.ndarray, modes: np.ndarray, T: float):
        self.T = float(T)
        self.modes = np.asarray(modes, int)          # e.g. [1] or [1,2]
        self.t = np.asarray(t_grid, float)
        self.Q = np.asarray(Q, float)                # (n_modes, n_t)
        k = 5 if len(self.t) > 6 else 3
        self.spl = [make_interp_spline(self.t, self.Q[i], k=k)
                    for i in range(self.Q.shape[0])]
        self.dspl = [s.derivative(1) for s in self.spl]
        self.ddspl = [s.derivative(2) for s in self.spl]

    def _sx(self, x):
        return np.sin(np.outer(np.asarray(x).ravel(), self.modes * PI))

    def _stack(self, splines, t):
        return np.stack([s(np.asarray(t).ravel()) for s in splines], axis=1)

    def u(self, x, t):
        return np.einsum("pm,pm->p", self._sx(x), self._stack(self.spl, t))

    def dt(self, x, t):
        return np.einsum("pm,pm->p", self._sx(x), self._stack(self.dspl, t))

    def dtt(self, x, t):
        return np.einsum("pm,pm->p", self._sx(x), self._stack(self.ddspl, t))

    def dxx(self, x, t):
        w = -(self.modes * PI) ** 2
        return np.einsum("pm,pm,m->p", self._sx(x), self._stack(self.spl, t), w)

    # slice at fixed time (returns a 1-D sine field)
    def slice_field(self, t: float) -> SineField1D:
        a = np.zeros(int(self.modes.max()))
        for i, m in enumerate(self.modes):
            a[m - 1] = float(self.spl[i](t))
        return SineField1D(a)

    def slice_dt_field(self, t: float) -> SineField1D:
        a = np.zeros(int(self.modes.max()))
        for i, m in enumerate(self.modes):
            a[m - 1] = float(self.dspl[i](t))
        return SineField1D(a)


# ----------------------------------------------------------------- B-splines


def bspline_basis(t: np.ndarray, p: int, degree: int = 3) -> np.ndarray:
    """Open-uniform cubic B-spline basis on [0,1] (Cox-de Boor).

    Numpy port of the B-spline basis used by the PINN case scripts, kept
    bit-comparable so that control coefficients mean the same thing in both.
    """
    t = np.clip(np.asarray(t, float).ravel(), 0.0, 1.0 - 1e-12)
    n_knots = p + degree + 1
    kv = np.concatenate([np.zeros(degree),
                         np.linspace(0, 1, n_knots - 2 * degree),
                         np.ones(degree)])
    N = [((t >= kv[i]) & (t < kv[i + 1])).astype(float) for i in range(len(kv) - 1)]
    for d in range(1, degree + 1):
        Nn = []
        for i in range(len(N) - 1):
            d1 = kv[i + d] - kv[i]
            d2 = kv[i + d + 1] - kv[i + 1]
            a = ((t - kv[i]) / d1) * N[i] if d1 > 0 else np.zeros_like(t)
            b = ((kv[i + d + 1] - t) / d2) * N[i + 1] if d2 > 0 else np.zeros_like(t)
            Nn.append(a + b)
        N = Nn
    return np.stack(N[:p], axis=1)


def bspline_knot_cells(p: int, degree: int = 3, per_span: int = 8) -> int:
    """A composite-quadrature cell count that resolves the B-spline knots."""
    n_span = p + degree + 1 - 2 * degree - 1
    return max(64, per_span * max(n_span, 1))
