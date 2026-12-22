"""Quintic-B-spline trial spaces with exact homogeneous Dirichlet data.

Why splines and not only a sine basis: the strong residual of a candidate is a
*second-derivative* quantity.  A sine series has v'' = 0 on the boundary, so
whenever the load does not vanish there (e.g. B-spline controls) the
truncated spectral solution has an O(1) second-derivative mismatch at the
boundary, and its majorant stalls no matter how many modes are used.  A spline space has no such constraint: it is H^1_0 by dropping the two
end functions, its second derivative is a genuine L^2 function, and it
converges in H^2 at the full order of the space.

These spaces are the conforming reconstructions of the solver outputs: the
solutions of the spline-based solvers in solvers/cases.py live in them, and
the case majorants are evaluated on them directly.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import eigh

from .basis import gauss_legendre_01


class SplineSpace:
    """Open-uniform B-splines of given degree on [0,1], zero at both ends.

    The first and last basis functions are the only ones with nonzero value at
    x = 0 resp. x = 1, so dropping them realizes H^1_0 exactly.
    """

    def __init__(self, n_int: int = 48, degree: int = 5, n_gauss: int = 6):
        self.degree = degree
        self.n_int = n_int
        kv = np.concatenate([np.zeros(degree),
                             np.linspace(0.0, 1.0, n_int + 1),
                             np.ones(degree)])
        self.kv = kv
        n_all = len(kv) - degree - 1
        self.n_all = n_all
        self.dof = np.arange(1, n_all - 1)          # interior functions
        self.n = len(self.dof)
        self._B = BSpline(kv, np.eye(n_all), degree, extrapolate=False)
        self._B1 = self._B.derivative(1)
        self._B2 = self._B.derivative(2)
        # quadrature aligned with the knot spans (exact for the polynomials)
        x, w = gauss_legendre_01(max(n_int, 32), n_gauss)
        self.xq, self.wq = x, w
        self.Phi = self.eval(x, 0)
        self.Phi1 = self.eval(x, 1)
        self.Phi2 = self.eval(x, 2)
        self.M = self.Phi.T @ (self.wq[:, None] * self.Phi)
        self.K = self.Phi1.T @ (self.wq[:, None] * self.Phi1)

    def eval(self, x, nu: int = 0) -> np.ndarray:
        x = np.clip(np.asarray(x, float).ravel(), 0.0, 1.0)
        B = (self._B, self._B1, self._B2)[nu]
        V = np.nan_to_num(B(x))
        return V[:, self.dof]

    # -- generalized eigenbasis (for the tensor-product 2-D solver) --------
    def eig(self):
        if not hasattr(self, "_eig"):
            lam, V = eigh(self.K, self.M)
            self._eig = (lam, V)
        return self._eig


class Spline1DField:
    """u(x) = sum_i a_i phi_i(x), phi_i the interior B-splines: u in H^1_0."""

    __slots__ = ("space", "a")

    def __init__(self, space: SplineSpace, a: np.ndarray):
        self.space = space
        self.a = np.asarray(a, float)

    def u(self, x):
        return self.space.eval(x, 0) @ self.a

    def dx(self, x):
        return self.space.eval(x, 1) @ self.a

    def dxx(self, x):
        return self.space.eval(x, 2) @ self.a


class LinearPoisson1DField:
    """Exact solution of -u'' = z for a spline load z, u(0)=u(1)=0.

    With Z2 the second antiderivative of z, u(x) = Z2(1) x - Z2(x) satisfies
    u'' = -z pointwise and both boundary conditions, so its strong residual is
    zero up to round-off: the sharpest possible anchor for a linear 1-D case.
    """

    def __init__(self, z_spline: BSpline):
        self.z = z_spline
        self.Z1 = z_spline.antiderivative(1)
        self.Z2 = z_spline.antiderivative(2)
        self.slope = float(self.Z2(1.0) - self.Z2(0.0))
        self.shift = float(self.Z2(0.0))

    def u(self, x):
        x = np.asarray(x, float).ravel()
        return self.slope * x - (self.Z2(x) - self.shift)

    def dx(self, x):
        x = np.asarray(x, float).ravel()
        return self.slope - self.Z1(x)

    def dxx(self, x):
        return -self.z(np.asarray(x, float).ravel())


class TensorSpline2DField:
    """u(x,y) = sum_ij A_ij phi_i(x) phi_j(y) on (0,1)^2, zero on the boundary."""

    __slots__ = ("space", "A")

    def __init__(self, space: SplineSpace, A: np.ndarray):
        self.space = space
        self.A = np.asarray(A, float)

    def _eval_grid(self, x1d, nu_x=0, nu_y=0):
        Px = self.space.eval(x1d, nu_x)
        Py = self.space.eval(x1d, nu_y)
        return Px @ self.A @ Py.T

    def u_grid(self, x1d):
        return self._eval_grid(x1d, 0, 0)

    def lap_grid(self, x1d):
        return self._eval_grid(x1d, 2, 0) + self._eval_grid(x1d, 0, 2)

    # scattered evaluation (slower; used only for diagnostics)
    def u(self, x, y):
        Px = self.space.eval(x, 0)
        Py = self.space.eval(y, 0)
        return np.einsum("pi,ij,pj->p", Px, self.A, Py)

    def lap(self, x, y):
        Px, Px2 = self.space.eval(x, 0), self.space.eval(x, 2)
        Py, Py2 = self.space.eval(y, 0), self.space.eval(y, 2)
        return (np.einsum("pi,ij,pj->p", Px2, self.A, Py)
                + np.einsum("pi,ij,pj->p", Px, self.A, Py2))


def poisson2d_tensor(space: SplineSpace, F: np.ndarray) -> TensorSpline2DField:
    """Solve K A M + M A K = F by fast diagonalization (separable Laplacian)."""
    lam, V = space.eig()
    Ft = V.T @ F @ V
    At = Ft / (lam[:, None] + lam[None, :])
    return TensorSpline2DField(space, V @ At @ V.T)


def rhs_2d(space: SplineSpace, f_grid: np.ndarray) -> np.ndarray:
    """F_kl = int int f phi_k(x) phi_l(y), f given on the space's quad grid."""
    W = space.wq
    return space.Phi.T @ (W[:, None] * f_grid * W[None, :]) @ space.Phi
