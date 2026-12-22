#!/usr/bin/env python3
"""Reference solver for the p-sweep case C2p (heat equation, p sine modes).

New file; nothing in solvers/ is modified.  `run_psweep.py` registers the
class below in the hybrid layer's registries at run time under the key
"c2p", so the anchor machinery (AnchorStore, probes, resolution ladder)
works exactly as for case 2.

The problem generalizes solvers/cases.py::C2Heat1D from 2 to p modes:

    u_t - D u_xx = sum_{k=1..p} c_k sin(k pi x)   on Q = (0,1)^2,
    u = 0 on the lateral boundary, u(.,0) = 0,
    J(c) = ||u(c) - u_target||^2_{L2(Q)},  u_target = u(A*),
    A*_k = 5/k  (so p = 2 is close to the published C2 target (5, 2)).

The modal solution is exact per mode, so the "solver" is exact up to
quadrature, as for C2.  The reference optimum is A* itself (pure tracking,
no regularization), so no reference_optima entry is needed: the case module
reports the distance to A* directly in its validation block.
"""
from __future__ import annotations

import numpy as np

from solvers.basis import PI, ModalTimeField, gauss_legendre_01, l2_norm
from solvers.cases import CF_1D, CaseBase


def a_target(p: int) -> np.ndarray:
    """The exact optimum of the p-mode tracking problem: A*_k = 5/k."""
    return 5.0 / np.arange(1, int(p) + 1, dtype=float)


class C2Heat1DP(CaseBase):
    """C2 with p sine modes; identical structure to C2Heat1D otherwise."""

    name = "c2p_heat1d"

    def __init__(self, D=0.1, T=1.0, nq=120, nt=1201, p=16):
        self.p = int(p)
        self.D, self.T = float(D), float(T)
        self.A_TARGET = a_target(self.p)
        self.bounds = [(-1.0, 7.0)] * self.p
        self.c0 = np.ones(self.p)
        x, wx = gauss_legendre_01(nq, 4)
        t, wt = gauss_legendre_01(nq, 4)
        X, Tt = np.meshgrid(x, t * self.T, indexing="ij")
        self.X, self.Tt = X.ravel(), Tt.ravel()
        self._w = np.outer(wx, wt * self.T).ravel()
        self.tg = np.linspace(0.0, self.T, nt)
        self.modes = np.arange(1, self.p + 1)
        self.lam = self.D * (self.modes * PI) ** 2
        self.target = self._modal(self.A_TARGET).u(self.X, self.Tt)

    def _modal(self, A):
        A = np.asarray(A, float).ravel()
        Q = np.stack([A[i] * (1 - np.exp(-self.lam[i] * self.tg)) / self.lam[i]
                      for i in range(self.p)])
        return ModalTimeField(self.tg, Q, self.modes, self.T)

    def state(self, c):
        return self._modal(c)

    def tangents(self, c, field=None):
        out = []
        for i in range(self.p):
            e = np.zeros(self.p)
            e[i] = 1.0
            out.append(self._modal(e))
        return out

    def _load(self, c):
        c = np.asarray(c, float).ravel()
        return sum(c[i] * np.sin(self.modes[i] * PI * self.X)
                   for i in range(self.p))

    def M_S(self, field, c):
        r = (self._load(c) - field.dt(self.X, self.Tt)
             + self.D * field.dxx(self.X, self.Tt))
        return CF_1D ** 2 / self.D * l2_norm(r, self._w)

    def M_V(self, tfield, c, field=None, mu=0.0, j=0):
        load = np.sin(self.modes[j] * PI * self.X)
        r = (load - tfield.dt(self.X, self.Tt)
             + self.D * tfield.dxx(self.X, self.Tt))
        return CF_1D ** 2 / self.D * l2_norm(r, self._w)

    def _misfit(self, field):
        return field.u(self.X, self.Tt) - self.target

    def _tangent_vals(self, tfield):
        return tfield.u(self.X, self.Tt)
