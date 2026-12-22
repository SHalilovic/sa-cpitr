#!/usr/bin/env python3
"""C5: a priori bound on the load and the resulting coercivity margin.

On the feasible set of C5 (cubic B-spline load z = sum_k c_k B_k with
int_0^1 z = 0 and |c|^2 <= P_max = 3) the load norm is bounded by

    max ||z(c)||_{L2}  =  sqrt( P_max * lambda_max(Q G Q) ),

with G the Gram matrix of the 16 B-splines and Q the projection onto the
mean-zero coefficients.  The steady Burgers state exists, is unique and
uniformly coercive when ||z|| < z_crit = 2 nu^2 / C_F^2 (nu = 0.2, Friedrichs
constant C_F = 1/pi), with margin kappa >= nu (1 - ||z|| / z_crit).  The paper
states the rounded-up bound ||z(c)|| <= 0.47 < z_crit = 0.79 and
kappa_lin >= 0.08 on all of the feasible set; this script computes both.

    python analysis/c5_load_bound.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from solvers.basis import bspline_basis  # noqa: E402


def main(n=200000, p=16, power_max=3.0, nu=0.2):
    x = (np.arange(n) + 0.5) / n                   # midpoint rule, fine enough for Gram entries
    B = bspline_basis(x, p)
    G = B.T @ B / n                                # Gram matrix of the basis
    w = B.mean(0)                                  # int_0^1 B_k
    Q = np.eye(p) - np.outer(w, w) / (w @ w)       # projection onto int z = 0
    z_max = np.sqrt(power_max * np.linalg.eigvalsh(Q @ G @ Q).max())
    CF = 1.0 / np.pi
    z_crit = 2.0 * nu ** 2 / CF ** 2
    print(f"max ||z(c)|| on the feasible set : {z_max:.4f}  (paper: <= 0.47)")
    print(f"z_crit = 2 nu^2 / C_F^2           : {z_crit:.4f}  (paper: 0.79)")
    print(f"coercivity margin nu(1 - 0.47/z_crit) : {nu * (1 - 0.47 / z_crit):.4f}  (paper: >= 0.08)")


if __name__ == "__main__":
    main()
