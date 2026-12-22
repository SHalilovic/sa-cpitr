"""Surrogate probes: evaluate the PINN on the REFERENCE SOLVER's grid.

The anchored certificate needs exactly two things from the surrogate that its
own certificate does not provide:

  * the state values s_theta(c) on the solver's quadrature grid, to form the
    computable difference norm ||u_h - s_theta(c)||_X;
  * the tangent values w_theta,j(c) on the same grid, for the tangent branch.

No residuals, no second derivatives: the majorants are evaluated at the ANCHOR
(pure numpy, `solvers/`), never at the network.  That keeps this module -- the
only torch-dependent, case-specific glue in the hybrid layer -- small.

Each probe has the signature probe(pinn_case, net, c, sol), where `sol` is the
reference solver (solvers.cases) that defines the grid, and returns a dict with
`u` and `W` (list of p arrays) for the tracking cases, or `uT/utT/WT/WtT` for
the terminal-tracking wave case.  Used by HybridCase in sa_cpitr/hybrid_cert.py.
"""
from __future__ import annotations

import numpy as np
import torch

from cpitr_core import dgrad


def _dev_dtype(net):
    q = next(net.parameters())
    return q.device, q.dtype


def _col(a, device, dtype):
    return torch.tensor(np.asarray(a, float).reshape(-1, 1), device=device,
                        dtype=dtype)


def _ctrl(c, n, device, dtype, requires_grad=True):
    c = np.asarray(c, float).ravel()
    t = torch.tensor(np.tile(c, (n, 1)), device=device, dtype=dtype)
    t.requires_grad_(requires_grad)
    return t


def _np(t):
    return t.detach().cpu().numpy().ravel()


# -------------------------------------------------------------------- case 1
def probe_2d(pinn_case, net, c, sol):
    """2-D Poisson case: net(xy, theta) on the solver's tensor grid."""
    device, dtype = _dev_dtype(net)
    X = np.asarray(sol.X, float)
    Y = np.asarray(sol.Y, float)
    xy = torch.tensor(np.stack([X, Y], 1), device=device, dtype=dtype)
    n = xy.shape[0]
    ct = _ctrl(c, n, device, dtype)
    u = net(xy, ct)
    W = dgrad(u, ct, create_graph=False)
    return dict(u=_np(u), W=[_np(W[:, j]) for j in range(W.shape[1])])


# -------------------------------------------------------------------- case 2
def probe_heat(pinn_case, net, c, sol):
    """Heat case: net(xt, theta) on the solver's space-time grid."""
    device, dtype = _dev_dtype(net)
    xt = torch.tensor(np.stack([np.asarray(sol.X, float),
                                np.asarray(sol.Tt, float)], 1),
                      device=device, dtype=dtype)
    ct = _ctrl(c, xt.shape[0], device, dtype)
    u = net(xt, ct)
    W = dgrad(u, ct, create_graph=False)
    return dict(u=_np(u), W=[_np(W[:, j]) for j in range(W.shape[1])])


# ------------------------------------------------------------ cases 3, 5, 6
def probe_1d(pinn_case, net, c, sol):
    """1-D elliptic cases: net(x, theta) on the solver's quadrature nodes."""
    device, dtype = _dev_dtype(net)
    x = _col(sol.x, device, dtype)
    ct = _ctrl(c, x.shape[0], device, dtype)
    u = net(x, ct)
    W = dgrad(u, ct, create_graph=False)
    return dict(u=_np(u), W=[_np(W[:, j]) for j in range(W.shape[1])])


# -------------------------------------------------------------------- case 4
def probe_wave(pinn_case, net, c, sol):
    """Terminal-tracking case: values and time derivatives at t = T."""
    device, dtype = _dev_dtype(net)
    xs = np.asarray(sol.x, float)
    xt = torch.tensor(np.stack([xs, np.full_like(xs, sol.T)], 1),
                      device=device, dtype=dtype)
    xt.requires_grad_(True)
    ct = _ctrl(c, xt.shape[0], device, dtype)
    u = net(xt, ct)
    ut = dgrad(u, xt)[:, 1:2]
    W = dgrad(u, ct, create_graph=True)
    Wt = dgrad(ut, ct, create_graph=False)
    p = W.shape[1]
    return dict(uT=_np(u), utT=_np(ut),
                WT=[_np(W[:, j]) for j in range(p)],
                WtT=[_np(Wt[:, j]) for j in range(p)])


PROBES = {"case1": probe_2d, "case2": probe_heat, "case3": probe_1d,
          "case4": probe_wave, "case5": probe_1d, "case6": probe_1d}


def get_probe(case_key: str):
    return PROBES[case_key]


def reg_mask_for(case_key: str, p: int):
    """Which control components carry the alpha/2 |c|^2 regularization.

    Every case regularizes all components or none, so no mask is needed.
    """
    return None
