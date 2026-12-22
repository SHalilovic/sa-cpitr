"""Anchors and anchored majorants.

An anchor is a solver output *together with its own certified majorants*,
computed with the same functionals used for the surrogate.  No step of this
module assumes the solver is exact.

The anchored certificate needs one quantity that only the surrogate can
supply -- the computable difference norm ||u_h - s_theta(c)||_X -- so the
combination functions here take it as a callback.  That keeps this package
free of any deep-learning dependency (pure numpy/scipy).  The SA-CPITR layer
creates anchors with `make_anchor` and evaluates the difference norms on the
solver grid in sa_cpitr/hybrid_cert.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field as _field
from typing import Callable, List, Optional, Sequence

import numpy as np


@dataclass
class Anchor:
    """Solver output at c_a with its certified majorants."""
    c_a: np.ndarray
    state: object                     # conforming state candidate u_h
    tangents: Optional[List[object]]  # conforming tangents w_{h,j} (None: state-only)
    delta_a: float                    # M_S(u_h; c_a)
    delta_a_j: Optional[np.ndarray]   # M_V(w_{h,j}; c_a, ...)
    role: str = "R2"                  # R1 (state only) | R2 | R3
    valid: bool = True
    meta: dict = _field(default_factory=dict)


def make_anchor(case, c, role: str = "R2") -> Anchor:
    """Solve at c and certify the solver output with the case majorants."""
    c = np.asarray(c, float).ravel()
    u_h = case.state(c)
    valid = case.valid(u_h, c) if hasattr(case, "valid") else True
    delta = case.M_S(u_h, c)
    if role == "R1":
        return Anchor(c, u_h, None, delta, None, role=role, valid=valid)
    w_h = case.tangents(c, u_h)
    mu_arg = delta[0] if isinstance(delta, tuple) else delta
    d_j = [case.M_V(w_h[j], c, u_h, mu_arg, j) for j in range(case.p)]
    d_j = np.array(d_j, dtype=object) if isinstance(d_j[0], tuple) else np.asarray(d_j, float)
    return Anchor(c, u_h, w_h, delta, d_j, role=role, valid=valid)


def anchored_mu_S(case, c, mu_surrogate: float,
                  anchors: Sequence[Anchor],
                  diff_norm: Callable[[object], float]) -> float:
    """min{ M_S(s_theta(c);c),  min_a [ M_S(u_h;c) + ||u_h - s_theta(c)||_X ] }.

    `diff_norm(anchor.state)` must return the computable difference norm at the
    query control c.  Note M_S(u_h; c) is evaluated at the QUERY control, not at
    the anchor's own control -- that is what makes anchors reusable.
    """
    best = float(mu_surrogate)
    for a in anchors:
        if not a.valid:
            continue
        branch = float(case.M_S(a.state, c)) + float(diff_norm(a.state))
        best = min(best, branch)
    return best


def anchored_mu_V(case, c, mu_V_surrogate: np.ndarray, mu_S_anchored: float,
                  anchors: Sequence[Anchor],
                  diff_norm_tangent: Callable[[object, int], float]) -> np.ndarray:
    """Componentwise anchored tangent majorants (minimum over the anchors)."""
    out = np.asarray(mu_V_surrogate, float).copy()
    for a in anchors:
        if not a.valid or a.tangents is None:
            continue
        mu_here = case.M_S(a.state, c)
        mu_arg = mu_here[0] if isinstance(mu_here, tuple) else mu_here
        for j in range(case.p):
            branch = float(case.M_V(a.tangents[j], c, a.state, mu_arg, j)) \
                + float(diff_norm_tangent(a.tangents[j], j))
            out[j] = min(out[j], branch)
    return out


def anchored_gradient(case, anchor: Anchor):
    """Anchored gradient g_a and its certificate eta_g^h.

    The assembly theorem is applied to the SOLVER pair with the solver's own
    majorants -- fidelity-agnosticism in action.
    """
    if anchor.tangents is None:
        raise ValueError("gradient anchoring needs tangents (role R2/R3)")
    out = case.assemble(anchor.state, anchor.tangents, anchor.c_a,
                        anchor.delta_a, anchor.delta_a_j)
    return out["g"], out["eta_g"], out


def anchor_growth(case, anchor: Anchor, c) -> float:
    """M_S(u_h; c) - delta_a: the realized anchor degradation (diagnostic).

    The control-shift bound of the theory bounds this by varsigma(||c - c_a||);
    the algorithm never needs that bound because it re-evaluates the left-hand
    side directly.
    """
    m = case.M_S(anchor.state, c)
    m = m[0] if isinstance(m, tuple) else m
    d = anchor.delta_a[0] if isinstance(anchor.delta_a, tuple) else anchor.delta_a
    return float(m - d)
