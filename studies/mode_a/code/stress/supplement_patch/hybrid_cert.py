"""Anchors, anchored certificates and the mode-A model for SA-CPITR.

This module is where a solve becomes certified information.  Three objects:

  AnchorStore   holds anchors (solver output + its own majorants), performs the
                solves, escalates the mesh under the gain discipline, and
                combines anchor and surrogate certificates.
  HybridCase    wraps a PINN case (src/caseN_*.py) so that `certify()` returns
                the SHARPENED certificate, and implements the mode-A
                first-order correction.
  hybrid_certificate()  the combination rule itself, exposed for unit tests.

The combination rule.  The surrogate certificate bounds the error of the
surrogate objective/gradient *as the optimizer computes them* (call them
J_theta, g_theta, evaluated on the surrogate's own quadrature grid).  The
anchored certificate is assembled on the SOLVER's quadrature grid from the
surrogate values probed there, giving (J_S, g_S, eta_J^S, eta_g^S).  Both are
valid bounds, but for different vectors, so the anchored one is transferred to
the optimizer's quantities with the computable grid discrepancy:

    |J_theta - Jhat|      <= eta_J^S + |J_theta - J_S|
    ||g_theta - grad J||  <= eta_g^S + ||g_theta - g_S||

and the reported certificate is the minimum of the surrogate's own bound and
the transferred anchored bound.  The minimum of two valid upper bounds is a
valid upper bound, and it is never worse than the surrogate alone -- the
dominance property that makes anchoring safe to switch on.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from solvers.anchors import Anchor, make_anchor
from solvers.basis import l2_norm

# case-name prefix -> key of the reference solver in solvers.cases.ALL_CASES
CASE_KEY = {"case1": "case1", "case2": "case2", "case3": "case3",
            "case4": "case4", "case5": "case5", "case6": "case6"}

# solver mesh ladder used by terminal certification (R3) and gate escalation;
# it is finite, so only finitely many refinements can occur
RESOLUTION_LADDER = {
    "case1": [dict(nq=100, nmode=8), dict(nq=160, nmode=12)],
    "case2": [dict(nq=120), dict(nq=180)],
    "case3": [dict(N=48), dict(N=96), dict(N=160)],
    "case4": [dict(nt=4001), dict(nt=12001), dict(nt=32001)],
    "case5": [dict(n_int=192), dict(n_int=320), dict(n_int=512)],
    "case6": [dict(), dict()],
}


# CLI flag -> reference-solver constructor argument.  Anything a case script
# exposes that ALTERS THE PDE or the objective must be forwarded, or the
# anchor would certify a different problem than the surrogate is solving.
SOLVER_ARG_MAP = {
    "case2": {"diff": "D"},
    # --alpha is forwarded for every case whose objective carries the
    # alpha/2|c|^2 term; the case scripts set it per case via set_defaults
    # (1e-3 for cases 4 and 5, 1e-4 for case 6), and the reference solver must
    # use the same value to certify the same reduced objective.  Cases 1 and 2
    # have no regularization term and must NOT receive one.
    "case3": {"alpha": "alpha"},
    "case4": {"wave_c": "a_speed", "T": "T", "alpha": "alpha"},
    "case5": {"nu": "nu", "alpha": "alpha"},
    "case6": {"u_target": "u_target", "alpha": "alpha"},
}


def solver_kwargs_from_args(case_key: str, args) -> dict:
    """Physical constants for the reference solver, read off the run's args."""
    out = {}
    for flag, kw in SOLVER_ARG_MAP.get(case_key, {}).items():
        if hasattr(args, flag) and getattr(args, flag) is not None:
            v = getattr(args, flag)
            out[kw] = int(v) if kw == "n_act" else float(v)
    return out


def case_key_of(case_name: str) -> str:
    """Reference-solver key ('case1'..'case6') for a PINN case name."""
    for k in CASE_KEY:
        if case_name.startswith(k):
            return k
    raise KeyError(f"no reference solver registered for case '{case_name}'")


# --------------------------------------------------------------------- store
class AnchorStore:
    """Owns the reference solver, the anchors, and the solve budget."""

    def __init__(self, case_key: str, ledger, gain, level: int = 0,
                 verbose: bool = True, case_kwargs: Optional[dict] = None):
        from solvers.cases import ALL_CASES
        self.case_key = case_key
        self.ledger = ledger
        self.gain = gain
        self.level = int(level)
        self.verbose = verbose
        # physical constants taken from the run's CLI (--nu, --diff, ...) so
        # the reference solver cannot silently model a different problem
        self.case_kwargs = dict(case_kwargs or {})
        self._ladder = RESOLUTION_LADDER[case_key]
        self.sol = ALL_CASES[case_key](**self._ladder[self.level],
                                       **self.case_kwargs)
        self.anchors: List[Anchor] = []
        self._vals_cache: Dict[int, dict] = {}

    # -- resolution ------------------------------------------------------
    def can_escalate(self) -> bool:
        return self.level + 1 < len(self._ladder)

    def escalate(self) -> bool:
        """Move one rung up the mesh ladder (drops cached evaluations)."""
        if not self.can_escalate():
            return False
        from solvers.cases import ALL_CASES
        self.level += 1
        self.sol = ALL_CASES[self.case_key](**self._ladder[self.level],
                                            **self.case_kwargs)
        self.anchors, self._vals_cache = [], {}
        if self.verbose:
            print(f"      [SA] solver mesh escalated to level {self.level}: "
                  f"{self._ladder[self.level]}", flush=True)
        return True

    # -- solving ---------------------------------------------------------
    def add(self, c, role: str, k: int, note: str = "") -> Optional[Anchor]:
        """Spend one solve at c in the given role; returns the new anchor."""
        if not self.ledger.can_spend():
            return None
        a = make_anchor(self.sol, np.asarray(c, float),
                        role=("R1" if role == "R1" else "R2"))
        self.anchors.append(a)
        d = a.delta_a[0] if isinstance(a.delta_a, tuple) else a.delta_a
        self.ledger.record(role, k, self.sol.p, note=note,
                           delta_a=float(d), level=self.level,
                           valid=bool(a.valid),
                           c=[float(v) for v in np.asarray(c, float)])
        if self.verbose:
            print(f"      [SA] {role} solve at k={k}: delta_a={d:.3e} "
                  f"valid={a.valid} (budget {self.ledger.remaining()} left)",
                  flush=True)
        return a

    # -- cached evaluation of anchor fields on the solver grid ------------
    def _anchor_values(self, a: Anchor) -> dict:
        key = id(a)
        if key not in self._vals_cache:
            self._vals_cache[key] = _eval_anchor_on_grid(self.sol, a)
        return self._vals_cache[key]

    # -- certificates ----------------------------------------------------
    def anchored_mu(self, c, probe: dict) -> Optional[dict]:
        """Anchored majorants at the query control c.

        COMPONENTWISE minima over the anchor set, as the theory prescribes:

            mu_S     = min_a [ M_S(u_h^a; c) + ||u_h^a - s_theta(c)|| ]
            mu_V,j   = min_a [ M_V(w_h^a,j; c, u_h^a, M_S(u_h^a;c)) + ||...|| ]

        (the tangent bound of an anchor must use THAT anchor's own state
        majorant, so the two minima are taken separately, not by picking one
        anchor for both).

        A STATE-ONLY anchor (role R1) contributes as well.  It cannot bound the
        tangents, so mu_V stays +inf and only eta_J is sharpened -- which is
        exactly what an R1 solve is for: a streak of noise-dominated
        rejections is an eta_J problem.

        Returns None when no valid anchor is available.
        """
        sol = self.sol
        c = np.asarray(c, float)
        tmpl_B = sol.name.startswith("case4")
        best_S = None
        best_V = None
        for a in self.anchors:
            if not a.valid:
                continue
            vals = self._anchor_values(a)
            m_here = sol.M_S(a.state, c)      # evaluated at the QUERY control
            if tmpl_B:
                if not (np.isfinite(m_here[0]) and np.isfinite(m_here[1])):
                    continue
                d0 = l2_norm(vals["uT"] - probe["uT"], sol.wx)
                d1 = l2_norm(vals["utT"] - probe["utT"], sol.wx)
                muS_a = (float(m_here[0]) + d0, float(m_here[1]) + d1)
                best_S = muS_a if best_S is None else (min(best_S[0], muS_a[0]),
                                                       min(best_S[1], muS_a[1]))
                if a.tangents is None:
                    continue
                muV_a, ok = [], True
                for j in range(sol.p):
                    mv = sol.M_V(a.tangents[j], c, a.state, m_here[0], j)
                    if not (np.isfinite(mv[0]) and np.isfinite(mv[1])):
                        ok = False
                        break
                    e0 = l2_norm(vals["WT"][j] - probe["WT"][j], sol.wx)
                    e1 = l2_norm(vals["WtT"][j] - probe["WtT"][j], sol.wx)
                    muV_a.append((float(mv[0]) + e0, float(mv[1]) + e1))
                if not ok:
                    continue
                best_V = muV_a if best_V is None else [
                    (min(x[0], y[0]), min(x[1], y[1]))
                    for x, y in zip(best_V, muV_a)]
            else:
                if not np.isfinite(m_here):
                    continue
                dS = l2_norm(vals["u"] - probe["u"], sol._w)
                muS_a = float(m_here) + float(dS)
                best_S = muS_a if best_S is None else min(best_S, muS_a)
                if a.tangents is None:
                    continue
                muV_a, ok = np.empty(sol.p), True
                for j in range(sol.p):
                    mv = sol.M_V(a.tangents[j], c, a.state, m_here, j)
                    if not np.isfinite(mv):
                        ok = False
                        break
                    muV_a[j] = float(mv) + l2_norm(vals["W"][j] - probe["W"][j],
                                                   sol._w)
                if not ok:
                    continue
                best_V = muV_a if best_V is None else np.minimum(best_V, muV_a)
        if best_S is None:
            return None
        state_only = best_V is None
        if state_only:
            best_V = ([(np.inf, np.inf)] * sol.p if tmpl_B
                      else np.full(sol.p, np.inf))
        return dict(muS=best_S, muV=best_V, state_only=state_only)

    def anchored_state_mu(self, c, probe: dict) -> Optional[float]:
        """State-only anchored majorant (what an R1 solve buys)."""
        sol, best = self.sol, None
        for a in self.anchors:
            if not a.valid:
                continue
            m_here = sol.M_S(a.state, np.asarray(c, float))
            if isinstance(m_here, tuple) or not np.isfinite(m_here):
                continue
            vals = self._anchor_values(a)
            v = float(m_here) + l2_norm(vals["u"] - probe["u"], sol._w)
            best = v if best is None else min(best, v)
        return best

    def has_usable_anchor(self) -> bool:
        """True if any VALID anchor exists (else the probe is pure waste)."""
        return any(a.valid for a in self.anchors)

    def anchored_gradient(self, c):
        """(g_a, eta_g^h) from the anchor AT c, purely from the solver."""
        c = np.asarray(c, float)
        for a in self.anchors:
            if a.tangents is None or not a.valid:
                continue
            if np.allclose(a.c_a, c, rtol=0, atol=1e-12):
                out = self.sol.assemble(a.state, a.tangents, c,
                                        a.delta_a, a.delta_a_j)
                return np.asarray(out["g"], float), float(out["eta_g"]), out
        return None


def _eval_anchor_on_grid(sol, a: Anchor) -> dict:
    """Anchor state/tangent values on the solver's quadrature grid."""
    name = sol.name
    if name.startswith("case4"):
        xs = sol.x
        tT = np.full_like(xs, sol.T)
        out = dict(uT=a.state.u(xs, tT), utT=a.state.dt(xs, tT))
        if a.tangents is not None:
            out["WT"] = [t.u(xs, tT) for t in a.tangents]
            out["WtT"] = [t.dt(xs, tT) for t in a.tangents]
        return out
    if name.startswith("case1"):
        u = (a.state.u_grid(sol.xq).ravel() if hasattr(a.state, "u_grid")
             else a.state.u(sol.X, sol.Y))
        out = dict(u=u)
        if a.tangents is not None:
            out["W"] = [(t.u_grid(sol.xq).ravel() if hasattr(t, "u_grid")
                         else t.u(sol.X, sol.Y)) for t in a.tangents]
        return out
    if name.startswith("case2"):
        out = dict(u=a.state.u(sol.X, sol.Tt))
        if a.tangents is not None:
            out["W"] = [t.u(sol.X, sol.Tt) for t in a.tangents]
        return out
    out = dict(u=a.state.u(sol.x))
    if a.tangents is not None:
        out["W"] = [t.u(sol.x) for t in a.tangents]
    return out


# ------------------------------------------------------- combination rule
def hybrid_certificate(sol, cert: dict, probe: dict, mu: Optional[dict],
                       reg_mask=None) -> dict:
    """Sharpen a surrogate certificate with anchored majorants.

    `cert`  : the surrogate certificate dict from Case.certify
              (J, g, eta_J, eta_g, ...)
    `probe` : surrogate values on the SOLVER grid
    `mu`    : output of AnchorStore.anchored_mu (None -> no change)

    Returns a dict of the sharpened quantities plus diagnostics.  Never
    increases eta_J or eta_g (dominance).
    """
    out = dict(eta_J=float(cert["eta_J"]), eta_g=float(cert["eta_g"]),
               anchored=False, eta_J_pinn=float(cert["eta_J"]),
               eta_g_pinn=float(cert["eta_g"]))
    if mu is None:
        return out
    c = np.asarray(probe["c"], float)
    state_only = bool(mu.get("state_only", False))
    # With a state-only anchor mu_V is +inf; feeding that to the assembly would
    # produce 0*inf = nan in the (um + mu_S) * mu_V term, so we assemble with
    # zeros (eta_J does not involve mu_V at all) and set eta_g to +inf, which
    # makes the minimum below keep the surrogate's own gradient certificate.
    if sol.name.startswith("case4"):
        vals = (probe["uT"] - sol.ud, probe["utT"])
        tvals = list(zip(probe["WT"], probe["WtT"]))
        muV_use = [(0.0, 0.0)] * sol.p if state_only else mu["muV"]
        asm = sol.assemble_values(vals, tvals, c, mu["muS"], muV_use)
    else:
        mis = probe["u"] - sol.target_values()
        muV_use = np.zeros(sol.p) if state_only else mu["muV"]
        asm = sol.assemble_values(mis, list(probe["W"]), c, mu["muS"],
                                  muV_use, reg_mask=reg_mask)
    # transfer to the optimizer's own (J_theta, g_theta): grid discrepancy
    dJ = abs(float(cert["J"]) - float(asm["J"]))
    dg = float(np.linalg.norm(np.asarray(cert["g"], float)
                              - np.asarray(asm["g"], float)))
    eta_J_anchor = float(asm["eta_J"]) + dJ
    eta_g_anchor = np.inf if state_only else float(asm["eta_g"]) + dg
    out.update(eta_J_anchor=eta_J_anchor, eta_g_anchor=eta_g_anchor,
               grid_dJ=dJ, grid_dg=dg, state_only=state_only,
               mu_S_anchor=(asm["mu_S"] if not isinstance(asm["mu_S"], tuple)
                            else asm["mu_S"][0]))
    if eta_J_anchor < out["eta_J"]:
        out["eta_J"] = eta_J_anchor
        out["anchored"] = True
    if eta_g_anchor < out["eta_g"]:
        out["eta_g"] = eta_g_anchor
        out["anchored"] = True
    return out


def check_gradient_consistency(g_theta, eta_g_pinn, g_a, eta_g_h,
                               slack: float = 1e-9):
    """Are the two certificates talking about the same reduced gradient?

    Both bound the SAME quantity, so the triangle inequality forces

        ||g_theta - g_a||  <=  eta_g(surrogate) + eta_g^h(anchor).

    A violation cannot happen if both certificates are valid; it means the
    reference solver is modelling a different problem than the surrogate
    (different regularization weight, PDE constant, target, ...).  It is
    cheap to test at the first anchor.

    Returns (ok, gap, allowed).
    """
    gap = float(np.linalg.norm(np.asarray(g_theta, float)
                               - np.asarray(g_a, float)))
    allowed = float(eta_g_pinn) + float(eta_g_h)
    return bool(gap <= allowed * (1.0 + slack) + 1e-300), gap, allowed


# ------------------------------------------------------------- case wrapper
def _net_fingerprint(net) -> str:
    """SHA-256 over the network's state_dict (names, dtypes, shapes, values):
    identifies the parameters for which the Mode A correction is current."""
    h = hashlib.sha256()
    sd = net.state_dict()
    for name in sd:
        t = sd[name]
        a = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
        a = np.ascontiguousarray(a)
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class HybridCase:
    """Wraps a PINN case: sharpened certificates + the mode-A model.

    Everything the trust-region loop touches is delegated, so the wrapped
    object is a drop-in replacement.  Only `certify` behaves differently, and
    only at controls the loop has REGISTERED (the trust-region centre and the
    candidate): the inner NLP calls certify hundreds of times per iteration
    and must stay at surrogate cost.
    """

    _OWN = {"_case", "store", "probe_fn", "reg_mask", "verbose",
            "_registered", "mode_A", "last_diag", "_probe_cache",
            "_net_version", "anchors_disabled"}

    def __init__(self, case, store: AnchorStore, probe_fn: Callable,
                 reg_mask=None, verbose: bool = True):
        self._case = case
        self.store = store
        self.probe_fn = probe_fn
        self.reg_mask = reg_mask
        self.verbose = verbose
        self._registered = []
        self.mode_A = None          # dict(c_k, delta, eta_g_h) when active
        self.last_diag = {}
        self._probe_cache = {}      # (net_version, control) -> probe dict
        self._net_version = 0
        self.anchors_disabled = False   # set by the consistency guard

    # -- delegation ------------------------------------------------------
    def __getattr__(self, item):
        return getattr(self._case, item)

    def __setattr__(self, key, value):
        # attributes the loop sets on the case (e.g. want_hessian) must reach
        # the WRAPPED case, or the lazy second-order hook would never fire
        if key in HybridCase._OWN:
            object.__setattr__(self, key, value)
        else:
            setattr(self._case, key, value)

    # -- probe cache -----------------------------------------------------
    def net_changed(self) -> None:
        """Invalidate the probe cache: the surrogate weights moved."""
        self._net_version += 1
        self._probe_cache.clear()

    def _probe(self, net, c):
        key = (self._net_version, np.asarray(c, float).tobytes())
        if key not in self._probe_cache:
            if len(self._probe_cache) > 8:
                self._probe_cache.clear()
            pr = self.probe_fn(self._case, net, c, self.store.sol)
            pr["c"] = np.asarray(c, float)
            self._probe_cache[key] = pr
        return self._probe_cache[key]

    # -- registration ----------------------------------------------------
    def register(self, *points) -> None:
        """Controls at which the anchored certificate should be computed."""
        self._registered = [np.asarray(p, float).copy() for p in points]

    def _is_registered(self, c) -> bool:
        c = np.asarray(c, float)
        return any(np.allclose(c, p, rtol=0, atol=1e-12)
                   for p in self._registered)

    # -- mode A ----------------------------------------------------------
    def enter_mode_A(self, c_k, g_a, eta_g_h, g_theta) -> None:
        # The model m^A of the paper uses the current surrogate in both
        # terms, so its gradient at c_k is g_a.  The correction
        # delta = g_a - g_theta(c_k) is therefore recomputed by
        # _refresh_mode_A whenever certify() is called with network
        # parameters other than those delta was computed for; g_theta may
        # come from an earlier state of the network (the value dead zone
        # enters after the refinement that follows a rejected step), so the
        # first certify() after entry always recomputes it.
        self.mode_A = dict(c_k=np.asarray(c_k, float).copy(),
                           g_a=np.asarray(g_a, float).copy(),
                           delta=np.asarray(g_a, float)
                           - np.asarray(g_theta, float),
                           eta_g_h=float(eta_g_h),
                           delta_for=None,
                           delta_by_fp={})

    def leave_mode_A(self) -> None:
        self.mode_A = None

    def _refresh_mode_A(self, net, args) -> None:
        """delta = g_a - g_theta(c_a) for the parameters of the network
        certify() is called with: one surrogate certificate at c_a, no PDE
        solve, reused for parameters already met in this Mode A episode
        (the loop alternates between the network and the candidate).
        Unchanged parameters give the same delta bit for bit."""
        mA = self.mode_A
        fp = _net_fingerprint(net)
        if mA["delta_for"] == fp:
            return
        if fp not in mA["delta_by_fp"]:
            g_th = np.asarray(self._case.certify(net, mA["c_k"], args)["g"],
                              float)
            mA["delta_by_fp"][fp] = mA["g_a"] - g_th
        mA["delta"] = mA["delta_by_fp"][fp]
        mA["delta_for"] = fp

    # -- the wrapped certificate ------------------------------------------
    def certify(self, net, c, args):
        if self.mode_A is not None:
            self._refresh_mode_A(net, args)
        cert = dict(self._case.certify(net, c, args))
        cert["J_theta"] = float(cert["J"])
        cert["anchored"] = False
        c = np.asarray(c, float)

        # the probe (a full surrogate evaluation on the solver's quadrature
        # grid) is computed only when a VALID anchor exists that could use it;
        # otherwise it could not sharpen anything and would be pure overhead
        if (self.store.has_usable_anchor() and not self.anchors_disabled
                and self._is_registered(c)):
            try:
                probe = self._probe(net, c)
                mu = self.store.anchored_mu(c, probe)
                diag = hybrid_certificate(self.store.sol, cert, probe, mu,
                                          reg_mask=self.reg_mask)
                cert["eta_J"] = diag["eta_J"]
                cert["eta_g"] = diag["eta_g"]
                cert["anchored"] = diag["anchored"]
                self.last_diag = diag
            except Exception as exc:                       # noqa: BLE001
                # a failed probe must never invalidate a run: fall back to the
                # surrogate certificate, which is always valid on its own
                if self.verbose:
                    print(f"      [SA] anchored certificate skipped "
                          f"({type(exc).__name__}: {exc})", flush=True)

        if self.mode_A is not None:
            d = self.mode_A["delta"]
            cert["g"] = np.asarray(cert["g"], float) + d
            cert["J"] = float(cert["J"]) + float(d @ (c - self.mode_A["c_k"]))
            if np.allclose(c, self.mode_A["c_k"], rtol=0, atol=1e-12):
                cert["eta_g"] = self.mode_A["eta_g_h"]     # solver-only bound
                cert["mode_A_center"] = True
            else:
                # valid but unused by the loop: ||(g_th+d) - grad J|| <= eta_g + |d|
                cert["eta_g"] = cert["eta_g"] + float(np.linalg.norm(d))
        return cert
