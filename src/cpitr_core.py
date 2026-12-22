#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CPITR core: certified physics-informed trust-region optimization.

Shared machinery for the PINN case studies (src/caseN_*.py) and for the
solver-assisted layer (src/sa_cpitr/).  A case supplies the PDE, the
physics-informed loss (state + tangent residuals), the solver-free
certificates (eta_J, eta_g), the control parametrization and any
constraints.  This module supplies:
  * the parametric PINN surrogate (MLP), offline training and
    certificate-weighted refinement;
  * the certified optimality gap (distance to c* and objective-value gap);
  * the gradient (Carter) and objective gates, with a curvature-scaled floor;
  * the trust-region subproblem (NLP solver + projected Cauchy safeguard);
  * the trust-region loop: pessimistic certified acceptance, terminal
    refinement, noise-aware rejections, best-iterate return;
  * logging (summary.json, log.csv, a trajectory figure) and the
    command-line parser shared by all cases.

Design decisions:
  * TRUST REGION ON CONTROL COEFFICIENTS (Euclidean).  With an L2-orthonormal
    control basis this coincides with the L2(Omega) norm of the control
    function; otherwise a Gram factor applies (each case states its basis in
    `basis_note`, reported as summary['control_basis']).  The ball is a
    single smooth convex quadratic inequality.
  * SUBPROBLEM SOLVED BY A CLASSICAL NLP SOLVER (IPOPT via cyipopt when
    importable, else scipy trust-constr; SLSQP selectable) with exact
    autodiff gradients of the surrogate.  The subproblem is smooth and
    low-dimensional (p ~ 1..20) and case constraints enter it natively.  If
    the primary back end gives no decrease, the remaining back ends are
    tried from a perturbed feasible start.
  * PROJECTED CAUCHY SAFEGUARD: a scan along -g, projected onto the feasible
    set and the ball, so the fraction-of-Cauchy-decrease condition holds
    whatever the inner solver returns.
  * PESSIMISTIC ACCEPTANCE: rho subtracts the certified objective majorants
    eta_J at both points, so an accepted step is a proven decrease of the
    true reduced objective.
  * NO PDE SOLVE in this module.  Ground-truth references are computed only
    in the case's post-hoc validate() hook.

Case API: subclass `Case` and implement the methods marked REQUIRED.
"""

import os, json, csv, math, time, copy, warnings
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import (minimize, NonlinearConstraint, LinearConstraint,
                            Bounds)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
PI = math.pi


# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------
def dgrad(y, x, create_graph=True):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                               create_graph=create_graph)[0]


def l2(u, w=None):
    """RMS-type L2 norm on a uniform midpoint grid (|domain| = 1)."""
    if w is None:
        return torch.sqrt(torch.mean(u ** 2))
    return torch.sqrt(torch.sum(w * u ** 2))


class MLP(nn.Module):
    def __init__(self, din, width, depth, dout=1, act=nn.Tanh):
        super().__init__()
        layers, d = [], din
        for _ in range(depth):
            layers += [nn.Linear(d, width), act()]
            d = width
        layers += [nn.Linear(d, dout)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


# --------------------------------------------------------------------------
# Case API
# --------------------------------------------------------------------------
class Case:
    """Subclass and implement the methods marked REQUIRED."""
    name = "case"
    p = 1                      # number of control parameters
    c0 = None                  # initial control (np.ndarray, shape (p,))
    bounds = None              # list of (lo,hi) or None
    alpha = 0.0                # Tikhonov weight (for reporting)
    # The trust region and every certified radius are EUCLIDEAN ON CONTROL
    # COEFFICIENTS.  Equating that with L2(Omega) on the control FUNCTION
    # requires an L2-orthonormal basis.  Each case states its basis here;
    # reported as summary['control_basis'].
    basis_note = "unspecified"

    # ---- REQUIRED ---------------------------------------------------------
    def build_net(self, args, device):
        raise NotImplementedError

    def physics_loss(self, net, c_batch, args, device):
        """Sobolev-type loss: state residual^2 + tangent residual^2."""
        raise NotImplementedError

    def sample_controls(self, n, device, args):
        """Controls for offline training (broad coverage of the box)."""
        raise NotImplementedError

    def certify(self, net, c, args):
        """Return dict with keys:
             J      : surrogate objective value (float)
             g      : surrogate gradient (np.ndarray, shape (p,))
             eta_J  : certified |J_theta - J_true| upper bound
             eta_g  : certified ||g_theta - grad J_true|| upper bound
             res    : state residual L2 norm (diagnostic)
           plus any case-specific diagnostics (prefixed freely).
           MUST be computed without any PDE solve."""
        raise NotImplementedError

    # ---- OPTIONAL ---------------------------------------------------------
    def constraints(self, args):
        """List of scipy-style constraint dicts (SLSQP format), excluding the
        trust-region ball, which the core adds.  Each dict: {'type':'ineq'|'eq',
        'fun': f(x)->array, 'jac': J(x)->array}."""
        return []

    def feasible(self, x, args, tol=1e-9):
        """Feasibility test used by the Cauchy safeguard."""
        for con in self.constraints(args):
            v = np.atleast_1d(con["fun"](x))
            if con["type"] == "ineq" and np.any(v < -tol):
                return False
            if con["type"] == "eq" and np.any(np.abs(v) > 1e-7):
                return False
        if self.bounds is not None:
            for xi, (lo, hi) in zip(x, self.bounds):
                if xi < lo - tol or xi > hi + tol:
                    return False
        return True

    def validate(self, net, c, args, device):
        """POST-HOC ONLY ground truth (may use a real solver).  Return dict."""
        return {}

    def extra_plots(self, net, c, args, device, outdir):
        return


# --------------------------------------------------------------------------
# refinement (cumulative in weights AND optimizer state)
# --------------------------------------------------------------------------
def weighted_residual_loss(r, rv_list, args):
    """CERTIFICATE-WEIGHTED training loss.

    The flat sum  mean(r^2) + sum_k mean(rv_k^2)  is a (p+1)-term
    multi-objective in which the state residual is outvoted p:1, while the
    certificate eta_g is LINEAR in the residual NORMS and the state norm
    feeds ALL p sensitivity majorants through the coupling terms.  Two
    structural corrections follow:
      (i)  marginal value: d(eta_g)/d||r|| carries a factor ~p relative to
           each d(eta_g)/d||rv_k||  ->  weight the state term by p;
      (ii) linearity in norms: the gradient of n^2/n.detach() is that of
           ~2n, so normalizing each squared term by its detached norm makes
           training descend  sum_i a_i n_i  (the certificate's structure)
           rather than sum_i n_i^2, which underweights small-but-binding
           terms near the floor.
    --flat_loss uses the plain unweighted sum.  Weights are detached:
    no second-order autograd effects.
    """
    if not getattr(args, "cert_weighted_loss", True):
        return torch.mean(r**2) + sum(torch.mean(q**2) for q in rv_list)
    eps = 1e-12
    p_ = max(len(rv_list), 1)
    n0 = torch.sqrt(torch.mean(r**2)).detach().clamp_min(eps)
    loss = float(p_) * torch.mean(r**2) / n0
    for q in rv_list:
        nk = torch.sqrt(torch.mean(q**2)).detach().clamp_min(eps)
        loss = loss + torch.mean(q**2) / nk
    return loss


def certified_lambda_min(H):
    """Certified lower bound on lambda_min(H) for small symmetric H.

    Cholesky of H - lam*I succeeding proves H - lam*I is positive definite in
    EXACT arithmetic only up to rounding; we subtract the standard backward
    allowance for the factorization (Higham; see also Rump, Acta Numerica 19,
    2010, doi:10.1017/S096249291000005X), so the returned number is a
    rigorous lower bound modulo that documented bound.  A numerical eigenvalue
    is used only as a starting guess, never as the certificate.
    """
    n = H.shape[0]
    eps = np.finfo(float).eps
    nrm = float(np.linalg.norm(H, 2))
    allowance = (n + 1) * eps / max(1.0 - (n + 1) * eps, 1e-16) * nrm
    lam0 = float(np.linalg.eigvalsh(H)[0])         # warm start only
    if lam0 <= 0:
        return lam0 - allowance                    # no positive certificate

    def pd(lam):
        try:
            np.linalg.cholesky(H - lam * np.eye(n))
            return True
        except np.linalg.LinAlgError:
            return False

    # bracket: hi fails (or is the numerical eigenvalue), lo succeeds
    hi = lam0
    lo = lam0 * 0.95
    for _ in range(200):
        if pd(lo):
            break
        hi, lo = lo, lo * 0.95
        if lo < 1e-300:
            return -allowance
    # BISECT between lo and hi: stopping at the first successful 5% step
    # would lose up to 5% of lambda_min, which propagates directly into the
    # optimality-gap bound.
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if pd(mid):
            lo = mid
        else:
            hi = mid
    return lo - allowance                          # CERTIFIED


def estimate_M_H(case, net, c, args, H0):
    """MONITORED (not certified) Hessian-Lipschitz constant.

    The local gap certificate (Hessian varying with c) needs M_H with
    ||H(y1)-H(y2)||_2 <= M_H ||y1-y2|| on the ball.  Certifying it rigorously
    requires THIRD-order tangent majorants.  Here M_H is monitored instead:
    probe the coordinate secants of H_theta and inflate by a safety factor
    (--mh_safety).  The result is reported as 'M_H_route: monitored' and the
    gap it produces is conditional on the monitored-M_H assumption, NOT
    unconditional.
    """
    p_ = len(np.atleast_1d(c))
    h = args.mh_probe_step * max(1.0, float(np.linalg.norm(c)))
    worst = 0.0
    for k in range(p_):
        ck = np.array(c, dtype=float); ck[k] += h
        try:
            Hk = case.certify(net, ck, args).get("H_theta")
        except Exception:
            return None
        if Hk is None:
            return None
        worst = max(worst, float(np.linalg.norm(np.asarray(Hk) - H0, 2)) / h)
    return args.mh_safety * worst


def certify_gap(cert, args, chi_theta, case=None, net=None, c=None):
    """Certified optimality gap: distance to c* and objective-value gap.

    Requires the case's certify() to expose the surrogate reduced Hessian
    'H_theta' and the entrywise majorant matrix 'E' (|H - H_theta| <= E).
    For AFFINE-STATE cases the second-order sensitivities vanish, H is
    CONSTANT in c, and the certificate is GLOBAL on the feasible set: no
    Hessian-Lipschitz constant and no radius condition are needed.  When the
    case reports hessian_constant=False, a LOCAL certificate on the ball of
    radius mu_hat/(2 M_H) is issued, with M_H monitored (estimate_M_H).

    Chain (the gap theorem and its step-size lemma):
        mu_hat = lambda_min(H_theta) - ||E||_2,  L_hat = lambda_max + ||E||_2
        tau_hat = mu_hat / L_hat^2
        chi_1 certified by chi_theta + eta_g   (sharp, 1-Lipschitz projection)
        tau_hat >= 1 : chi_tau <= chi_1        (no inflation)
        tau_hat <  1 : chi_tau <= chi_1/tau_hat
        ||c - c*|| <= 2*chi_hat/mu_hat         (or the sharper contraction bound)
    A radius above --gap_guard_frac times the feasible-set diameter is
    reported as uninformative (gap_certified=False, gap_informative=False).
    """
    H = cert.get("H_theta")
    E = cert.get("E")
    if H is None or E is None:
        return None
    H = np.atleast_2d(np.asarray(H, float))
    E = np.atleast_2d(np.asarray(E, float))
    # Weyl needs ||H - H_theta||_2.  We know |H-H_theta| <= E entrywise with
    # E >= 0 symmetric, hence  ||H-H_theta||_2 <= || |H-H_theta| ||_2 <= ||E||_2
    # (spectral-radius monotonicity for nonnegative matrices).  The spectral
    # norm is therefore rigorous AND sharper than the Frobenius norm, which we
    # keep only as a reported fallback.
    Espec = float(np.linalg.norm(E, 2))
    Efro = float(np.linalg.norm(E, "fro"))
    lam = np.linalg.eigvalsh(H)
    mu_hat = certified_lambda_min(H) - Espec
    L_hat = float(lam[-1]) + Espec
    out = dict(mu_hat=float(mu_hat), L_hat=float(L_hat),
               lambda_min_H_theta=float(lam[0]),
               lambda_max_H_theta=float(lam[-1]),
               E_spectral=Espec, E_frobenius=Efro, hessian_constant=True)
    if not (mu_hat > 0.0 and L_hat > 0.0):
        out.update(gap_certified=False,
                   reason="mu_hat <= 0: surrogate not accurate enough "
                          "(||E||_2 >= lambda_min(H_theta)) or Hessian not "
                          "positive definite")
        return out
    # ---- NONLINEAR (Hessian varies with c): local certificate ------------
    const_H = bool(cert.get("hessian_constant", True))
    mu_ball = mu_hat
    if not const_H:
        out["hessian_constant"] = False
        M_H = (estimate_M_H(case, net, c, args, H)
               if (case is not None and net is not None) else None)
        if M_H is None or not np.isfinite(M_H):
            out.update(gap_certified=False,
                       reason="Hessian varies with c and M_H could not be "
                              "estimated")
            return out
        # Local strong convexity: on the ball of radius mu_hat/(2 M_H) the
        # modulus is at least mu_hat/2.
        R_hat = mu_hat / (2.0 * M_H) if M_H > 0 else float("inf")
        mu_ball = 0.5 * mu_hat
        out.update(M_H=float(M_H), M_H_route="monitored",
                   R_hat=float(R_hat), mu_ball=float(mu_ball))
    tau_hat = mu_ball / (L_hat ** 2)
    chi1 = chi_theta + cert["eta_g"]              # certified unit-step value
    # Step-size lemma, BOTH branches: ||s(t)||/t nonincreasing gives chi_tau<=chi_1
    # for tau>=1; ||s(t)|| nondecreasing gives chi_tau<=chi_1/tau for tau<1.
    chi_hat = chi1 if tau_hat >= 1.0 else chi1 / tau_hat
    # The contraction argument gives ||c-c*|| <= tau*chi/(1-q), q=sqrt(1-mu^2/L^2).
    # The familiar 2*chi/mu follows from the further estimate 1-q >= tau*mu/2,
    # which is loose unless mu << L.  We report BOTH and use the sharp one.
    q = math.sqrt(max(1.0 - (mu_ball / L_hat) ** 2, 0.0))
    dist_sharp = tau_hat * chi_hat / (1.0 - q) if q < 1.0 else float("inf")
    dist_simple = 2.0 * chi_hat / mu_ball
    dist = min(dist_sharp, dist_simple)
    out.update(tau_hat=float(tau_hat), chi1_certified=float(chi1),
               chi_hat=float(chi_hat), contraction_q=float(q),
               inflation_factor=float(1.0 if tau_hat >= 1.0 else 1.0/tau_hat),
               dist_to_optimizer=float(dist),
               dist_sharp=float(dist_sharp), dist_simple=float(dist_simple))
    # ---- CERTIFIED OBJECTIVE-VALUE GAP -----------------------------------
    # Strong convexity of the reduced objective gives, for any feasible c,
    #     J(c*) >= J(c) + <grad J(c), c* - c> + (mu/2) ||c* - c||^2
    # =>  J(c) - J(c*) <= <grad J(c), c - c*> - (mu/2)||c - c*||^2
    #                  <= max_{0<=t<=D} ( G t - (mu/2) t^2 ),
    # with G >= ||grad J(c)|| and D >= ||c - c*||, both certified.  The
    # unconstrained maximizer is t* = G/mu giving G^2/(2 mu); if t* > D the
    # maximum over the admissible range is at t = D.  Both branches are
    # rigorous, and G*D is always an upper bound, so we take the smallest.
    #
    # WHY IT MATTERS: this scales like chi^2/mu where the DISTANCE bound
    # scales like chi/mu.  On flat problems (mu small) the distance bound
    # blows up while this one stays finite -- it is the statement that
    # survives exactly where the other one dies.
    try:
        G = (float(np.linalg.norm(np.asarray(cert["g"], dtype=float)))
             + float(cert["eta_g"]))
        t_star = G / mu_ball
        og = (G * G / (2.0 * mu_ball) if t_star <= dist
              else G * dist - 0.5 * mu_ball * dist * dist)
        og = float(min(og, G * dist))
        J_here = abs(float(cert.get("J", float("nan"))))
        out.update(objective_gap=og,
                   objective_gap_grad_bound=float(G),
                   objective_gap_branch=("G^2/(2mu)" if t_star <= dist
                                         else "G*D - mu*D^2/2"),
                   objective_gap_relative=(og / J_here
                                           if J_here > 0 else None),
                   # informative when the bound on J - J* is smaller than
                   # J itself, i.e. it actually localizes the optimal value
                   objective_gap_informative=bool(J_here > 0 and og < J_here))
    except Exception:                                   # noqa: BLE001
        pass
    if not const_H:
        # Radius condition of the local certificate: the certified ball
        # must contain the optimizer.
        if dist > out["R_hat"]:
            out.update(gap_certified=False,
                       reason=f"radius condition of the local gap certificate fails: "
                              f"2*chi/mu={dist:.3e} > R_hat={out['R_hat']:.3e}")
            return out
        out.update(gap_certified=True, scope="local (certified ball)",
                   conditional_on="monitored Hessian-Lipschitz constant M_H")
    else:
        out.update(gap_certified=True, scope="global (Hessian constant)")
    # ---- GUARD: is the certified radius INFORMATIVE? ----------------------
    # A radius that exceeds the feasible set says nothing that the feasible
    # set did not already say.  Such a bound is not wrong, it is empty: every
    # number is kept but the headline flag is flipped.
    D_feas = feasible_diameter(case, c)
    frac = float(getattr(args, "gap_guard_frac", 0.5))
    ref = frac * D_feas
    out.update(feasible_diameter=float(D_feas),
               gap_guard_frac=frac, gap_guard_reference=float(ref),
               dist_relative=float(dist / max(D_feas, 1e-300)))
    if not np.isfinite(dist) or dist > ref:
        out.update(gap_certified=False, gap_informative=False,
                   gap_certified_unguarded=True,
                   reason=f"gap is valid but UNINFORMATIVE: certified radius "
                          f"{dist:.3e} exceeds {frac:g} x the feasible-set "
                          f"diameter ({D_feas:.3e}); mu_hat={mu_hat:.3e} is "
                          f"too close to zero for the bound to localize c*")
    else:
        out.update(gap_informative=True)
    return out


def classify_rejection(ared_raw, eta_J_k, eta_J_cand, pred, eta1):
    """Why was this step rejected?

    Returns (rho, rho_raw, is_noise_rejection).

      rho     = (ared_raw - eta_J_k - eta_J_cand) / pred   -- PROVEN decrease
      rho_raw =  ared_raw / pred                           -- surrogate decrease

    Acceptance always uses rho, so accepting still guarantees true descent.
    But when rho < eta1 <= rho_raw the surrogate DID deliver the predicted
    improvement and only the certificate is too coarse to prove it.  That is
    a NOISE rejection: the step is not bad, the BOUND is.  Shrinking Delta
    there starts the death spiral (smaller Delta -> smaller pred -> even more
    certainly rejected), so the caller holds Delta and refines instead.
    """
    if not (pred > 0):
        return float("nan"), float("nan"), False
    rho = (ared_raw - eta_J_k - eta_J_cand) / pred
    rho_raw = ared_raw / pred
    return rho, rho_raw, bool(rho < eta1 <= rho_raw)


def should_terminal_refine(chi, eta_g, tol, chi_frac):
    """Is eta_g the ONLY thing blocking the certificate?

    True when criticality is already comfortably inside tolerance but the
    certified bound chi + eta_g is not -- the regime in which trust-region
    steps cannot help and only refinement can.
    """
    return bool(chi <= chi_frac * tol and (chi + eta_g) > tol)


def effective_delta_min(args, case, c=None):
    """Design-space-anchored floor on the TR radius.

    Delta and --gap_target are the SAME quantity -- a Euclidean length on
    the control coefficient vector -- so a run that calls 1e-2 'converged'
    in design space has no business still attempting steps of length 1e-7.
    (--tol is NOT in this space: chi is a gradient norm, which is why
    converting it to a distance needs the curvature mu.)

    Anchor: --gap_target when set, else the design-space diameter scaled by
    --delta_min_diam_frac.  The absolute --delta_min is kept as a backstop,
    so the effective floor is never smaller than --delta_min.
    --delta_min_mode abs returns --delta_min alone.
    """
    dm = float(args.delta_min)
    if getattr(args, "delta_min_mode", "design") != "design":
        return dm
    if float(getattr(args, "gap_target", 0.0)) > 0:
        anchor = float(args.gap_target)
    else:
        anchor = (feasible_diameter(case, c)
                  * float(getattr(args, "delta_min_diam_frac", 1e-3)))
    return max(dm, float(getattr(args, "delta_min_frac", 1e-2)) * anchor)


def feasible_diameter(case, c=None):
    """Euclidean diameter of the design space (or a surrogate for it).

    Box bounds give it exactly.  Without bounds we fall back to a scale set
    by the current iterate, which is the only intrinsic length the problem
    offers; the guard is then a statement of the form "the certified ball is
    smaller than the region we are searching".
    """
    if getattr(case, "bounds", None):
        lo = np.array([b[0] for b in case.bounds], dtype=float)
        hi = np.array([b[1] for b in case.bounds], dtype=float)
        if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
            return float(np.linalg.norm(hi - lo))
    if c is None:
        return 1.0
    return float(max(1.0, 2.0 * np.linalg.norm(np.asarray(c, dtype=float))))


# --------------------------------------------------------------------------
# SCALE-RELATIVE GRADIENT-GATE FLOOR
# --------------------------------------------------------------------------
def gate_scale(cert, args, curv_max=None):
    """Problem-scale factor S entering the gate floor  kappa_g * tol * S.

    RATIONALE.  The Carter condition eta_g <= kappa_g*min(chi,Delta) is a
    RELATIVE accuracy demand; the absolute floor kappa_g*tol added to keep
    it attainable near convergence is not.  The gradient of a stiff reduced
    objective is LARGER at the same design-space distance from c*, so the
    same absolute eta_g is a PROPORTIONALLY better answer, and across the
    test problems the certified curvature scale L_hat spans about two orders
    of magnitude.  The floor is therefore made proportional to the curvature:

        S = clip( L_hat / --gate_scale_ref , --gate_scale_min ,
                  --gate_scale_max ) .

    The reference is the calibration point: --gate_scale_ref defaults to
    1e-3, the curvature scale of the Poisson case (C1), the regime for which
    the absolute floor kappa_g*tol was chosen (there S ~ 1).  Stiffer
    problems get a proportionally looser demand.  Changing ref shifts all
    cases together and is the knob to sweep if the gate looks mis-calibrated.

    S is taken from the CERTIFIED upper bound  L_hat = lambda_max(H_theta)
    + ||E||_2  when the case exposes H_theta/E; otherwise from the running
    maximum of the observed curvature ||g(c_+)-g(c_k)||/||c_+-c_k||, which
    the trust-region loop already records.  --gate_scale_mode abs gives S = 1.

    S NEVER enters a certificate: it affects only how much refinement the
    loop demands.  The terminal test chi + eta_g <= tol stays absolute.
    Returns (S, source_string).
    """
    mode = getattr(args, "gate_scale_mode", "auto")
    if mode == "abs":
        return 1.0, "abs"
    L, src = None, "none"
    if mode in ("auto", "hessian"):
        H = cert.get("H_theta")
        if H is not None:
            H = np.atleast_2d(np.asarray(H, dtype=float))
            lam_max = float(np.linalg.eigvalsh(H)[-1])
            E = cert.get("E")
            e2 = (float(np.linalg.norm(np.atleast_2d(np.asarray(E, float)), 2))
                  if E is not None else 0.0)
            L, src = lam_max + e2, "L_hat(H_theta,E)"
    if L is None and mode in ("auto", "curv") and curv_max is not None \
            and np.isfinite(curv_max) and curv_max > 0:
        L, src = float(curv_max), "observed curvature"
    ref = float(getattr(args, "gate_scale_ref", 1e-3))
    if L is None or not np.isfinite(L) or L <= 0 or ref <= 0:
        return 1.0, "fallback(1.0)"
    S = float(np.clip(L / ref, args.gate_scale_min, args.gate_scale_max))
    return S, f"{src}/ref={ref:g}"


def refine_at(case, net, c_val, args, device, rounds=1):
    """Per-instance refinement with the control clamped at c_val.

    Two phases:
      (a) ADAM with persistent state (moment estimates survive across rounds
          and TR iterations) and per-round learning-rate annealing;
      (b) optional L-BFGS POLISH on a FIXED collocation batch.  L-BFGS needs a
          deterministic objective, so the collocation draw is reseeded
          identically inside every closure evaluation.  Because polishing a
          fixed batch can overfit it, the polish is accepted only if it
          IMPROVES the certified gate quantity eta_g at c_val; otherwise the
          pre-polish weights are restored.  Refinement is therefore monotone
          in the certified metric -- exactly the productivity the futility
          test measures.
    """
    st = getattr(net, "_ref_state", None)
    if st is None:
        st = {"opt": None, "rounds": 0}
        net._ref_state = st
    # FLOOR the annealed refinement learning rate (--lr_ref_min).
    # lr_ref*0.97^rounds decays by 10x after ~76 rounds; terminal refinement
    # can run many more rounds, so without a floor an eta_g "plateau" could
    # be an artefact of the schedule rather than a capacity limit -- which is
    # exactly the conclusion the plateau test is meant to draw.
    cur_lr = max(args.lr_ref * (args.lr_decay ** st["rounds"]),
                 float(getattr(args, "lr_ref_min", 0.0)))
    if st["opt"] is None:
        st["opt"] = torch.optim.Adam(net.parameters(), lr=cur_lr)
    for g in st["opt"].param_groups:
        g["lr"] = cur_lr
    opt = st["opt"]
    ct = torch.tensor(np.asarray(c_val, dtype=float), device=device)
    for _ in range(rounds * args.refine_epochs):
        opt.zero_grad()
        loss = case.physics_loss(net, ct.expand(args.n_col, case.p).clone(),
                                 args, device)
        loss.backward()
        opt.step()
    st["rounds"] += rounds

    if getattr(args, "lbfgs_steps", 0) > 0:
        try:
            before = case.certify(net, c_val, args)["eta_g"]
        except Exception:
            before = float("inf")
        snapshot = copy.deepcopy(net.state_dict())
        seed = args.seed + 7919 + st["rounds"]
        lb = torch.optim.LBFGS(net.parameters(), max_iter=args.lbfgs_steps,
                               history_size=40, tolerance_grad=1e-14,
                               tolerance_change=1e-16,
                               line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            torch.manual_seed(seed)        # fixed batch => deterministic loss
            l = case.physics_loss(net, ct.expand(args.n_col, case.p).clone(),
                                  args, device)
            l.backward()
            return l
        try:
            lb.step(closure)
            after = case.certify(net, c_val, args)["eta_g"]
        except Exception:
            after = float("inf")
        if not (after < before):           # polish did not help -> revert
            net.load_state_dict(snapshot)
    return net


def train_offline(case, net, args, device):
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    for ep in range(args.offline_epochs):
        c = case.sample_controls(args.n_col, device, args)
        opt.zero_grad()
        loss = case.physics_loss(net, c, args, device)
        loss.backward()
        opt.step()
        if ep % max(1, args.offline_epochs // 12) == 0:
            print(f"  [offline] ep {ep:5d}  loss {loss.item():.3e}",
                  flush=True)
    return net


# --------------------------------------------------------------------------
# NLP back ends: IPOPT (cyipopt) / scipy trust-constr / scipy SLSQP
# --------------------------------------------------------------------------
# SLSQP is a dense SQP with an L1 merit function and no feasibility
# restoration; with many nearly-active inequality rows (e.g. a pointwise state
# constraint tightened by the certified L-infinity margin) it can return the
# trust-region centre itself, i.e. no predicted decrease.  An interior-point
# method handles such constraints far better, so IPOPT is preferred when
# available and scipy's trust-constr (also interior point, with feasibility
# restoration) is the always-available fallback.
_IPOPT_FN = None


def have_ipopt():
    """Return cyipopt.minimize_ipopt if importable, else False (cached)."""
    global _IPOPT_FN
    if _IPOPT_FN is None:
        try:
            from cyipopt import minimize_ipopt
            _IPOPT_FN = minimize_ipopt
        except Exception:
            _IPOPT_FN = False
    return _IPOPT_FN


INNER_METHODS = ("auto", "ipopt", "trust-constr", "SLSQP")


def resolve_inner_method(name, warn=True):
    """Map the user-facing --inner_method onto a concrete back end."""
    n = (name or "auto").strip().lower()
    if n == "auto":
        return "ipopt" if have_ipopt() else "trust-constr"
    if n == "ipopt":
        if have_ipopt():
            return "ipopt"
        if warn:
            print("[nlp] cyipopt not importable -- falling back to "
                  "trust-constr.  `pip install cyipopt` for IPOPT.",
                  flush=True)
        return "trust-constr"
    if n in ("trust-constr", "trust_constr"):
        return "trust-constr"
    if n == "slsqp":
        return "SLSQP"
    raise ValueError(f"unknown inner_method {name!r}; choose from "
                     f"{INNER_METHODS}")


def _as_2d_jac(jac, n):
    """Wrap a constraint Jacobian so it always returns shape (m, n)."""
    def J(x, _j=jac, _n=n):
        A = np.atleast_2d(np.asarray(_j(x), dtype=float))
        if A.shape[1] != _n and A.shape[0] == _n:
            A = A.T
        return A
    return J


def _to_new_constraints(cons, n):
    """scipy 'old-style' dicts -> NonlinearConstraint objects (trust-constr)."""
    out = []
    for c in cons:
        f = c["fun"]
        j = c.get("jac")
        lb, ub = 0.0, (0.0 if c["type"] == "eq" else np.inf)
        out.append(NonlinearConstraint(
            lambda x, _f=f: np.atleast_1d(np.asarray(_f(x), dtype=float)),
            lb, ub, jac=(_as_2d_jac(j, n) if j is not None else "2-point")))
    return out


def nlp_minimize(f, x0, jac, bounds, cons, method, args):
    """Single NLP solve on a chosen back end.  Returns a scipy-like result."""
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    maxit = int(args.inner_iters)
    if method == "ipopt":
        fn = have_ipopt()
        if not fn:
            raise RuntimeError("cyipopt unavailable")
        opts = {"maxiter": maxit, "tol": max(args.inner_ftol, 1e-12),
                "print_level": 0, "sb": "yes", "disp": 0}
        # cyipopt versions differ on whether a sequence of (lo,hi) pairs is
        # accepted; a Bounds object is understood by all of them.
        bnd = None
        if bounds is not None:
            bnd = Bounds(np.array([b[0] for b in bounds], dtype=float),
                         np.array([b[1] for b in bounds], dtype=float))
        return fn(f, x0, jac=jac, bounds=bnd, constraints=list(cons),
                  options=opts)
    if method == "trust-constr":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return minimize(f, x0, jac=jac, method="trust-constr",
                            bounds=bounds,
                            constraints=_to_new_constraints(cons, n),
                            options=dict(maxiter=maxit, gtol=1e-12,
                                         xtol=1e-14, verbose=0))
    if method == "SLSQP":
        return minimize(f, x0, jac=jac, method="SLSQP", bounds=bounds,
                        constraints=list(cons),
                        options=dict(maxiter=maxit, ftol=args.inner_ftol))
    raise ValueError(f"unknown NLP back end {method!r}")


def solver_ladder(args):
    """Primary back end first, then the remaining available ones."""
    prim = resolve_inner_method(args.inner_method)
    ladder = [prim]
    if getattr(args, "inner_fallback", True):
        for m in ("trust-constr", "ipopt", "SLSQP"):
            if m == "ipopt" and not have_ipopt():
                continue
            if m not in ladder:
                ladder.append(m)
    return ladder


def ball_constraint(center, Delta):
    """The trust-region ball as an old-style scipy inequality dict."""
    c0 = np.asarray(center, dtype=float)
    return {"type": "ineq",
            "fun": lambda x, c=c0, D=Delta: np.array(
                [D ** 2 - float(np.sum((np.asarray(x, float) - c) ** 2))]),
            "jac": lambda x, c=c0: (-2.0 * (np.asarray(x, float) - c))[None, :]}


def project_feasible(case, args, x, center=None, Delta=None):
    """Euclidean projection of x onto {bounds} n {case constraints} n {ball}.

    First clip to the box and rescale into the ball; if a case constraint is
    still violated, solve min ||z - x||^2 over the full feasible set (SLSQP,
    then trust-constr, from the clipped point and from the centre).  On
    nonlinearly constrained problems the steepest-descent ray can leave the
    feasible set immediately, so projecting (rather than discarding) trial
    points keeps the Cauchy safeguard alive.  If every attempt fails, the
    clipped point is returned and the caller filters it with case.feasible().
    """
    x = np.asarray(x, dtype=float)
    y = x.copy()
    if case.bounds is not None:
        lo = np.array([b[0] for b in case.bounds], dtype=float)
        hi = np.array([b[1] for b in case.bounds], dtype=float)
        y = np.clip(y, lo, hi)
    if center is not None and Delta is not None:
        c0 = np.asarray(center, dtype=float)
        d = y - c0
        nd = float(np.linalg.norm(d))
        if nd > Delta > 0:
            y = c0 + d * (Delta / nd)
    if case.feasible(y, args):
        return y
    cons = list(case.constraints(args))
    if center is not None and Delta is not None:
        cons.append(ball_constraint(center, Delta))
    if not cons:
        return y
    starts = [y] if center is None else [y, np.asarray(center, float)]
    for x_start in starts:
        for m in ("SLSQP", "trust-constr"):
            try:
                r = nlp_minimize(lambda z: float(np.sum((z - x) ** 2)),
                                 x_start,
                                 lambda z: 2.0 * (z - x),
                                 case.bounds, cons, m,
                                 _shallow(args, inner_iters=min(
                                     100, int(args.inner_iters))))
                z = np.asarray(r.x, dtype=float)
            except Exception:
                continue
            if case.feasible(z, args):
                return z
    return y                              # projection failed: caller filters


class _shallow:
    """Lightweight argparse.Namespace override used for nested solves."""
    def __init__(self, base, **over):
        self._b, self._o = base, over

    def __getattr__(self, k):
        if k in ("_b", "_o"):
            raise AttributeError(k)
        return self._o[k] if k in self._o else getattr(self._b, k)


# --------------------------------------------------------------------------
# trust-region subproblem: classical NLP solver + Cauchy safeguard
# --------------------------------------------------------------------------
def solve_subproblem(case, net, c_k, Delta, args, device, k=0):
    """min m_k(c) = J_theta(c)  s.t.  ||c-c_k||_2 <= Delta, case constraints.

    m_k is the objective THROUGH the PINN (a nonlinear surrogate, not a
    quadratic model).  Gradients are exact (autodiff).  Returns
    (c_cand, pred, info).

    The solve runs down a LADDER of NLP back ends.  If the primary back
    end returns no predicted decrease the next back end is tried from a
    deterministically perturbed feasible start, and the Cauchy safeguard
    projects (rather than discards) infeasible trial points.
    """
    cache = {}
    c_k = np.asarray(c_k, dtype=float)

    def fun_and_grad(x):
        x = np.asarray(x, dtype=float)
        key = x.tobytes()
        if key not in cache:
            out = case.certify(net, x, args)
            cache[key] = (float(out["J"]), np.asarray(out["g"], dtype=float))
        return cache[key]

    def f(x):
        return fun_and_grad(x)[0]

    def jac(x):
        return fun_and_grad(x)[1]

    m_center, g_center = fun_and_grad(c_k)

    cons = list(case.constraints(args))
    cons.append(ball_constraint(c_k, Delta))

    # ---- back-end ladder --------------------------------------------------
    ladder = solver_ladder(args)
    rng = np.random.default_rng(int(args.seed) * 1000003 + int(k))
    best_c, best_m, used_method = c_k.copy(), m_center, None
    notes, nit, status = [], -1, None
    x_start = c_k.copy()
    for rung, method in enumerate(ladder):
        rung_nit, rung_status = -1, None
        try:
            res = nlp_minimize(f, x_start, jac, case.bounds, cons, method, args)
            x_nlp = np.asarray(res.x, dtype=float)
            rung_nit = int(getattr(res, "nit", -1))
            rung_status = getattr(res, "status", None)
        except Exception as exc:                       # noqa: BLE001
            notes.append(f"{method}:exception:{type(exc).__name__}")
            x_nlp = None
        if nit < 0:                       # keep the first rung's counters as
            nit, status = rung_nit, rung_status      # the default diagnostic
        if x_nlp is not None:
            if not case.feasible(x_nlp, args):
                x_nlp = project_feasible(case, args, x_nlp, c_k, Delta)
            if case.feasible(x_nlp, args):
                m_nlp = f(x_nlp)
                if m_nlp < best_m:
                    best_c, best_m, used_method = x_nlp, m_nlp, method
                    nit, status = rung_nit, rung_status   # report the WINNER
            else:
                notes.append(f"{method}:infeasible")
        if best_m < m_center:
            break                                       # got a decrease: stop
        notes.append(f"{method}:no-decrease")
        if rung + 1 < len(ladder):                      # perturbed restart
            d = rng.standard_normal(c_k.size)
            d /= max(np.linalg.norm(d), 1e-300)
            x_start = project_feasible(case, args,
                                       c_k + 0.25 * Delta * d, c_k, Delta)
            if not case.feasible(x_start, args):
                x_start = c_k.copy()

    # ---- Cauchy safeguard: generalized Cauchy point along -g, PROJECTED onto
    # the feasible set and the ball.  This makes the fraction-of-Cauchy-
    # decrease condition hold regardless of what the NLP solver returned.
    # (For general NONLINEAR constraints this is a feasible-point safeguard
    # rather than the exact generalized Cauchy point; the convergence theory
    # covers the convex-constraint case -- see paper.)
    used_cauchy = False
    ng = float(np.linalg.norm(g_center))
    if ng > 0:
        for t in np.linspace(0.0, 1.0, args.cauchy_pts)[1:]:
            x = c_k - t * Delta * g_center / ng
            x = project_feasible(case, args, x, c_k, Delta)
            if not case.feasible(x, args):
                continue
            mx = f(x)
            if mx < best_m:
                best_c, best_m, used_cauchy = x, mx, True

    pred = m_center - best_m
    if pred <= 0:
        notes.append("pred<=0")
    return best_c, float(pred), dict(
        m_center=m_center, nlp_status=status, nlp_nit=nit,
        used_cauchy=bool(used_cauchy),
        nlp_method=(used_method or ladder[0]),
        n_rungs=len(ladder), fallback_used=bool(used_method not in (None,
                                                                   ladder[0])),
        notes=";".join(notes))


def criticality(case, c, g, Delta, args):
    """Projected-gradient criticality chi = ||P_feas(c-g) - c||.
    Falls back to ||g|| when the feasible set is all of R^p."""
    if case.bounds is None and not case.constraints(args):
        return float(np.linalg.norm(g))
    x = project_feasible(case, args,
                         np.asarray(c, float) - np.asarray(g, float))
    return float(np.linalg.norm(x - np.asarray(c, float)))


# --------------------------------------------------------------------------
# main loop
# --------------------------------------------------------------------------
def run_cpitr(case, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    print(f"[cfg] case={case.name} p={case.p} device={device} "
          f"outdir={args.outdir}", flush=True)

    eta1, eta2 = args.eta1, args.eta2
    gsh, gex = args.gamma_shrink, args.gamma_expand
    kg = kJ = (1 - eta2) / 4.0                    # theory-pinned smallness

    net = case.build_net(args, device)
    n_par = sum(q.numel() for q in net.parameters())
    print(f"[net] width={args.width} depth={args.depth} "
          f"trainable parameters={n_par:,}", flush=True)
    t0 = time.time()
    print("[offline] training parametric PINN ...", flush=True)
    t_off = time.time()
    train_offline(case, net, args, device)
    t_off = time.time() - t_off

    if hasattr(case, "select_start"):
        c_k = np.asarray(case.select_start(net, args, device), dtype=float)
        print(f"[start] selected initial control, |c0|={np.linalg.norm(c_k):.4f}",
              flush=True)
    else:
        c_k = np.array(case.c0, dtype=float)
    Delta = args.delta0
    rows, status = [], "max_iters"
    certified_run = True          # a-priori: gates held at every iterate
    stall_iters = []              # iterates where a gate stalled
    best = dict(bound=float("inf"), k=-1, point=None)
    streak, prev_eta_g, prev_deficit = 0, None, None
    last_accepted = False
    curv_max = None               # running max observed curvature (gate scale)
    pred_zero_iters = []          # iterates where the subproblem gave no decrease
    fallback_iters = []           # iterates rescued by a non-primary back end
    # ---- terminal-refinement and noise-rejection state -------------------
    in_terminal_refine = False    # refine-only mode active
    tr_eta_hist = []              # eta_g history inside terminal refinement
    terminal_refine_iters = []
    noise_retries = 0             # consecutive noise rejections
    noise_reject_iters = []
    mode = "tr"
    print(f"[nlp] inner solver: requested={args.inner_method} -> "
          f"ladder={solver_ladder(args)}"
          f"{'' if have_ipopt() else '  (cyipopt not installed)'}", flush=True)

    for k in range(args.max_iters):
        it_t = time.time()
        c = case.certify(net, c_k, args)
        chi = criticality(case, c_k, c["g"], Delta, args)
        S, S_src = gate_scale(c, args, curv_max)

        # ---------------- gradient gate (Carter) ---------------------------
        # ---- gate demand, FLOORED at kappa_g*tol*S -----------------------
        # Rationale: the Carter condition kappa_g*min(chi,Delta) drives chi->0
        # asymptotically, but as chi->0 it demands UNLIMITED relative accuracy,
        # while the terminal certificate only needs eta_g ~ tol (absolute).
        # Near convergence the gate therefore becomes strictly harder than the
        # goal and can block a certificate that is otherwise within reach.
        # Flooring the demand yields convergence to TOL-CRITICALITY instead of
        # chi -> 0, which is all a finite-tolerance run ever claims.
        # The floor is scaled by the curvature scale S (see gate_scale());
        # --gate_scale_mode abs gives S = 1, i.e. the absolute floor.
        def gate_thr(chi_, D_, S_):
            return max(kg * min(max(chi_, 1e-16), D_), kg * args.tol * S_)

        rounds, stall = 0, False
        while (c["eta_g"] > gate_thr(chi, Delta, S)
               and rounds < args.max_refine_rounds):
            refine_at(case, net, c_k, args, device)
            c = case.certify(net, c_k, args)
            chi = criticality(case, c_k, c["g"], Delta, args)
            S, S_src = gate_scale(c, args, curv_max)
            rounds += 1
            if args.verbose_gates:
                thr_r = gate_thr(chi, Delta, S)
                print(f"      [k={k}] grad-gate round {rounds}/"
                      f"{args.max_refine_rounds}: eta_g={c['eta_g']:.3e} "
                      f"target={thr_r:.3e} deficit={c['eta_g']/max(thr_r,1e-300):.1f}"
                      f" S={S:.3e}  ({time.time()-it_t:.0f}s)", flush=True)
        # ---- symmetric scheduler: the gate refines only when eta_g exceeds
        # the demand; when eta_g >= sched_ratio*chi the certified gap
        # d ~ (chi+eta_g)/mu is NOISE-dominated, so one bounded extra
        # refinement round is worth more than a TR step.
        if (args.sched_extra_rounds > 0 and rounds < args.max_refine_rounds
                and c["eta_g"] <= gate_thr(chi, Delta, S)
                and c["eta_g"] >= args.sched_ratio * max(chi, 1e-16)):
            for _ in range(min(args.sched_extra_rounds,
                               args.max_refine_rounds - rounds)):
                refine_at(case, net, c_k, args, device)
                c = case.certify(net, c_k, args)
                chi = criticality(case, c_k, c["g"], Delta, args)
                S, S_src = gate_scale(c, args, curv_max)
                rounds += 1
                if args.verbose_gates:
                    print(f"      [k={k}] sched round: eta_g={c['eta_g']:.3e}"
                          f" chi={chi:.3e}", flush=True)
                if c["eta_g"] < args.sched_ratio * chi:
                    break

        if c["eta_g"] > gate_thr(chi, Delta, S):
            stall = True

        # ---------------- ONLINE OPTIMALITY GAP (constant-Hessian cases) ---
        # For affine-state cases H is constant, so
        #   d_k = (sharp gap bound at) 2*(chi_theta+eta_g)/mu_hat
        # is a per-iterate certified radius around c_k containing c*.
        #   (a) Delta cap: stepping beyond d_k overshoots the certified
        #       location of c*; harmless since d_k >= 2*chi/mu exceeds the
        #       accept-at-small-radius threshold ~ chi/(L+kappa_H).
        #   (b) gap stop: terminate once d_k <= --gap_target, the
        #       design-space guarantee the user actually asked for.
        # Nonlinear-Hessian cases are skipped per-iterate (M_H probe costs
        # p extra certifications); they get the gap at termination.
        gap_k = None
        if (args.gap_target > 0 or args.gap_cap_delta) \
                and c.get("H_theta") is not None \
                and c.get("hessian_constant", True):
            # case/c_k are passed so the informativeness guard has the design
            # space to compare against (net stays None: no M_H probe here).
            gap_k = certify_gap(c, args, chi, case=case, c=c_k)
            if gap_k is not None and gap_k.get("gap_certified"):
                d_k = gap_k["dist_to_optimizer"]
                if args.gap_cap_delta and d_k < Delta:
                    print(f"      [gap] Delta cap: {Delta:.3e} -> "
                          f"{d_k:.3e} (certified ||c-c*|| radius)",
                          flush=True)
                    Delta = max(d_k, 10 * args.delta_min)
                if 0 < args.gap_target and d_k <= args.gap_target:
                    status = "gap_target_reached"
                    best = dict(k=k, point=c_k.copy(),
                                bound=chi + c["eta_g"])
                    print(f"[k={k}] GAP TARGET REACHED: certified "
                          f"||c-c*|| <= {d_k:.4e} <= "
                          f"{args.gap_target:.1e}", flush=True)
                    rows.append(_row(k, c_k, Delta, c, chi, 0.0, 1, 0.0,
                                     rounds, stall, float("nan"), it_t,
                                     case, S=S))
                    break

        # ---------------- best certified iterate ---------------------------
        # SHARP terminal bound (factor 1, not 2): P_C is 1-Lipschitz, so
        #   |chi_theta - chi| <= ||g_theta - grad Jhat|| <= eta_g,
        # hence chi_theta + eta_g <= tol  =>  TRUE chi <= tol.
        bound_k = chi + c["eta_g"]
        if bound_k < best["bound"]:
            best.update(bound=bound_k, k=k, point=list(map(float, c_k)),
                        chi=chi, eta_g=c["eta_g"])
            torch.save(net.state_dict(),
                       os.path.join(args.outdir, "model_best.pt"))

        # ---------------- terminations --------------------------------------
        if bound_k <= args.tol:
            status = "certified_critical"
            rows.append(_row(k, c_k, Delta, c, chi, float("nan"), 1, 0.0,
                             rounds, stall, float("nan"), it_t, case, S=S))
            print(f"[k={k}] CERTIFIED STOP: chi+eta_g={bound_k:.3e}",
                  flush=True)
            break
        # ---- OPTIONAL scale-relative stop (off by default) -----------------
        # Reported under its OWN flag; it is a different claim from the
        # absolute certificate and is never conflated with it.
        if args.rel_tol > 0 and bound_k <= args.rel_tol * S:
            status = "certified_critical_relative"
            rows.append(_row(k, c_k, Delta, c, chi, float("nan"), 1, 0.0,
                             rounds, stall, float("nan"), it_t, case, S=S))
            print(f"[k={k}] RELATIVE CERTIFIED STOP: chi+eta_g={bound_k:.3e} "
                  f"<= rel_tol*S = {args.rel_tol:.2e}*{S:.3e} "
                  f"= {args.rel_tol*S:.3e}  (absolute tol {args.tol:.1e} "
                  f"{'MET' if bound_k <= args.tol else 'NOT met'})",
                  flush=True)
            break
        if stall:
            certified_run = False
            stall_iters.append(k)

        # ---------------- TERMINAL REFINEMENT MODE -------------------------
        # If chi is already comfortably below tol, the certificate is being
        # held up by eta_g ALONE.  Trust-region steps cannot reduce eta_g --
        # only refinement can -- so stepping here is wasted work.  Switch to
        # a refine-only mode.
        # The mode is re-evaluated every iteration and released again if
        # refinement pushes chi back above the threshold, which does happen:
        # refining moves the surrogate gradient, hence chi.
        chi_small = chi <= args.terminal_refine_chi_frac * args.tol
        if args.terminal_refine:
            if should_terminal_refine(chi, c["eta_g"], args.tol,
                                      args.terminal_refine_chi_frac):
                if not in_terminal_refine:
                    print(f"[k={k}] -> TERMINAL REFINEMENT: chi={chi:.3e} is "
                          f"{chi/args.tol:.2f}x tol, so only eta_g blocks the "
                          f"certificate.  Need eta_g <= tol-chi = "
                          f"{args.tol - chi:.3e} (now {c['eta_g']:.3e}, "
                          f"factor {c['eta_g']/max(args.tol-chi,1e-300):.2f}). "
                          f"No further TR steps.", flush=True)
                    tr_eta_hist = []
                in_terminal_refine = True
            elif in_terminal_refine and not chi_small:
                print(f"[k={k}] <- leaving terminal refinement: chi rose to "
                      f"{chi:.3e} ({chi/args.tol:.2f}x tol); resuming TR "
                      f"steps", flush=True)
                in_terminal_refine = False

        if in_terminal_refine:
            mode = "refine"
            terminal_refine_iters.append(k)
            tr_eta_hist.append(float(c["eta_g"]))
            need = args.tol - chi
            for _ in range(max(1, args.terminal_refine_rounds)):
                refine_at(case, net, c_k, args, device)
            c = case.certify(net, c_k, args)
            chi = criticality(case, c_k, c["g"], Delta, args)
            S, S_src = gate_scale(c, args, curv_max)
            print(f"[k={k}] refine-only: eta_g={c['eta_g']:.3e} "
                  f"(target {max(args.tol - chi, 0.0):.3e}) chi={chi:.3e} "
                  f"bound={chi + c['eta_g']:.3e} "
                  f"({time.time()-it_t:.1f}s)", flush=True)
            rows.append(_row(k, c_k, Delta, c, chi, float("nan"), 0, 0.0,
                             rounds, stall, float("nan"), it_t, case, S=S,
                             mode="refine"))
            # ---- plateau test: is refinement still buying anything? -------
            pat = max(1, args.terminal_refine_patience)
            if len(tr_eta_hist) > pat:
                old, new = tr_eta_hist[-(pat + 1)], float(c["eta_g"])
                gain = (old - new) / max(old, 1e-300)
                if gain < args.terminal_refine_min_gain:
                    status = "eta_g_plateau"
                    print(f"[k={k}] TERMINATE: eta_g plateau -- {gain:.2%} "
                          f"relative gain over the last {pat} refinement "
                          f"iterations (threshold "
                          f"{args.terminal_refine_min_gain:.2%}); eta_g="
                          f"{new:.3e} vs required {max(need,0.0):.3e}. "
                          f"This is a surrogate CAPACITY limit: widen the "
                          f"network or sharpen the certificate constants.",
                          flush=True)
                    break
            continue                       # no subproblem in this mode
        mode = "tr"
        # ---- futility test: projected iterations to close the gradient gate ---
        # The gate demands eta_g <= thr = kappa_g*min(chi,Delta).  Let
        #   deficit d = eta_g/thr           (how many times too large)
        #   ratio   q = eta_g_k/eta_g_{k-1} (observed per-iteration progress)
        # If q >= 1 refinement is losing outright (n_close = inf).  If q < 1 the
        # gate closes after n_close = ln(d)/ln(1/q) further iterations at the
        # current productivity.  Terminating when n_close exceeds the budget
        # covers BOTH stall modes: the Delta-binding losing race (q >= 1) and
        # the chi-binding slow grind (q = 0.99, d = 40 => n_close ~ 370).
        thr = gate_thr(chi, Delta, S)
        deficit = c["eta_g"] / max(thr, 1e-300)
        if stall and prev_eta_g is not None and deficit > 1.0:
            q = c["eta_g"] / max(prev_eta_g, 1e-300)
            n_close = (float("inf") if q >= 1.0
                       else math.log(deficit) / math.log(1.0 / q))
        else:
            n_close = 0.0
        prev_eta_g = c["eta_g"]
        # progress in the iterate resets the counter: we only declare futility
        # while the optimizer is standing still with an unmeetable gate.
        if last_accepted or not stall:
            streak = 0
        elif n_close > args.max_close_iters:
            streak += 1
        else:
            streak = 0
        prev_deficit = deficit
        # ---- design-space-anchored radius floor, split verdict ------------
        dmin_eff = effective_delta_min(args, case, c_k)
        if Delta < dmin_eff:
            if chi_small:
                # BENIGN: theory has Delta -> 0 exactly when criticality
                # -> 0.  Stepping is finished; only eta_g remains.  With
                # --terminal_refine on we never reach here.
                status = "radius_collapse_critical"
                print(f"[k={k}] TERMINATE: Delta={Delta:.2e} < "
                      f"{dmin_eff:.2e} with chi={chi:.3e} already "
                      f"{chi/args.tol:.2f}x tol -- stepping is finished and "
                      f"only eta_g ({c['eta_g']:.3e}) blocks the "
                      f"certificate.  Re-run with --terminal_refine to "
                      f"spend this budget on refinement instead.",
                      flush=True)
            else:
                # PATHOLOGICAL: theory keeps Delta bounded below while
                # criticality is bounded away from zero, so a hypothesis is
                # broken -- typically eta_J exceeding the available gain.
                status = "radius_collapse_stalled"
                print(f"[k={k}] TERMINATE: Delta={Delta:.2e} < "
                      f"{dmin_eff:.2e} while chi={chi:.3e} is still "
                      f"{chi/args.tol:.1f}x tol.  The OPTIMIZER stalled, not "
                      f"the surrogate: eta_g={c['eta_g']:.3e} is fine.  "
                      f"Suspect eta_J vs the available decrease.",
                      flush=True)
            print(f"        best bound {best['bound']:.3e} (k={best['k']})",
                  flush=True)
            break
        # ---- graceful wall-clock budget (--max_hours, 0 = off) -------------
        # An externally killed run loses its outputs, and the best certified
        # iterate is only returned if the loop exits normally.  This gives a
        # clean exit with all outputs written.
        if args.max_hours > 0 and (time.time() - t0) > args.max_hours * 3600:
            status = "time_budget"
            print(f"[k={k}] TERMINATE: wall-clock budget "
                  f"{args.max_hours:g} h exhausted; best certified bound "
                  f"{best['bound']:.3e} at k={best['k']}", flush=True)
            break
        if streak >= args.stall_patience:
            status = "certification_futile"
            print(f"[k={k}] TERMINATE: gate unreachable -- deficit "
                  f"d={deficit:.1f}, projected {n_close:.0f} more iterations "
                  f"at current refinement productivity (limit "
                  f"{args.max_close_iters}); best certified bound "
                  f"{best['bound']:.3e} at k={best['k']}", flush=True)
            break

        # ---------------- subproblem ---------------------------------------
        c_cand, pred, info = solve_subproblem(case, net, c_k, Delta, args,
                                              device, k=k)
        if info.get("fallback_used"):
            fallback_iters.append(k)
            print(f"      [k={k}] inner-solver fallback: primary back end "
                  f"gave no decrease; used {info['nlp_method']} "
                  f"({info['notes']})", flush=True)
        if pred <= 0:
            # The whole ladder AND the projected Cauchy scan failed to find
            # a feasible decrease: record it (pred_zero_iters), shrink Delta
            # and refine.
            pred_zero_iters.append(k)
            Delta *= gsh
            print(f"      [k={k}] no predicted decrease from any back end "
                  f"({info['notes']}); shrinking Delta to {Delta:.3e} and "
                  f"refining", flush=True)
            refine_at(case, net, c_k, args, device)
            rows.append(_row(k, c_k, Delta, c, chi, float("nan"), 0, pred,
                             rounds, stall, float("nan"), it_t, case, S=S,
                             info=info))
            continue

        # ---------------- candidate model + objective gate -----------------
        net_cand = copy.deepcopy(net)
        net_cand._ref_state = None            # fresh optimizer for the copy
        refine_at(case, net_cand, c_cand, args, device)
        cc = case.certify(net_cand, c_cand, args)
        jr = 0
        while (max(c["eta_J"], cc["eta_J"]) > kJ * pred
               and jr < args.max_refine_rounds):
            if c["eta_J"] > kJ * pred:
                refine_at(case, net, c_k, args, device)
                c = case.certify(net, c_k, args)
            if cc["eta_J"] > kJ * pred:
                refine_at(case, net_cand, c_cand, args, device)
                cc = case.certify(net_cand, c_cand, args)
            jr += 1
            if args.verbose_gates:
                print(f"      [k={k}] obj-gate round {jr}/"
                      f"{args.max_refine_rounds}: eta_J="
                      f"{max(c['eta_J'], cc['eta_J']):.3e} "
                      f"target={kJ*pred:.3e}  ({time.time()-it_t:.0f}s)",
                      flush=True)
        if max(c["eta_J"], cc["eta_J"]) > kJ * max(pred, 1e-16):
            certified_run = False
            if k not in stall_iters:
                stall_iters.append(k)

        # ---------------- pessimistic acceptance ---------------------------
        # ared_raw is the decrease the SURROGATE itself reports; ared_lo is
        # that decrease after subtracting both objective certificates, i.e.
        # the decrease we can PROVE.  Acceptance uses ared_lo (so accepting
        # guarantees true descent), but the two ratios together tell us WHY
        # a step was rejected (see classify_rejection).
        ared_raw = c["J"] - cc["J"]
        ared_lo = ared_raw - c["eta_J"] - cc["eta_J"]
        rho, rho_raw, noise_reject = classify_rejection(
            ared_raw, c["eta_J"], cc["eta_J"], pred, eta1)
        step = np.linalg.norm(np.asarray(c_cand) - np.asarray(c_k))
        curv = float(np.linalg.norm(np.asarray(cc["g"]) - np.asarray(c["g"]))
                     / max(step, 1e-16))
        if np.isfinite(curv) and curv > 0:
            curv_max = curv if curv_max is None else max(curv_max, curv)
        acc = int(rho >= eta1)
        last_accepted = bool(acc)
        # ---- noise rejection vs model rejection ---------------------------
        # The surrogate delivered the predicted decrease (rho_raw >= eta1)
        # but our certificate is too coarse to prove it (rho < eta1).  The
        # step is not bad -- the BOUND is.  Shrinking Delta here starts the
        # death spiral: smaller Delta -> smaller pred -> even more certainly
        # rejected.  Hold Delta and refine instead.
        noise_reject = bool(noise_reject and not acc)
        if acc:
            noise_retries = 0
            c_k, net = np.asarray(c_cand, float), net_cand
            Delta = Delta * gex if rho >= eta2 else Delta
        elif noise_reject and noise_retries < args.noise_retry:
            noise_retries += 1
            noise_reject_iters.append(k)
            print(f"      [k={k}] NOISE rejection ({noise_retries}/"
                  f"{args.noise_retry}): surrogate decrease "
                  f"{ared_raw:.3e} ~ pred {pred:.3e} (rho_raw="
                  f"{rho_raw:.2f}), but eta_J(c_k)+eta_J(c+)="
                  f"{c['eta_J'] + cc['eta_J']:.3e} eats it (rho={rho:.2f}). "
                  f"HOLDING Delta={Delta:.3e} and refining.", flush=True)
            refine_at(case, net, c_k, args, device)
        else:
            noise_retries = 0
            Delta *= gsh
            refine_at(case, net, c_k, args, device)

        rows.append(_row(k, c_k, Delta, c, chi, rho, acc, pred, rounds, stall,
                         curv, it_t, case, S=S, info=info, mode=mode,
                         rho_raw=rho_raw, noise_reject=noise_reject))
        print(f"[k={k:2d}] |c|={np.linalg.norm(c_k):8.4f} D={Delta:.2e} "
              f"chi={chi:.3e} eta_g={c['eta_g']:.3e} rho={rho: .3f} "
              f"acc={acc} nit={info['nlp_nit']} [{info['nlp_method']}] "
              f"({time.time()-it_t:.1f}s)", flush=True)

    wall = time.time() - t0

    # ----------------------------------------------------------------------
    # RETURN THE BEST CERTIFIED ITERATE.
    # The terminal iterate of a futile run is not the best point the run
    # found: it is merely the last one before the stopping rule fired, and
    # the trust-region tail can drift to a WORSE certified bound.  The a
    # posteriori certificate chi + eta_g <= tol is valid at ANY iterate, so
    # returning the argmin of the certified bound is both legitimate and
    # strictly better.  We restore the CONTROL and the network WEIGHTS that
    # produced that bound (model_best.pt was written at the same moment), and
    # everything downstream -- capacity probe, final certification, gap,
    # validation, figures -- is computed at the returned point.
    terminal_point = list(map(float, c_k))
    terminal_bound_at_stop = (float(rows[-1]["chi"] + rows[-1]["eta_g"])
                              if rows else None)
    returned = "terminal"
    best_path = os.path.join(args.outdir, "model_best.pt")
    if (getattr(args, "return_best", True)
            and status not in ("certified_critical",
                               "certified_critical_relative",
                               "gap_target_reached")
            and best["point"] is not None
            and terminal_bound_at_stop is not None
            and best["bound"] < terminal_bound_at_stop
            and os.path.exists(best_path)):
        try:
            net.load_state_dict(torch.load(best_path, map_location=device))
            net._ref_state = None      # weights changed: drop stale Adam state
            c_k = np.asarray(best["point"], dtype=float)
            returned = "best"
            print(f"[return] restoring BEST certified iterate k={best['k']}: "
                  f"bound {best['bound']:.3e} (terminal was "
                  f"{terminal_bound_at_stop:.3e}, factor "
                  f"{terminal_bound_at_stop/max(best['bound'],1e-300):.2f}x "
                  f"worse)", flush=True)
        except Exception as exc:                       # noqa: BLE001
            print(f"[return] could not restore best iterate "
                  f"({type(exc).__name__}); keeping the terminal one",
                  flush=True)
    # ---- CAPACITY PROBE (diagnostic; does not affect any certificate) -----
    # The refinement loop stops as soon as the FLOORED gate demand
    # max(kappa_g*min(chi,Delta), kappa_g*tol*S) is met, so eta_g at termination
    # measures the STOPPING RULE, not what the network could achieve.  To
    # measure capacity we refine a fixed extra budget at the final control and
    # record the best eta_g reached.  Reported separately as eta_g_probe.
    eta_g_probe = None
    if args.probe_rounds > 0:
        probe_net = copy.deepcopy(net)
        best_probe = case.certify(probe_net, c_k, args)["eta_g"]
        for pr in range(args.probe_rounds):
            refine_at(case, probe_net, c_k, args, device)
            e = case.certify(probe_net, c_k, args)["eta_g"]
            best_probe = min(best_probe, e)
            if args.verbose_gates:
                print(f"      [probe {pr+1}/{args.probe_rounds}] "
                      f"eta_g={e:.3e} best={best_probe:.3e}", flush=True)
        eta_g_probe = float(best_probe)
        print(f"[probe] attainable eta_g at final control: {eta_g_probe:.4e} "
              f"(gate floor was {kg*args.tol:.3e})", flush=True)
        del probe_net

    # ---- switch lazily-certified second-order cases on --------------------
    # The second-order block (H_theta/E) costs O(p) extra backward passes per
    # certify() call, and certify() is called many times per iteration inside
    # the gate loops.  Cases with lazy second-order certification therefore
    # assemble it only from here on, so the terminal certificate, the M_H
    # probes inside certify_gap() and the validation carry the block while
    # the loop above (and the capacity probe) ran at first-order cost.  Other
    # cases ignore the attribute; --hessian_every forces the block always.
    case.want_hessian = True
    cfin = case.certify(net, c_k, args)
    chi_fin = criticality(case, c_k, cfin["g"], Delta, args)
    S_fin, S_fin_src = gate_scale(cfin, args, curv_max)
    returned_bound = float(chi_fin + cfin["eta_g"])
    gap = certify_gap(cfin, args, chi_fin, case=case, net=net,
                      c=c_k)
    if gap is not None:
        if gap.get("gap_certified"):
            print(f"[gap] CERTIFIED  mu_hat={gap['mu_hat']:.4e} "
                  f"L_hat={gap['L_hat']:.4e}  ||c-c*|| <= "
                  f"{gap['dist_to_optimizer']:.4e}  [{gap['scope']}]  "
                  f"(= {gap['dist_relative']:.2%} of the design-space "
                  f"diameter)", flush=True)
        elif gap.get("gap_certified_unguarded"):
            print(f"[gap] VALID BUT UNINFORMATIVE: {gap['reason']}",
                  flush=True)
        else:
            print(f"[gap] no certificate: {gap['reason']}", flush=True)
    val = case.validate(net, c_k, args, device)
    # --- TWO-TIER GUARANTEE REPORTING ---------------------------------------
    # terminal_certificate (A POSTERIORI): the returned point satisfies
    #   chi_theta + eta_g <= tol, hence the TRUE criticality is below tol
    #   because |chi_theta - chi| <= eta_g (1-Lipschitz projection); the
    #   factor-2 variant chi + 2*eta_g is reported as *_conservative.  This is
    #   valid REGARDLESS of the iteration history, and is the guarantee that
    #   matters for the answer actually returned.
    # gates_held_all_iters (A PRIORI): the Carter/objective gates were met at
    #   EVERY iterate -- the hypothesis the global convergence proof consumes.
    #   A stall at a non-terminal iterate makes this false WITHOUT invalidating
    #   the terminal certificate, so the two are reported separately.
    summary = dict(case=case.name, p=case.p, status=status,
                   terminal_certificate=bool(status == "certified_critical"),
                   terminal_certificate_relative=bool(
                       status == "certified_critical_relative"),
                   gates_held_all_iters=bool(certified_run),
                   gate_stall_iters=stall_iters,
                   certified_run=bool(status == "certified_critical"),
                   c_final=list(map(float, c_k)),
                   terminal_bound=terminal_bound_at_stop,
                   terminal_bound_conservative=float(
                       rows[-1]["chi"] + 2 * rows[-1]["eta_g"]) if rows else None,
                   best_certified_bound=best["bound"], best_iter=best["k"],
                   best_point=(list(map(float, best["point"]))
                               if best["point"] is not None else None),
                   # --- which iterate is actually RETURNED ------------------
                   returned_iterate=returned,
                   returned_k=(int(best["k"]) if returned == "best"
                               else (int(rows[-1]["k"]) if rows else None)),
                   returned_bound=returned_bound,
                   returned_bound_conservative=float(chi_fin
                                                     + 2*cfin["eta_g"]),
                   terminal_point=terminal_point,
                   improvement_from_best_return=(
                       float(terminal_bound_at_stop / max(returned_bound,
                                                          1e-300))
                       if terminal_bound_at_stop is not None else None),
                   eta_g_final=cfin["eta_g"], eta_J_final=cfin["eta_J"],
                   chi_final=float(chi_fin),
                   # --- capacity-study fields --------------------------------
                   n_parameters=int(n_par), width=int(args.width),
                   depth=int(args.depth),
                   eta_g_floor=float(min(r["eta_g"] for r in rows))
                   if rows else None,
                   eta_J_floor=float(min(r["eta_J"] for r in rows))
                   if rows else None,
                   chi_min=float(min(r["chi"] for r in rows)) if rows else None,
                   offline_seconds=float(t_off),
                   sec_per_offline_epoch=float(t_off/max(args.offline_epochs,1)),
                   gate_stall_fraction=float(len(stall_iters)/max(len(rows),1)),
                   eta_g_probe=eta_g_probe,
                   # --- scale-relative gate ---------------------------------
                   gate_scale_mode=args.gate_scale_mode,
                   gate_scale_S_final=float(S_fin),
                   gate_scale_source=S_fin_src,
                   gate_scale_curv_max=(float(curv_max)
                                        if curv_max is not None else None),
                   gate_floor_value=float(kg*args.tol*S_fin),
                   gate_floor_value_absolute=float(kg*args.tol),
                   rel_tol=float(args.rel_tol),
                   # --- inner-solver diagnostics ----------------------------
                   inner_method_resolved=resolve_inner_method(
                       args.inner_method, warn=False),
                   inner_solver_ladder=solver_ladder(args),
                   ipopt_available=bool(bool(have_ipopt())),
                   pred_zero_iters=pred_zero_iters,
                   inner_fallback_iters=fallback_iters,
                   # --- guarded gap -----------------------------------------
                   gap_informative=(gap.get("gap_informative")
                                    if gap else None),
                   # --- objective-value gap ---------------------------------
                   objective_gap=(gap.get("objective_gap") if gap else None),
                   objective_gap_relative=(gap.get("objective_gap_relative")
                                           if gap else None),
                   objective_gap_informative=(
                       gap.get("objective_gap_informative") if gap else None),
                   # --- terminal refinement ---------------------------------
                   terminal_refine_iters=terminal_refine_iters,
                   terminal_refine_used=bool(terminal_refine_iters),
                   eta_g_required=float(max(args.tol - chi_fin, 0.0)),
                   eta_g_shortfall=(float(cfin["eta_g"]
                                          / max(args.tol - chi_fin, 1e-300))
                                    if chi_fin < args.tol else None),
                   # --- noise rejections ------------------------------------
                   noise_reject_iters=noise_reject_iters,
                   # --- design-space delta_min ------------------------------
                   delta_min_effective=float(effective_delta_min(args, case,
                                                                 c_k)),
                   delta_min_absolute=float(args.delta_min),
                   delta_final=float(Delta),
                   # --- control-basis caveat --------------------------------
                   control_basis=getattr(case, "basis_note", "unspecified"),
                   optimality_gap=gap,
                   iters=len(rows), accepts=int(sum(r["accepted"]
                                                    for r in rows)),
                   wall_seconds=wall,
                   constants=dict(eta1=eta1, eta2=eta2, kappa_g=kg,
                                  kappa_J=kJ, tol=args.tol,
                                  inner_method=args.inner_method,
                                  inner_method_resolved=resolve_inner_method(
                                      args.inner_method, warn=False)),
                   validation=val, args=vars(args))
    with open(os.path.join(args.outdir, "summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2, default=float)
    if rows:
        with open(os.path.join(args.outdir, "log.csv"), "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    torch.save(net.state_dict(), os.path.join(args.outdir, "model_final.pt"))
    _plot(rows, args, case)
    case.extra_plots(net, c_k, args, device, args.outdir)
    print(json.dumps({k: v for k, v in summary.items() if k != "args"},
                     indent=2, default=float))
    return summary


def _row(k, c, Delta, cert, chi, rho, acc, pred, rounds, stall, curv, t0,
         case, S=1.0, info=None, mode="tr", rho_raw=float("nan"),
         noise_reject=False):
    info = info or {}
    r = dict(k=k, Delta=Delta, J_th=cert["J"], chi=chi, eta_g=cert["eta_g"],
             eta_J=cert["eta_J"], res=cert.get("res", float("nan")), rho=rho,
             accepted=acc, pred=pred, gate_rounds=rounds, stall=int(stall),
             curv=curv, t=time.time() - t0,
             # --- gate scale and inner-solver columns ------------------
             S=float(S),
             nlp=str(info.get("nlp_method", "")),
             nlp_fallback=int(bool(info.get("fallback_used", False))),
             pred_zero=int(pred is not None and pred <= 0),
             used_cauchy=int(bool(info.get("used_cauchy", False))),
             # --- terminal-refinement / noise-rejection columns --------
             mode=str(mode),                      # 'tr' or 'refine'
             rho_raw=float(rho_raw),              # ratio BEFORE eta_J
             noise_reject=int(bool(noise_reject)))
    for i in range(min(case.p, 20)):
        r[f"c{i+1}"] = float(np.asarray(c, float)[i])
    return r


def _plot(rows, args, case):
    if not rows:
        return
    ks = [r["k"] for r in rows]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for i in range(min(case.p, 8)):
        ax[0, 0].plot(ks, [r[f"c{i+1}"] for r in rows], "o-", ms=3,
                      label=f"c{i+1}")
    ax[0, 0].legend(fontsize=7, ncol=2)
    ax[0, 0].set_title(f"control trajectory (first "
                       f"{min(case.p,8)} of {case.p})")
    ax[0, 1].semilogy(ks, [max(r["chi"], 1e-18) for r in rows], "o-",
                      label=r"$\chi$")
    ax[0, 1].semilogy(ks, [max(r["eta_g"], 1e-18) for r in rows], "s-",
                      label=r"$\eta_g$")
    ax[0, 1].semilogy(ks, [r["Delta"] for r in rows], "^-",
                      label=r"$\Delta_k$")
    ax[0, 1].legend(); ax[0, 1].set_title("certified quantities")
    cols = ["g" if r["accepted"] else "r" for r in rows]
    ax[1, 0].bar(ks, [0 if (r["rho"] != r["rho"]) else max(r["rho"], -1.0)
                      for r in rows], color=cols)
    ax[1, 0].axhline(args.eta1, ls="--", c="k")
    ax[1, 0].axhline(args.eta2, ls=":", c="k")
    ax[1, 0].set_title(r"pessimistic $\hat\rho_k$ (clipped at $-1$)")
    ax[1, 1].semilogy(ks, [max(abs(r["J_th"]), 1e-18) for r in rows], "o-",
                      label=r"$J_\theta$")
    ax[1, 1].semilogy(ks, [max(r["eta_J"], 1e-18) for r in rows], "s-",
                      label=r"$\eta_J$")
    ax[1, 1].legend(); ax[1, 1].set_title("objective view")
    for a in ax.flat:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_trajectory.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
def base_parser(prog, outdir):
    import argparse
    p = argparse.ArgumentParser(prog=prog)
    p.add_argument("--outdir", default=outdir)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--offline_epochs", type=int, default=6000)
    p.add_argument("--refine_epochs", type=int, default=800)
    p.add_argument("--max_refine_rounds", type=int, default=10)
    p.add_argument("--lbfgs_steps", type=int, default=120,
                   help="L-BFGS polish iters per refinement call (0 disables)")
    p.add_argument("--n_col", type=int, default=1024)
    p.add_argument("--n_cert", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_ref", type=float, default=3e-4)
    p.add_argument("--lr_decay", type=float, default=0.97)
    p.add_argument("--lr_ref_min", type=float, default=1e-5,
                   help="floor on the annealed refinement learning rate. "
                        "Terminal refinement can run many rounds, and an "
                        "over-decayed lr would masquerade as an eta_g "
                        "plateau (i.e. as a capacity limit).")
    p.add_argument("--delta0", type=float, default=1.0)
    p.add_argument("--delta_min", type=float, default=1e-7,
                   help="ABSOLUTE floor on the TR radius (backstop). The "
                        "floor actually applied is delta_min_effective, see "
                        "--delta_min_mode.")
    # ---- design-space-anchored radius floor -------------------------------
    p.add_argument("--delta_min_mode", default="design",
                   choices=["design", "abs"],
                   help="'design' (default) anchors the TR-radius floor to "
                        "the design-space tolerance: Delta and --gap_target "
                        "are the same Euclidean norm on control "
                        "coefficients, so a run that calls 1e-2 converged "
                        "should not still be attempting 1e-7 steps.  'abs' "
                        "uses the absolute floor --delta_min only.")
    p.add_argument("--delta_min_frac", type=float, default=1e-2,
                   help="floor = this fraction of the anchor")
    p.add_argument("--delta_min_diam_frac", type=float, default=1e-3,
                   help="when --gap_target is 0 the anchor is this fraction "
                        "of the design-space diameter")
    # ---- terminal refinement mode -----------------------------------------
    p.add_argument("--terminal_refine", action="store_true", default=True,
                   help="when chi is already below "
                        "--terminal_refine_chi_frac*tol but chi+eta_g > tol, "
                        "stop taking TR steps and spend the budget refining "
                        "eta_g, which is the only thing that can still close "
                        "the certificate")
    p.add_argument("--no_terminal_refine", dest="terminal_refine",
                   action="store_false",
                   help="disable terminal refinement (keep taking TR steps)")
    p.add_argument("--terminal_refine_chi_frac", type=float, default=0.5,
                   help="enter refine-only mode when chi <= frac*tol")
    p.add_argument("--terminal_refine_rounds", type=int, default=4,
                   help="refinement calls per iteration in refine-only mode "
                        "(no subproblem is solved, so these are cheap)")
    p.add_argument("--terminal_refine_patience", type=int, default=3,
                   help="window of refine-only iterations used for the "
                        "plateau test")
    p.add_argument("--terminal_refine_min_gain", type=float, default=0.01,
                   help="relative eta_g gain over that window below which "
                        "refinement is declared plateaued (status "
                        "'eta_g_plateau')")
    # ---- noise-aware rejections -------------------------------------------
    p.add_argument("--noise_retry", type=int, default=3,
                   help="consecutive NOISE rejections (surrogate delivered "
                        "the predicted decrease but eta_J is too coarse to "
                        "prove it) during which Delta is HELD and the "
                        "surrogate refined instead of shrinking the radius. "
                        "0 disables (every rejection shrinks Delta).")
    p.add_argument("--tol", type=float, default=1e-4)
    # trust-region iteration cap
    p.add_argument("--max_iters", type=int, default=10)
    p.add_argument("--stall_patience", type=int, default=2,
                   help="consecutive futile iterations before terminating")
    p.add_argument("--max_close_iters", type=float, default=50.0,
                   help="projected iterations-to-close the gradient gate above "
                        "which refinement is declared futile")
    p.add_argument("--max_hours", type=float, default=0.0,
                   help="graceful per-case wall-clock budget in hours "
                        "(0 = off).  On expiry the loop exits with status "
                        "'time_budget', still returning the best certified "
                        "iterate and writing every output.  Recommended for "
                        "unattended runs.")
    p.add_argument("--eta1", type=float, default=0.1)
    p.add_argument("--eta2", type=float, default=0.75)
    p.add_argument("--gamma_shrink", type=float, default=0.5)
    p.add_argument("--gamma_expand", type=float, default=2.0)
    # ---- inner NLP solver ------------------------------------------------
    p.add_argument("--inner_method", default="auto",
                   choices=list(INNER_METHODS),
                   help="trust-region subproblem solver.  'auto' (default) = "
                        "IPOPT via cyipopt if importable, else scipy "
                        "trust-constr.  'ipopt', 'trust-constr' and 'SLSQP' "
                        "select a back end explicitly ('ipopt' falls back to "
                        "trust-constr when cyipopt is missing).")
    p.add_argument("--inner_fallback", action="store_true", default=True,
                   help="on pred<=0, retry the subproblem down the remaining "
                        "back ends from a perturbed feasible start")
    p.add_argument("--no_inner_fallback", dest="inner_fallback",
                   action="store_false")
    p.add_argument("--inner_iters", type=int, default=200)
    p.add_argument("--inner_ftol", type=float, default=1e-14)
    p.add_argument("--cauchy_pts", type=int, default=33)
    p.add_argument("--alpha", type=float, default=1e-2)
    p.add_argument("--gap_target", type=float, default=0.0,
                   help="stop when certified ||c-c*|| <= this (0 disables); "
                        "constant-Hessian cases only -- the design-space "
                        "stopping criterion")
    p.add_argument("--gap_cap_delta", action="store_true", default=True,
                   help="cap TR radius by the certified gap radius")
    p.add_argument("--no_gap_cap_delta", dest="gap_cap_delta",
                   action="store_false")
    # ---- guarded optimality gap -------------------------------------------
    p.add_argument("--gap_guard_frac", type=float, default=0.5,
                   help="a certified radius ||c-c*|| larger than this "
                        "fraction of the design-space diameter is reported as "
                        "gap_informative=False (and gap_certified=False): the "
                        "bound is valid but says nothing the feasible set did "
                        "not already say.  Set to a huge number to disable.")
    # ---- scale-relative gradient gate -------------------------------------
    p.add_argument("--gate_scale_mode", default="auto",
                   choices=["auto", "hessian", "curv", "abs"],
                   help="source of the gate-floor scale S: 'hessian' = "
                        "certified L_hat from H_theta/E, 'curv' = observed "
                        "curvature, 'auto' = hessian then curv, 'abs' = S=1 "
                        "(absolute floor).  S rescales ONLY the refinement "
                        "demand, never a certificate.")
    p.add_argument("--gate_scale_ref", type=float, default=1e-3,
                   help="reference curvature: S = clip(L_hat/ref, min, max). "
                        "The default 1e-3 is the curvature scale of the "
                        "Poisson case (C1), i.e. "
                        "the regime on which the absolute floor kappa_g*tol "
                        "was implicitly calibrated.  This is THE knob to "
                        "sweep if the gate looks mis-calibrated.")
    p.add_argument("--gate_scale_min", type=float, default=1e-1,
                   help="lower clip on S (never tighten the gate by more "
                        "than 10x relative to the absolute floor)")
    p.add_argument("--gate_scale_max", type=float, default=1e2,
                   help="upper clip on S (never loosen it by more than 100x); "
                        "binding for the heat case (C2), whose L_hat/ref "
                        "is ~170")
    p.add_argument("--rel_tol", type=float, default=0.0,
                   help="OPTIONAL scale-relative stop: terminate when "
                        "chi+eta_g <= rel_tol*S.  Reported separately as "
                        "terminal_certificate_relative; 0 disables.  The "
                        "absolute certificate chi+eta_g<=tol is unaffected.")
    # ---- which iterate is returned ----------------------------------------
    p.add_argument("--return_best", action="store_true", default=True,
                   help="when the run does not end certified, return the "
                        "iterate with the smallest certified bound (control "
                        "AND weights) instead of the terminal one")
    p.add_argument("--return_terminal", dest="return_best",
                   action="store_false",
                   help="always return the last iterate")
    p.add_argument("--sched_ratio", type=float, default=1.0,
                   help="extra refinement when eta_g >= ratio*chi")
    p.add_argument("--sched_extra_rounds", type=int, default=1,
                   help="max extra scheduler rounds per iteration (0=off)")
    p.add_argument("--cert_weighted_loss", action="store_true", default=True,
                   help="certificate-weighted training loss")
    p.add_argument("--flat_loss", dest="cert_weighted_loss",
                   action="store_false",
                   help="use the plain unweighted residual sum")
    p.add_argument("--probe_rounds", type=int, default=0,
                   help="extra refinement rounds at the final control to "
                        "measure the ATTAINABLE eta_g (capacity diagnostic; "
                        "0 disables). Does not affect any certificate.")
    p.add_argument("--hessian_every", action="store_true", default=False,
                   help="in cases with LAZY second-order certification "
                        "(case5_burgers_budget_gap.py): assemble H_theta/E "
                        "at EVERY "
                        "certify call instead of terminal-only.  Costs ~2p "
                        "extra backward passes per call.  NOTE: when on, the "
                        "scale-relative gate reads S from L_hat(H_theta,E) "
                        "instead of the observed curvature, which loosens "
                        "the gate if ||E||_2 is large.")
    p.add_argument("--mh_probe_step", type=float, default=1e-3,
                   help="relative step for the monitored M_H probe")
    p.add_argument("--mh_safety", type=float, default=2.0,
                   help="safety factor on the probed (monitored) M_H")
    p.add_argument("--verbose_gates", action="store_true", default=True,
                   help="print progress inside the refinement gate loops")
    p.add_argument("--quiet_gates", dest="verbose_gates", action="store_false")
    p.add_argument("--smoke", action="store_true")
    return p


def apply_smoke(args, parser=None, argv=None):
    """Shrink budgets for a fast end-to-end pipeline check.

    Explicit command-line flags WIN over smoke defaults: only settings not
    passed on the command line are overridden."""
    if not args.smoke:
        return args
    import sys
    argv = sys.argv[1:] if argv is None else argv
    given = {a.lstrip("-").replace("-", "_") for a in argv if a.startswith("--")}
    smoke = dict(width=32, depth=3, offline_epochs=400, refine_epochs=60,
                 lbfgs_steps=20,
                 n_col=256, n_cert=min(getattr(args, "n_cert", 24), 24),
                 max_iters=4, inner_iters=40, max_refine_rounds=2)
    for k, v in smoke.items():
        if k not in given:
            setattr(args, k, v)
    return args
