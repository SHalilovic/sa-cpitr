#!/usr/bin/env python3
"""C6: offline optimality gap of the returned controls on the true feasible set.

The C6 runs certify feasibility and descent, but their criticality is
relative to the surrogate-defined inner set Cad_theta, which need not be
convex; no criticality or gap claim is made by the method.  For C6, however,
the exact solution map is available in closed form (the solver candidate
has residual zero; the state is piecewise polynomial in x and affine in c),
so the objective J is an exact convex quadratic in c,

    J(c) = J(c_ret) + g.(c - c_ret) + 1/2 (c - c_ret)^T H (c - c_ret),
    H = W^T diag(w) W + alpha I,

with W the exact sensitivities on the case's quadrature grid.  This script
bounds the gap J(c_ret) - min_{Cad} J of the returned control offline, which
is the optimality gap the paper reports for C6 (appendix on C6: verified
offline with the exact map, not a certificate of the method).  Two parts:

Primal check (c6_convex_gap.json, SA-CPITR point)
  (1) the exact reduced gradient and Hessian at c_ret;
  (2) the exact quadratic minimized by SLSQP over the NODE-RELAXED convex set
      (state constraint u <= u_max at 2001 nodes of Omega_sc = [0.4, 0.6],
      box, power ball).  The relaxation contains Cad, so its minimum is a
      lower bound on min_Cad J; the reported gap_bound = J(c_ret) - J_relaxed;
      the continuum supremum of the state at the relaxed minimizer is
      recorded (analysis/c6_continuum_check.py);
  (3) the exact projected criticality of c_ret relative to the node-relaxed
      convex set.

Dual bound (c6_convex_gap_dual.json for SA-CPITR, c6_convex_gap_dual_base.json
for the solver-free CPITR point)
  The value returned by a numerical optimizer can sit ABOVE the relaxed
  minimum by the solver tolerance, which would make the primal gap
  optimistic.  Weak duality removes that dependence: for any multipliers
  lambda >= 0 (state nodes), mu+, mu- >= 0 (box) and sigma >= 0 (power ball)
  the Lagrangian
      L(c) = J(c) + lambda^T (B c - u_max) + mu+^T (c - hi) + mu-^T (lo - c)
             + sigma (c^T c - P_max)
  satisfies min_c L <= min_{relaxed set} J <= min_Cad J, so
      gap_dual := J(c_ret) - min_c L  >=  J(c_ret) - min_Cad J
  for EVERY admissible multiplier vector, whatever produced it.  min_c L is
  explicit: Q = H + 2 sigma I, the minimizer solves a 10 x 10 system.
  Rounding is accounted for: with d_hat the computed minimizer and
  r = grad L(d_hat) its floating-point stationarity residual,
      min L = L(d_hat) - 1/2 r^T Q^{-1} r  >=  L(d_hat) - |r|^2 / (2 lambda_min(Q)),
  lambda_min(Q) >= alpha + 2 sigma > 0; gap_dual_rigorous uses the right-hand
  side.  Multipliers: the primal relaxed problem is solved first; a start
  comes from non-negative least squares on the KKT stationarity over its
  active set; the concave dual is then maximized by L-BFGS-B with
  non-negativity bounds (its gradient is the vector of constraint values at
  the Lagrangian minimizer).  These steps affect how TIGHT the bound is,
  never its validity.

What the gap is a gap of: J as the case class defines it, i.e. the tracking
integral evaluated by the case's fixed quadrature (the convention of every
objective value in the paper); the quadrature error of J itself is not part
of this bound.

CPU only (numpy/scipy), seconds; no optimization loop of the method and no
training.  SLSQP and L-BFGS-B are iterative, so values that depend on the
optimizer path (the primal relaxed value, the multipliers) can differ at
round-off level between SciPy versions; the validity of the dual bound does
not depend on them.

Usage (from the root of the supplement):

    python analysis/c6_convex_gap.py                        # primal check + both dual bounds
    python analysis/c6_convex_gap.py --parts dual --dual_arms sa
    python analysis/c6_convex_gap.py --parts dual --dual_arms frozen   # the frozen surrogate's point

Inputs : data/campaign/{sa_cpitr,cpitr,frozen}/case6_state_constraint/summary.json
Outputs: results/checks/c6_convex_gap.json, c6_convex_gap_dual.json,
         c6_convex_gap_dual_base.json (with --dual_arms frozen also
         c6_convex_gap_dual_frozen.json); the files of the same names in
         data/derived/checks/ are these outputs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize, nnls

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
for _p in (HERE, SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

U_MAX, S_LO, S_HI, P_MAX = 0.06, 0.4, 0.6, 64.0
NNODE = 2001            # state-constraint nodes on [S_LO, S_HI]
ACT_TOL = 1e-9          # active-set identification for the NNLS start
RUN = "case6_state_constraint"
# run folder of each arm label; "base" is the solver-free CPITR arm
ARM_DIR = {"sa": "sa_cpitr", "base": "cpitr", "frozen": "frozen"}


def load_summary(data, arm):
    return json.load(open(os.path.join(data, "campaign", ARM_DIR[arm], RUN, "summary.json")))


# ---------------------------------------------------------------- primal check
def primal_check(data):
    """Relaxed minimum by SLSQP, the primal gap bound and the exact criticality
    of the SA-CPITR point relative to the node-relaxed set."""
    from solvers.cases import C6StateConstraint
    from c6_continuum_check import exact_sup_state

    case = C6StateConstraint()
    s = load_summary(data, "sa")
    alpha = float(s.get("args", {}).get("alpha", case.alpha))
    case.alpha = alpha
    c_ret = np.array(s["c_final"], float)
    p = case.p

    # exact fields: states and sensitivities on the quadrature grid
    tang = case.tangents(c_ret)
    W = np.stack([t.u(case.x) for t in tang], 1)         # sensitivities (exact)
    ud = case.ud
    w2 = case._w

    # J = 1/2||u-u_d||^2 + alpha/2 |c|^2 (obj_w = 0.5 => the 1/2 convention)
    def Jq(c):
        u = case.state(c).u(case.x)
        return 0.5 * float(np.sum(w2 * (u - ud) ** 2)) + 0.5 * alpha * float(c @ c)

    grad = np.array([float(np.sum(w2 * (case.state(c_ret).u(case.x) - ud) * W[:, j]))
                     for j in range(p)]) + alpha * c_ret
    H = np.array([[float(np.sum(w2 * W[:, i] * W[:, j])) for j in range(p)]
                  for i in range(p)]) + alpha * np.eye(p)

    # fine node set for the state constraint (relaxation of the continuum set)
    xN = np.linspace(S_LO, S_HI, NNODE)
    BN = np.stack([case.state(np.eye(p)[k]).u(xN) for k in range(p)], 1)
    bounds = case.bounds

    def state_con(c):
        return U_MAX - BN @ c            # affine in c: exact

    cons = [{"type": "ineq", "fun": state_con, "jac": lambda c: -BN},
            {"type": "ineq", "fun": lambda c: np.array([P_MAX - c @ c]),
             "jac": lambda c: (-2.0 * c)[None, :]}]

    # (2) relaxed minimum: exact quadratic, high-precision SLSQP from c_ret
    res = minimize(Jq, c_ret, jac=lambda c: H @ (c - c_ret) + grad,
                   method="SLSQP", bounds=bounds, constraints=cons,
                   options=dict(maxiter=500, ftol=1e-16))
    # exact quadratic => evaluate J at the minimizer directly
    J_ret = Jq(c_ret)
    J_lb = Jq(res.x)
    gap = J_ret - J_lb

    # (3) exact projected criticality relative to the node-relaxed convex set
    proj = minimize(lambda c: 0.5 * float((c - (c_ret - grad)) @ (c - (c_ret - grad))),
                    c_ret, jac=lambda c: c - (c_ret - grad), method="SLSQP",
                    bounds=bounds, constraints=cons,
                    options=dict(maxiter=500, ftol=1e-18))
    chi_true = float(np.linalg.norm(proj.x - c_ret))

    # continuum check of the relaxed minimizer (is the relaxation tight?)
    sup_min, xstar, _ = exact_sup_state(case, res.x)

    out = dict(alpha=alpha, n_nodes=NNODE,
               J_ret=J_ret, J_relaxed_min=J_lb, gap_bound=gap,
               relaxed_min_continuum_sup=sup_min,
               relaxed_min_feasible_continuum=bool(sup_min <= U_MAX + 1e-12),
               chi_true_at_return=chi_true,
               solver_status=[bool(res.success), bool(proj.success)],
               c_relaxed_min=res.x.tolist())
    print("primal check (SA-CPITR point)")
    print(f"J(c_ret)                          = {J_ret:.10e}")
    print(f"relaxed min (lower bound on J*)   = {J_lb:.10e}")
    print(f"gap bound                         = {gap:.3e}")
    print(f"relaxed minimizer continuum sup   = {sup_min:.8f} "
          f"({'feasible' if out['relaxed_min_feasible_continuum'] else 'infeasible: relaxation strict'})")
    print(f"exact chi wrt the node-relaxed set at c_ret = {chi_true:.3e}  (tol = 1e-4)")
    return out


# ------------------------------------------------------------------ dual bound
def dual_bound(data, arm):
    """Certified upper bound on J(c_ret) - min_Cad J by weak duality."""
    from solvers.cases import C6StateConstraint

    case = C6StateConstraint()
    s = load_summary(data, arm)
    alpha = float(s.get("args", {}).get("alpha", case.alpha))
    case.alpha = alpha
    c_ret = np.array(s["c_final"], float)
    p = case.p

    # ---- exact quadratic J(c) = J_ret + g.(c-c_ret) + 1/2 (c-c_ret)^T H (c-c_ret)
    tang = case.tangents(c_ret)
    W = np.stack([t.u(case.x) for t in tang], 1)
    ud, w2 = case.ud, case._w

    def Jq(c):
        u = case.state(c).u(case.x)
        return 0.5 * float(np.sum(w2 * (u - ud) ** 2)) + 0.5 * alpha * float(c @ c)

    u_ret = case.state(c_ret).u(case.x)
    g = np.array([float(np.sum(w2 * (u_ret - ud) * W[:, j])) for j in range(p)]) \
        + alpha * c_ret
    H = np.array([[float(np.sum(w2 * W[:, i] * W[:, j])) for j in range(p)]
                  for i in range(p)]) + alpha * np.eye(p)
    J_ret = Jq(c_ret)

    def Jmodel(c):
        d = c - c_ret
        return J_ret + float(g @ d) + 0.5 * float(d @ H @ d)

    # the quadratic model must be J exactly (affine state): check at random points
    rng = np.random.default_rng(0)
    model_err = 0.0
    for _ in range(20):
        ct = c_ret + 0.5 * rng.standard_normal(p)
        model_err = max(model_err, abs(Jmodel(ct) - Jq(ct)) / max(1.0, abs(Jq(ct))))
    assert model_err < 1e-10, f"J is not the exact quadratic: rel err {model_err:.2e}"

    # ---- constraints of the node-relaxed convex set
    xN = np.linspace(S_LO, S_HI, NNODE)
    BN = np.stack([case.state(np.eye(p)[k]).u(xN) for k in range(p)], 1)  # state affine: exact
    lo = np.array([b[0] for b in case.bounds], float)
    hi = np.array([b[1] for b in case.bounds], float)

    cons = [{"type": "ineq", "fun": lambda c: U_MAX - BN @ c, "jac": lambda c: -BN},
            {"type": "ineq", "fun": lambda c: np.array([P_MAX - c @ c]),
             "jac": lambda c: (-2.0 * c)[None, :]}]

    # ---- (i) primal relaxed minimum (start for the multipliers, and for comparison)
    res = minimize(Jmodel, c_ret, jac=lambda c: H @ (c - c_ret) + g,
                   method="SLSQP", bounds=case.bounds, constraints=cons,
                   options=dict(maxiter=500, ftol=1e-16))
    c_p = res.x
    J_primal = Jmodel(c_p)

    # ---- dual function (explicit) -------------------------------------------
    # y = [lam (NNODE), mup (p), mum (p), sig (1)], all >= 0
    nl = NNODE

    def split(y):
        return y[:nl], y[nl:nl + p], y[nl + p:nl + 2 * p], float(y[-1])

    def lagr_min(y):
        """Exact minimizer d_hat of L over d = c - c_ret, and the pieces for the value."""
        lam, mup, mum, sig = split(y)
        Q = H + 2.0 * sig * np.eye(p)
        v = g + BN.T @ lam + mup - mum + 2.0 * sig * c_ret
        d = -np.linalg.solve(Q, v)
        return d, Q, v

    def lagr_value(y, d):
        lam, mup, mum, sig = split(y)
        c = c_ret + d
        return (Jmodel(c) + float(lam @ (BN @ c - U_MAX)) + float(mup @ (c - hi))
                + float(mum @ (lo - c)) + sig * (float(c @ c) - P_MAX))

    def dual(y):
        d, Q, v = lagr_min(y)
        return lagr_value(y, d)

    def dual_grad(y):
        d, _, _ = lagr_min(y)
        c = c_ret + d
        return np.concatenate([BN @ c - U_MAX, c - hi, lo - c, [float(c @ c) - P_MAX]])

    # ---- (ii) NNLS start from the KKT stationarity at the primal solution
    gp = H @ (c_p - c_ret) + g
    act_state = np.where(U_MAX - BN @ c_p <= ACT_TOL * max(1.0, U_MAX))[0]
    act_hi = np.where(hi - c_p <= ACT_TOL * np.maximum(1.0, np.abs(hi)))[0]
    act_lo = np.where(c_p - lo <= ACT_TOL * np.maximum(1.0, np.abs(lo)))[0]
    act_pow = (P_MAX - float(c_p @ c_p)) <= ACT_TOL * P_MAX
    cols = [BN[i] for i in act_state] + [np.eye(p)[i] for i in act_hi] \
        + [-np.eye(p)[i] for i in act_lo] + ([2.0 * c_p] if act_pow else [])
    y0 = np.zeros(nl + 2 * p + 1)
    kkt_res_nnls = float(np.linalg.norm(gp))
    if cols:
        Aact = np.stack(cols, 1)                     # gp + Aact @ m = 0, m >= 0
        m, rn = nnls(Aact, -gp)
        kkt_res_nnls = float(rn)
        k = 0
        for i in act_state:
            y0[i] = m[k]; k += 1
        for i in act_hi:
            y0[nl + i] = m[k]; k += 1
        for i in act_lo:
            y0[nl + p + i] = m[k]; k += 1
        if act_pow:
            y0[-1] = m[k]; k += 1
    dual_nnls = dual(y0)

    # ---- (iii) maximize the concave dual over y >= 0 (tightness only)
    opt = minimize(lambda y: -dual(y), y0, jac=lambda y: -dual_grad(y),
                   method="L-BFGS-B", bounds=[(0.0, None)] * y0.size,
                   options=dict(maxiter=5000, ftol=1e-18, gtol=1e-14))
    y = np.maximum(opt.x, 0.0)                       # bounds hold; clip defensively
    if dual(y) < dual_nnls:                          # never accept a worse start
        y = y0
    d_hat, Q, v = lagr_min(y)
    L_hat = lagr_value(y, d_hat)
    r = Q @ d_hat + v                                # stationarity residual (floating point)
    lam_min_Q = float(np.linalg.eigvalsh(Q)[0])
    assert lam_min_Q >= alpha + 2.0 * split(y)[3] - 1e-14
    round_slack = float(r @ r) / (2.0 * lam_min_Q)
    dual_rigorous = L_hat - round_slack               # >= min_d L up to rounding of L_hat itself
    gap_formula = J_ret - L_hat
    gap_rigorous = J_ret - dual_rigorous
    gap_primal = J_ret - J_primal

    lam, mup, mum, sig = split(y)
    out = dict(
        alpha=alpha, n_nodes=NNODE,
        J_ret=J_ret,
        J_relaxed_primal=J_primal, gap_primal=gap_primal,
        dual_value=L_hat, dual_value_rigorous=dual_rigorous,
        rounding_slack=round_slack, stationarity_residual_norm=float(np.linalg.norm(r)),
        lambda_min_Q=lam_min_Q,
        gap_dual=gap_formula, gap_dual_rigorous=gap_rigorous,
        duality_gap_primal_minus_dual=J_primal - L_hat,
        dual_nnls_start=dual_nnls, kkt_residual_nnls=kkt_res_nnls,
        n_active_state_nodes=int(len(act_state)), n_active_box=int(len(act_hi) + len(act_lo)),
        power_active=bool(act_pow),
        n_positive_state_multipliers=int(np.sum(lam > 0)),
        sum_state_multipliers=float(lam.sum()),
        box_multipliers_max=float(max(mup.max(), mum.max())),
        power_multiplier=sig,
        lbfgs_success=bool(opt.success), lbfgs_message=str(opt.message),
        primal_success=bool(res.success),
        model_rel_err=model_err,
        c_relaxed_min=c_p.tolist(),
        c_lagrangian_min=(c_ret + d_hat).tolist(),
    )
    print(f"dual bound ({arm} point)")
    print(f"J(c_ret)                      = {J_ret:.10e}")
    print(f"primal relaxed value (SLSQP)  = {J_primal:.10e}   gap_primal = {gap_primal:.4e}")
    print(f"dual value (NNLS start)       = {dual_nnls:.10e}")
    print(f"dual value (after L-BFGS-B)   = {L_hat:.10e}   gap_dual   = {gap_formula:.4e}")
    print(f"rounding slack |r|^2/(2 lmin) = {round_slack:.3e}  (|r| = {np.linalg.norm(r):.2e}, lmin(Q) = {lam_min_Q:.3e})")
    print(f"certified gap (weak duality)  = {gap_rigorous:.4e}")
    print(f"primal - dual                 = {J_primal - L_hat:.3e}")
    print(f"active state nodes {len(act_state)}, positive state multipliers {int(np.sum(lam > 0))}, "
          f"box active {len(act_hi) + len(act_lo)}, power active {act_pow}, sigma = {sig:.3e}")
    out["arm"] = arm
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement (holds campaign/)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "checks"), help="output folder")
    ap.add_argument("--parts", nargs="+", default=["primal", "dual"], choices=["primal", "dual"])
    ap.add_argument("--dual_arms", nargs="+", default=["sa", "base"], choices=list(ARM_DIR),
                    help="returned points for the dual bound: sa = SA-CPITR (c6_convex_gap_dual.json), "
                         "base = solver-free CPITR (c6_convex_gap_dual_base.json), "
                         "frozen = frozen surrogate (c6_convex_gap_dual_frozen.json)")
    A = ap.parse_args(argv)
    os.makedirs(A.out, exist_ok=True)
    outputs = []
    if "primal" in A.parts:
        outputs.append(("c6_convex_gap.json", primal_check(A.data)))
    if "dual" in A.parts:
        for arm in A.dual_arms:
            name = "c6_convex_gap_dual%s.json" % ("" if arm == "sa" else "_" + arm)
            outputs.append((name, dual_bound(A.data, arm)))
    for name, rec in outputs:
        path = os.path.join(A.out, name)
        json.dump(rec, open(path, "w"), indent=1)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
