#!/usr/bin/env python3
"""Audit of the theory against ground truth on the logged runs (C1-C6).

Inside the loop the certificates are evaluated on fixed quadrature grids,
not as continuum bounds.  This script checks, for the solver-free CPITR arm
and the SA-CPITR arm of every case, whether the conclusions the theory draws
from the certificates held on the runs, against the exact objective,
gradient and criticality at every logged control.  It produces the numbers
of the paper's audit figure and audit appendix (and of the certificate-
validity paragraph of the experiments).

Pure post-processing.  Inputs: the per-center ground truth of
analysis/ground_truth.py (exact J and chi at every center and at the
returned point, next to the logged surrogate value, certificates and
criticality), the run logs (log.csv: pred, rho, Delta, accepted, stall) and
the summaries.  No network, no torch, no optimization run; the only solver
calls are the C5 reference gradients of the two-convention check below.

Constants of the campaign: tol = 1e-4, eta_1 = 0.1, eta_2 = 0.75, beta = 1,
kappa_g = beta (1 - eta_2)/16, kappa_J = (1 - eta_2)/8.  Checks per case and
arm (cpitr = solver-free, sa = SA-CPITR):

  A  objective certificate valid at every center:
        |J_theta(c_k) - J(c_k)| <= eta_J(c_k);            margin = |.|/eta_J
  B  criticality transfer valid at every center (the conclusion of the
     certified-criticality theorem):
        |chi_theta(c_k) - chi(c_k)| <= eta_g(c_k);         margin = |.|/eta_g
     (C6: chi_theta is relative to the inner set Cad_theta, chi to the
      true set; reported, not asserted)
  C  true descent at every accepted step with pred_k > 0 (the guaranteed-
     descent theorem):  J(c_k) - J(c_{k+1}) >= eta_1 pred_k, and
     rho_true >= rho_hat (the certified ratio never exceeds the true ratio
     when the endpoint certificates are valid); J nonincreasing along the
     centers
  D  value gate with the TRUE endpoint errors at accepted steps:
        |J_theta - J| <= kappa_J pred_k at c_k and at c_{k+1}
     (the gate the theory needs, evaluated with the truth instead of the
      certificate)
  E  gradient gate audit at every center, demand
        tau_k = kappa_g max(min(chi_theta, Delta_k), tol):
     'cert' = eta_g <= tau_k (what the run saw), 'stall' = the log's flag
     (gate failing after refinement), 'transfer' = the exact
     |chi_theta - chi| <= tau_k (a NECESSARY condition for the true gradient
     error to meet the demand; the true gradient error itself is not logged,
     only its effect on chi)
  F  terminal claim at the returned point: chi(c_ret) <= tol, the returned
     bound against chi(c_ret) (effectivity), and for the runs that did not
     certify (iteration cap, futile) whether the returned point was
     nevertheless truly tol-critical
  G  whether the run's terminal certificate was an anchored one (summary
     flag; its exact re-evaluation is analysis/anchored_terminal_exact.py)

C5 convention.  The run imposes the equality constraint sum_k c_k w_k = 0
with w_k = the mean of B_k over the 192 midpoints of the certification grid
(the surrogate code's convention), whereas the exact coefficients are
int B_k dx; the two differ at O(h^2), so the returned control satisfies the
run's equality to 3e-17 and the exact one to 1.9e-5, and lies 7.4e-5 from
the exactly feasible set.  The ground-truth chi of analysis/ground_truth.py
projects onto the EXACT set and contains that offset.  The audit therefore
recomputes, at every C5 center, the exact gradient and chi on BOTH sets
(the run's, with the midpoint coefficients, and the exact one), uses the
run's set for the transfer and gate checks B and E (the run's chi_theta is
relative to that set), and reports the exact-set value and the
infeasibility |P(c) - c| alongside (F).

Usage (from the root of the supplement):

    python analysis/theory_audit.py
    python analysis/theory_audit.py --gt results/ground_truth     # after analysis/ground_truth.py

Inputs : data/derived/ground_truth/caseN.json,
         data/campaign/{cpitr,sa_cpitr}/<case>/{log.csv,summary.json},
         src/solvers/reference_optima.json (C5 problem constants)
Output : results/checks/theory_audit.json (a list with one record per case and
         arm); data/derived/checks/theory_audit.json is this output.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

TOL, ETA1, ETA2, BETA = 1e-4, 0.1, 0.75, 1.0
KG = BETA * (1 - ETA2) / 16
KJ = (1 - ETA2) / 8
RUN = {"case1": "case1_poisson2d_scalarA", "case2": "case2_heat1d_twoparam",
       "case3": "case3_semilinear1d", "case4": "case4_wave_spline",
       "case5": "case5_burgers_budget_gap", "case6": "case6_state_constraint"}
ARMDIR = {"cpitr": "cpitr", "sa": "sa_cpitr"}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def read_log(path):
    rows = list(csv.DictReader(open(path)))
    return [dict(k=int(float(r["k"])), pred=fnum(r.get("pred")), rho=fnum(r.get("rho")),
                 rho_raw=fnum(r.get("rho_raw")), Delta=fnum(r.get("Delta")),
                 acc=int(float(r.get("accepted") or 0)), stall=int(float(r.get("stall") or 0)),
                 eJ=fnum(r.get("eta_J")), eg=fnum(r.get("eta_g")), chi=fnum(r.get("chi")),
                 Jth=fnum(r.get("J_th"))) for r in rows]


def c5_chi_both(ref_path, centers):
    """C5: exact gradient at each center; chi on the exact feasible set and
    on the run's feasible set (equality with the midpoint-grid coefficients)."""
    from solvers.cases import ALL_CASES
    from solvers.reference_optima import SolveCounter
    from scipy.optimize import brentq
    ref = json.load(open(ref_path))["case5"]
    case = ALL_CASES["case5"](**ref["constants"])
    ctr = SolveCounter(case)
    w = case.wk
    lo = np.array([b[0] for b in case.bounds]); hi = np.array([b[1] for b in case.bounds])
    P_MAX = case.P_MAX

    from solvers.basis import bspline_basis
    xm = (np.arange(192) + 0.5) / 192                 # the surrogate code's certification midpoints
    w_run = bspline_basis(xm, case.p).mean(0)         # the run's equality coefficients (midpoint means)

    def proj(y, wv, rhs):
        # KKT of min 1/2|x-y|^2 s.t. wv.x = rhs, |x|^2 <= P_MAX (box inactive here, asserted)
        def x_of(sig):
            lam = (wv @ y - rhs) / (wv @ wv)
            return (y - lam * wv) / (1 + 2 * sig)
        x = x_of(0.0)
        if x @ x > P_MAX:
            sg = brentq(lambda t: x_of(t) @ x_of(t) - P_MAX, 0.0, 10.0, xtol=1e-18)
            x = x_of(sg)
        assert np.all(x >= lo - 1e-12) and np.all(x <= hi + 1e-12)
        return x

    out = []
    for c in centers:
        c = np.asarray(c, float)
        J, g = ctr.fun_and_grad(c)
        chi_exact = float(np.linalg.norm(proj(c - g, w, 0.0) - c))          # exact feasible set
        chi_shift = float(np.linalg.norm(proj(c - g, w_run, 0.0) - c))      # the run's feasible set (midpoint coefficients)
        infeas = float(np.linalg.norm(proj(c, w, 0.0) - c))
        out.append(dict(J=float(J), chi_exact=chi_exact, chi_shift=chi_shift,
                        infeas=infeas, eq_residual=float(w @ c), eq_residual_run=float(w_run @ c)))
    return out


def audit_arm(key, arm, data, gt_dir, ref_path):
    G = json.load(open(os.path.join(gt_dir, f"{key}.json")))
    A = G["arms"][arm]
    it = A["iters"]
    ret = A["ret"]
    run_dir = os.path.join(data, "campaign", ARMDIR[arm], RUN[key])
    log = read_log(os.path.join(run_dir, "log.csv"))
    S = json.load(open(os.path.join(run_dir, "summary.json")))
    assert len(log) == len(it), (key, arm, len(log), len(it))
    for a, b in zip(log, it):           # the ground-truth file was built from the same log
        assert a["k"] == b["k"] and abs(a["Jth"] - b["Jth"]) <= 1e-12 * max(1.0, abs(a["Jth"]))
    out = dict(case=key, arm=arm, status=A["status"], n_centers=len(it),
               returned_bound=A["returned_bound"])
    if key == "case5":
        both = c5_chi_both(ref_path, [r["c"] for r in it] + [ret["c"]])
        for r, b in zip(it, both[:-1]):
            assert abs(b["J"] - r["J_true"]) <= 1e-12 * max(1.0, abs(r["J_true"]))
            assert abs(b["chi_exact"] - r["chi_true"]) <= 1e-9 * max(1.0, r["chi_true"])
            r["chi_true_exactset"] = r["chi_true"]
            r["chi_true"] = b["chi_shift"]          # the run's convention, for B and E
            r["infeas"] = b["infeas"]; r["eq_residual"] = b["eq_residual"]
        ret["chi_true_exactset"] = ret["chi_true"]; ret["chi_true"] = both[-1]["chi_shift"]
        ret["infeas"] = both[-1]["infeas"]; ret["eq_residual"] = both[-1]["eq_residual"]
        out["C5_convention"] = "chi relative to the run's feasible set (equality with midpoint-grid coefficients); exact-set chi and |P(c)-c| reported"
        out["C5_ret_chi_exactset"] = ret["chi_true_exactset"]
        out["C5_ret_infeas"] = ret["infeas"]; out["C5_ret_eq_residual"] = ret["eq_residual"]
        out["C5_max_infeas_centers"] = max(r["infeas"] for r in it)

    # A, B: validity at every center
    mA, mB, okA, okB = 0.0, 0.0, True, True
    for r in it:
        eJ_true = abs(r["Jth"] - r["J_true"])
        mA = max(mA, eJ_true / r["eJ"])
        okA &= eJ_true <= r["eJ"]
        et = abs(r["chi_th"] - r["chi_true"])
        mB = max(mB, et / r["eg"])
        okB &= et <= r["eg"]
    out.update(A_valid=okA, A_worst_margin=mA, B_valid=okB, B_worst_margin=mB)

    # C, D: descent and the value gate with true errors, at accepted steps
    J_next = {}
    for i, r in enumerate(it):
        if i + 1 < len(it):
            J_next[i] = it[i + 1]["J_true"]
        else:
            J_next[i] = ret["J_true"]          # the last row's post-step control is the returned one
    steps = []
    for i, (r, l) in enumerate(zip(it, log)):
        if l["acc"] != 1 or not (l["pred"] > 0):
            continue
        dJ = r["J_true"] - J_next[i]
        rho_true = dJ / l["pred"]
        e_k = abs(r["Jth"] - r["J_true"])
        # true error at the accepted trial point = next center (or the returned point)
        if i + 1 < len(it):
            e_k1 = abs(it[i + 1]["Jth"] - it[i + 1]["J_true"])
            eJ_k1 = it[i + 1]["eJ"]
        else:
            e_k1, eJ_k1 = float("nan"), float("nan")
        steps.append(dict(k=r["k"], pred=l["pred"], rho_hat=l["rho"], rho_true=rho_true,
                          descent_ok=bool(dJ >= ETA1 * l["pred"] * (1 - 1e-12)),
                          ratio_ok=bool(rho_true >= l["rho"] - 1e-12),
                          vgate_true_ok=bool(e_k <= KJ * l["pred"] and
                                             (math.isnan(e_k1) or e_k1 <= KJ * l["pred"])),
                          vgate_cert_ok=bool(r["eJ"] <= KJ * l["pred"] and
                                             (math.isnan(eJ_k1) or eJ_k1 <= KJ * l["pred"])),
                          true_err_center=e_k, true_err_trial=e_k1))
    Js = [r["J_true"] for r in it] + [ret["J_true"]]
    out.update(C_n_accepted=len(steps),
               C_descent_all=all(s["descent_ok"] for s in steps),
               C_ratio_all=all(s["ratio_ok"] for s in steps),
               C_min_rho_true=min((s["rho_true"] for s in steps), default=float("nan")),
               C_J_nonincreasing=all(Js[i + 1] <= Js[i] * (1 + 1e-12) + 1e-300 for i in range(len(Js) - 1)),
               D_vgate_true_all=all(s["vgate_true_ok"] for s in steps),
               D_vgate_cert_all=all(s["vgate_cert_ok"] for s in steps),
               steps=steps)

    # E: gradient gate audit at every center
    gates = []
    for r, l in zip(it, log):
        tau = KG * max(min(r["chi_th"], l["Delta"]), TOL)
        gates.append(dict(k=r["k"], demand=tau, eta_g=r["eg"], cert_pass=bool(r["eg"] <= tau),
                          stall=l["stall"], transfer_err=abs(r["chi_th"] - r["chi_true"]),
                          transfer_pass=bool(abs(r["chi_th"] - r["chi_true"]) <= tau)))
    nfail = sum(1 for g in gates if not g["cert_pass"])
    out.update(E_n_gate_fail=nfail,
               E_n_gate_fail_transfer_ok=sum(1 for g in gates if not g["cert_pass"] and g["transfer_pass"]),
               E_stall_flags=sum(g["stall"] for g in gates),
               E_cert_pass_but_transfer_fail=sum(1 for g in gates if g["cert_pass"] and not g["transfer_pass"]),
               gates=gates)

    # F, G: terminal
    out.update(F_chi_true_ret=ret["chi_true"], F_bound_ret=A["returned_bound"],
               F_true_critical=bool(ret["chi_true"] <= TOL),
               F_certified=bool(A["returned_bound"] <= TOL),
               F_effectivity=(A["returned_bound"] / ret["chi_true"]) if ret["chi_true"] > 0 else float("inf"),
               F_J_true_ret=ret["J_true"], F_J_ref=G["J_ref"],
               G_anchored=bool(S.get("terminal_certificate_anchored", False)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement (holds campaign/)")
    ap.add_argument("--gt", default=None,
                    help="folder with the ground-truth files caseN.json "
                         "(default <data>/derived/ground_truth)")
    ap.add_argument("--ref", default=os.path.join(SRC, "solvers", "reference_optima.json"),
                    help="reference optima and problem constants (C5 constants)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "checks"), help="output folder")
    A = ap.parse_args(argv)
    gt_dir = A.gt or os.path.join(A.data, "derived", "ground_truth")
    res = []
    for key in ["case1", "case2", "case3", "case4", "case5", "case6"]:
        for arm in ["cpitr", "sa"]:
            res.append(audit_arm(key, arm, A.data, gt_dir, A.ref))
    hdr = ("case arm     status                     n  A:valid worst  B:valid worst  C:acc desc ratio minRho  "
           "D:vg(true) vg(cert)  E:gfail transf_ok cert&!transf  F:chi_true(ret) bound   crit? cert? eff")
    print(hdr)
    for r in res:
        print(f"{r['case']:5s} {r['arm']:6s} {r['status']:26s} {r['n_centers']:2d}  "
              f"{str(r['A_valid']):5s} {r['A_worst_margin']:.2f}   {str(r['B_valid']):5s} {r['B_worst_margin']:.2f}  "
              f"{r['C_n_accepted']:2d}   {str(r['C_descent_all']):5s} {str(r['C_ratio_all']):5s} {r['C_min_rho_true']:.3f}  "
              f"{str(r['D_vgate_true_all']):5s}    {str(r['D_vgate_cert_all']):5s}    "
              f"{r['E_n_gate_fail']:2d}    {r['E_n_gate_fail_transfer_ok']:2d}       {r['E_cert_pass_but_transfer_fail']:2d}         "
              f"{r['F_chi_true_ret']:.2e}   {r['F_bound_ret']:.2e} {str(r['F_true_critical']):5s} {str(r['F_certified']):5s} {r['F_effectivity']:.1f}")
    for r in res:
        if r["case"] == "case5" and "C5_ret_infeas" in r:
            print(f"C5 {r['arm']}: returned point equality residual w.c = {r['C5_ret_eq_residual']:.2e} (exact coefficients), "
                  f"|P(c)-c| = {r['C5_ret_infeas']:.2e}; chi on the exact set = {r['C5_ret_chi_exactset']:.3e}, "
                  f"on the run's set (midpoint coefficients) = {r['F_chi_true_ret']:.3e}")
    os.makedirs(A.out, exist_ok=True)
    path = os.path.join(A.out, "theory_audit.json")
    json.dump(res, open(path, "w"), indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
