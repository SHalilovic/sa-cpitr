#!/usr/bin/env python3
"""E6b: quadrature sensitivity of the network certificates at the returned controls.

In the loop the network certificates are evaluated on a fixed midpoint
grid with n_cert points per coordinate (no bound on the quadrature
remainder).  The two-level grid-doubling check of the original appendix
compared n_cert with 2 n_cert only.  This script refines the certification
grid by the factors 1, 2, 4, 8 and 16 (per coordinate on the 2D grids) at the
returned control of every logged run and records J_theta, g_theta, eta_J,
eta_g, chi_theta and the terminal quantity chi_theta + eta_g, so that

  * the change of every certificate under refinement (a quadrature error
    estimate against the finest grid) can be read off, and
  * it can be checked whether the terminal decision chi_theta + eta_g <= tol
    of the network certificate changes on any grid.

The network is the run's checkpoint (model_final.pt, or model_best.pt when
the run returned its best iterate), rebuilt with the case script's own
configuration (analysis/field_tools.load_surrogate).  Factor 1 must
reproduce the logged values at the returned iterate, either its log row or,
if the run re-certified the returned point at the end, the final values of
summary.json (eta_J and eta_g to a
relative 1e-6, chi_theta to 1e-6 max(chi_theta, tol); chi_theta comes from a
projection solve); the script records the mismatch and skips a run that
fails, so a wrong checkpoint or constant cannot go unnoticed.

For C3 the finest-grid values are also compared with the validated
(rigorous) enclosures of data/derived/checks/network_quad_bound_case3.json.

Needs torch (CPU is enough).  Outputs (new files only):
  data/e6b_grid_refinement.json      every evaluated quantity
  results/e6b_grid_refinement.csv    one row per case, arm and factor
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import math

import numpy as np

import common
from common import CASES, LABEL, TOL

MODULES = {"case1": "case1_poisson2d", "case2": "case2_heat1d", "case3": "case3_semilinear1d",
           "case4": "case4_wave_spline", "case5": "case5_burgers_budget_gap",
           "case6": "case6_state_constraint"}
TWO_D = {"case1", "case2", "case4"}  # n_cert points per coordinate on a 2D grid (C4: x and t)
CF_C1 = 1.0 / (math.pi * math.sqrt(2.0))   # Friedrichs constant of (0,1)^2 (src/case1_poisson2d.py)


def chunked_certify_2d(case, key, net, c, chunk=4096):
    """The C1 / C2 network certificate of the case scripts, accumulated over
    chunks of the certification grid (the full refined 2D grid does not fit
    into memory with the nested autograd graphs).  Same formulas as
    certify() of src/case1_poisson2d.py and src/case2_heat1d.py: every
    quantity is a mean over the uniform midpoint grid, so the chunk sums
    combine exactly.  Checked against certify() at the factors 1 and 2."""
    import torch
    pts = case.xy if key == "case1" else case.xt
    tgt = case.goal if key == "case1" else case.target
    p = case.p
    N = pts.shape[0]
    S = dict(r2=0.0, mis2=0.0, rv2=np.zeros(p), v2=np.zeros(p), misv=np.zeros(p))
    for s0 in range(0, N, chunk):
        xy = pts[s0:s0 + chunk].clone().requires_grad_(True)
        n = xy.shape[0]
        a = torch.tensor(np.asarray(c, float), device=case.device).expand(n, p).clone().requires_grad_(True)
        s_, r, V, rv = case._pack(net, xy, a)
        rv = [rv] if key == "case1" else rv
        mis = s_ - tgt[s0:s0 + chunk]
        with torch.no_grad():
            S["r2"] += float(torch.sum(r ** 2))
            S["mis2"] += float(torch.sum(mis ** 2))
            for i in range(p):
                vi = V[:, i:i + 1]
                S["rv2"][i] += float(torch.sum(rv[i] ** 2))
                S["v2"][i] += float(torch.sum(vi ** 2))
                S["misv"][i] += float(torch.sum(mis * vi))
        del s_, r, V, rv, mis, xy, a
    nr, sm = math.sqrt(S["r2"] / N), math.sqrt(S["mis2"] / N)
    C = case.C if key == "case2" else CF_C1 ** 2
    mu0 = C * nr
    g, eg = [], []
    for i in range(p):
        mu1 = C * math.sqrt(S["rv2"][i] / N)
        vn = math.sqrt(S["v2"][i] / N)
        g.append(2.0 * S["misv"][i] / N)
        eg.append(2 * mu0 * vn + 2 * (sm + mu0) * mu1)
    return dict(J=S["mis2"] / N, g=np.array(g), eta_J=(2 * sm + mu0) * mu0,
                eta_g=float(np.sqrt(np.sum(np.square(eg)))), res=nr, mu0=mu0)


def chunked_certify_c4(case, net, c, slab=8):
    """The C4 network certificate of src/case4_wave_spline.py, with the
    space-time residual integrals accumulated over slabs of time slices.

    The energy majorant uses R = int_0^T ||r(., t)|| dt, evaluated by the
    case as sum_t sqrt(mean_x r^2) dt on the n x n grid; the per-slice means
    are computed slab by slab here, which gives the same numbers.  The
    final-time quantities live on the n points of the slice t = T and are
    evaluated in one pass, as in certify().  Checked against certify() at
    the factors 1 and 2."""
    import torch
    from cpitr_core import dgrad
    p, n = case.p, case.nx
    xs = case.xT[:, 0].detach()
    ts = (torch.arange(n, dtype=xs.dtype) + 0.5) / n * case.T
    r_sq = torch.zeros(n, dtype=xs.dtype)               # sum_x r^2 per time slice
    rv_sq = torch.zeros(p, n, dtype=xs.dtype)
    for j0 in range(0, n, slab):
        tj = ts[j0:j0 + slab]
        X, Tt = torch.meshgrid(xs, tj, indexing="ij")
        xt = torch.stack([X.flatten(), Tt.flatten()], 1).clone().requires_grad_(True)
        a = torch.tensor(np.asarray(c, float)).expand(xt.shape[0], p).clone().requires_grad_(True)
        u, g, r, B, phi = case._resid(net, xt, a)
        rv = case._tangent_resid(r, a)
        with torch.no_grad():
            r_sq[j0:j0 + len(tj)] = torch.sum(r.reshape(n, len(tj)) ** 2, 0)
            for k in range(p):
                rv_sq[k, j0:j0 + len(tj)] = torch.sum(rv[k].reshape(n, len(tj)) ** 2, 0)
        del u, g, r, B, phi, rv, xt, a
    dt = case.T / n
    R = float(torch.sum(torch.sqrt(r_sq / n)) * dt)
    Rk = [float(torch.sum(torch.sqrt(rv_sq[k] / n)) * dt) for k in range(p)]
    xT = case.xT.clone().requires_grad_(True)
    aT = torch.tensor(np.asarray(c, float)).expand(xT.shape[0], p).clone().requires_grad_(True)
    uT = net(xT, aT)
    gT = dgrad(uT, xT)
    utT = gT[:, 1:2]
    VT = dgrad(uT, aT)
    VtT = torch.stack([dgrad(VT[:, k:k + 1], xT)[:, 1] for k in range(p)], 1)
    CF = 1.0 / math.pi
    with torch.no_grad():
        e_T, et_T = CF * R / case.c, R
        mis = uT - case.ud
        sm = float(torch.sqrt(torch.mean(mis ** 2)))
        vm = float(torch.sqrt(torch.mean(utT ** 2)))
        cv = np.asarray(c, float)
        J = 0.5 * sm ** 2 + 0.5 * vm ** 2 + 0.5 * case.alpha * float(cv @ cv)
        gvec, eg = [], []
        for k in range(p):
            e_k, et_k = CF * Rk[k] / case.c, Rk[k]
            vk, vtk = VT[:, k:k + 1], VtT[:, k:k + 1]
            gvec.append(float(torch.mean(mis * vk) + torch.mean(utT * vtk)) + case.alpha * cv[k])
            nk = float(torch.sqrt(torch.mean(vk ** 2)))
            ntk = float(torch.sqrt(torch.mean(vtk ** 2)))
            eg.append(e_T * nk + (sm + e_T) * e_k + et_T * ntk + (vm + et_T) * et_k)
    return dict(J=J, g=np.array(gvec), eta_J=(sm + 0.5 * e_T) * e_T + (vm + 0.5 * et_T) * et_T,
                eta_g=float(np.sqrt(np.sum(np.square(eg)))), R=R, e_T=e_T)


class _Args:
    def __init__(self, d):
        self.__dict__.update(d or {})


def logged_row(root, arm, key, S):
    """The log row of the returned iterate (best_iter if the run returned its best point)."""
    rows = common.log_csv(root, arm, key)
    k = S["best_iter"] if S["returned_iterate"] == "best" else int(rows[-1]["k"])
    for r in rows:
        if int(r["k"]) == k:
            return r
    return rows[-1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--supp", default=None, help="root of the supplementary code")
    ap.add_argument("--cases", nargs="*", default=CASES)
    ap.add_argument("--arms", nargs="*", default=["sa_cpitr", "cpitr", "frozen"])
    ap.add_argument("--factors_1d", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--factors_2d", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--tag", default="", help="suffix of the output file names (for partial reruns)")
    A = ap.parse_args(argv)
    root = common.supp_root(A.supp)
    import sys
    sys.path.insert(0, os.path.join(root, "analysis"))
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    from field_tools import load_surrogate
    from cpitr_core import criticality

    out, rows = [], []
    for key in A.cases:
        for arm in A.arms:
            S = common.summary(root, arm, key)
            run_dir = os.path.join(root, "data", "campaign", arm, common.RUN[key])
            ck = "model_best.pt" if (S["returned_iterate"] == "best"
                                     and os.path.exists(os.path.join(run_dir, "model_best.pt"))) else "model_final.pt"
            args = _Args(dict(S["args"]))
            n0 = int(args.n_cert)
            c = np.array(S["c_final"], float)
            lr = logged_row(root, arm, key, S)
            factors = A.factors_2d if key in TWO_D else A.factors_1d
            rec = dict(case=key, arm=arm, checkpoint=ck, n_cert=n0, c=c.tolist(),
                       logged=dict(chi=float(lr["chi"]), eta_g=float(lr["eta_g"]), eta_J=float(lr["eta_J"]),
                                   J=float(lr["J_th"])), levels=[])
            for f in factors:
                args.n_cert = n0 * f
                t0 = time.perf_counter()
                case, net, device = load_surrogate(key, MODULES[key], args, os.path.join(run_dir, ck))
                if key in TWO_D or key == "case4":
                    cert = (chunked_certify_c4(case, net, c) if key == "case4"
                            else chunked_certify_2d(case, key, net, c))
                    if f <= 2:      # the chunked sums must reproduce the case's own certify()
                        ref_c = case.certify(net, c, args)
                        dev = max(abs(cert["eta_g"] - ref_c["eta_g"]) / ref_c["eta_g"],
                                  abs(cert["eta_J"] - ref_c["eta_J"]) / ref_c["eta_J"],
                                  float(np.max(np.abs(cert["g"] - ref_c["g"]))) / max(float(np.max(np.abs(ref_c["g"]))), 1e-300))
                        rec.setdefault("chunked_vs_certify_rel_dev", []).append(dev)
                        assert dev < 1e-9, f"chunked certificate deviates from certify(): {dev:.2e}"
                else:
                    cert = case.certify(net, c, args)
                chi = criticality(case, c, cert["g"], None, args)
                dt = time.perf_counter() - t0
                lev = dict(factor=f, n_cert=n0 * f, J=float(cert["J"]), gnorm=float(np.linalg.norm(cert["g"])),
                           eta_J=float(cert["eta_J"]), eta_g=float(cert["eta_g"]), chi=chi,
                           bound=chi + float(cert["eta_g"]), res=float(cert.get("res", np.nan)),
                           seconds=dt)
                rec["levels"].append(lev)
                if f == 1:
                    def mismatch(ref):
                        return max(abs(lev["eta_g"] - ref["eta_g"]) / max(abs(ref["eta_g"]), 1e-300),
                                   abs(lev["eta_J"] - ref["eta_J"]) / max(abs(ref["eta_J"]), 1e-300),
                                   abs(lev["chi"] - ref["chi"]) / max(abs(ref["chi"]), TOL))
                    # the returned certificate is the log row of the returned iterate, or, when the
                    # run re-certified the returned point at the end, the summary's final values
                    rec["summary_final"] = dict(eta_g=S["eta_g_final"], eta_J=S["eta_J_final"], chi=S["chi_final"])
                    mism = min(mismatch(rec["logged"]), mismatch(rec["summary_final"]))
                    rec["factor1_rel_mismatch_vs_log"] = mism
                    if mism > 1e-6:
                        print(f"  {LABEL[key]} {arm}: factor 1 does not reproduce the log (rel. {mism:.1e}); skipped", flush=True)
                        rec["skipped"] = True
                        break
                print(f"{LABEL[key]} {arm:9s} x{f:<2d} n={n0 * f:<5d} eta_J={lev['eta_J']:.4e} eta_g={lev['eta_g']:.4e} "
                      f"chi={lev['chi']:.4e} bound={lev['bound']:.4e} ({dt:.1f}s)", flush=True)
            if not rec.get("skipped"):
                fin = rec["levels"][-1]
                for lev in rec["levels"]:
                    rows.append(dict(case=LABEL[key], arm=arm, factor=lev["factor"], n_cert=lev["n_cert"],
                                     J=lev["J"], gnorm=lev["gnorm"], eta_J=lev["eta_J"], eta_g=lev["eta_g"],
                                     chi=lev["chi"], bound=lev["bound"],
                                     rel_change_eta_J_vs_finest=abs(lev["eta_J"] - fin["eta_J"]) / fin["eta_J"],
                                     rel_change_eta_g_vs_finest=abs(lev["eta_g"] - fin["eta_g"]) / fin["eta_g"],
                                     rel_change_bound_vs_finest=abs(lev["bound"] - fin["bound"]) / fin["bound"],
                                     passes_tol=lev["bound"] <= TOL,
                                     factor1_rel_mismatch_vs_log=rec["factor1_rel_mismatch_vs_log"],
                                     seconds=lev["seconds"]))
                rec["decision_changes"] = len({lev["bound"] <= TOL for lev in rec["levels"]}) > 1
            out.append(rec)

    vq = json.load(open(os.path.join(root, "data", "derived", "checks", "network_quad_bound_case3.json")))
    common.write_json(os.path.join(common.DATA, f"e6b_grid_refinement{A.tag}.json"),
                      dict(tol=TOL, platform=common.platform_note(), torch=torch.__version__,
                           records=out, c3_validated_enclosure=vq.get("validated")))
    common.write_csv(os.path.join(common.RESULTS, f"e6b_grid_refinement{A.tag}.csv"), rows)


if __name__ == "__main__":
    main()
