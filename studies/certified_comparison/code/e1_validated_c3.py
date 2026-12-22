#!/usr/bin/env python3
"""E1: a complete C3 run in which every network certificate is a validated bound.

In the campaign the network certificates are evaluated by the midpoint rule
on n_cert = 256 points, without a bound on the quadrature remainder.  Here
the same trust-region driver (src/sa_cpitr/run_hybrid.run_sa_cpitr, solver-
free: --solve_budget 0, i.e. the CPITR arm of C3, which in the campaign
certified with the same result as SA-CPITR on C3 and spent no solve) is run
with a case object whose certify() returns certificates that bound the
errors of exactly the numbers the driver uses:

  J_mid, g_mid   the surrogate objective and gradient as the driver computes
                 them (midpoint rule, unchanged; the subproblem, the ratio
                 test and chi_theta use these numbers);
  eta_J, eta_g   rigorous bounds on |J_mid - J(c)| and |g_mid - grad J(c)|:

      |J_mid - J|      <= |J_mid - J_theta| + |J_theta - J|
      |g_mid - grad J| <= |g_mid - g_theta| + |g_theta - grad J|

  where J_theta, g_theta are the surrogate quantities with EXACT integrals.
  Both terms are bounded with the validated cell enclosures of
  analysis/network_quadrature_bound.py (interval Taylor jets of the tanh
  network on `cells` uniform cells; every integral is enclosed as a midpoint
  sum plus a rigorous remainder): the first term by the distance of J_mid,
  g_mid to the enclosing intervals of J_theta, g_theta, the second by the
  C3 majorants (Theorem 1, Template A) evaluated with the upper ends of the
  enclosures of ||rho||^2, ||rho_j||^2, ||v - u_d||^2, ||omega_j||^2 and of
  the sup norms.  Every majorant formula is nondecreasing in these
  arguments, so the result is an upper bound.

Which calls are validated.  The driver also calls certify() inside the
trust-region subproblem, where only the model values J_mid and g_mid are
used (m_k is the surrogate objective on the grid), inside the refinement
routine, which compares eta_g before and after a refinement round to keep
or undo it, and in the finite-difference Hessian probe of the gap report.
These calls return the grid values (logged with kind = the routine's name);
they steer proposals and training and have no authority over an accepted
step or a stop.  Every other call (center, gate, trial point of the ratio
test, terminal test, refinement-potential probe, returned point) returns
validated certificates.  Validated values are cached per (weights, control).

What is and is not covered.  The enclosures are computed in IEEE double
precision without directed rounding; the floating-point error of the sums
is many orders below the remainder terms but is not enclosed.  The
second-order quantities (H_theta, E) used only for the optimality-gap report
at termination are the grid values of the case script (C3 has no gap target
in the campaign, so they do not enter a decision).  The gates, the ratio
test and the terminal test of the driver are unchanged; they now consume
validated certificates.

Two runs on the same machine and seed (CPU, so the offline training is the
same in both):
  grid       the case script's own certify() (control; reproduces the
             campaign configuration on this machine)
  validated  certify() as above with --cells cells (default 20000)
Each run writes its log.csv, summary.json and checkpoints to
data/e1_runs/<name>/, and a record of every certify() call (the grid values,
the validated values, both remainder terms, the seconds spent) to
data/e1_runs/<name>/certify_calls.json.  The comparison of the two runs is
written by e1_compare.py.

Usage:
  python e1_validated_c3.py --mode grid
  python e1_validated_c3.py --mode validated --cells 20000 --workers 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

import common

CAMPAIGN_ARGS_C3 = ["--probe_rounds", "4"]           # src/run_campaign.py, CAMPAIGN_ARGS["case3"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--supp", default=None, help="root of the supplementary code")
    ap.add_argument("--mode", choices=("grid", "validated"), required=True)
    ap.add_argument("--cells", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default=None, help="run folder name (default: mode[_cells])")
    ap.add_argument("--max_refine_rounds", type=int, default=None,
                    help="override the refinement budget of the gradient gate (default: campaign value)")
    A = ap.parse_args(argv)
    root = common.supp_root(A.supp)
    sys.path.insert(0, os.path.join(root, "analysis"))
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    from cpitr_core import apply_smoke
    from sa_cpitr.case_config import read_case_config
    from sa_cpitr.run_hybrid import hybrid_parser, run_sa_cpitr
    import case3_semilinear1d as m3
    import network_quadrature_bound as nqb

    name = A.name or (A.mode if A.mode == "grid" else f"validated_{A.cells}")
    if A.max_refine_rounds is not None and A.name is None:
        name += f"_rounds{A.max_refine_rounds}"
    # relative path: the run's summary.json stores it, and no absolute path should end up there
    outdir = os.path.relpath(os.path.join(common.DATA, "e1_runs", name), os.getcwd())
    if os.path.exists(outdir):
        sys.exit(f"{os.path.relpath(outdir, common.EXP)} exists; choose another --name")

    # ---- the campaign configuration of the CPITR arm of C3 --------------
    cfg = read_case_config("case3_semilinear1d", os.path.join(root, "src"))
    pr = hybrid_parser("case3", outdir)
    cfg.apply(pr)
    argv_case = CAMPAIGN_ARGS_C3 + ["--solve_budget", "0", "--outdir", outdir]
    if A.max_refine_rounds is not None:
        argv_case += ["--max_refine_rounds", str(A.max_refine_rounds)]
    args, unknown = pr.parse_known_args(argv_case)
    args = apply_smoke(args)
    logged = common.summary(root, "cpitr", "case3")["args"]
    diff = {k: (getattr(args, k, None), logged.get(k)) for k in set(vars(args)) | set(logged)
            if k != "outdir" and getattr(args, k, None) != logged.get(k)}
    print(f"[E1] arguments that differ from the logged CPITR C3 run: {diff}", flush=True)

    calls = []
    cache = {}          # validated values per (network weights, control): repeated calls cost nothing

    def model_only_caller():
        """Name of the routine if this certify() call only needs the model values.

        solve_subproblem   evaluates the trust-region model m_k = J_theta (J and g only);
        refine_at          compares eta_g before and after a refinement round to keep or
                           undo it (a training heuristic: the loop re-certifies afterwards);
        estimate_M_H       finite-difference Hessian probe of the optimality-gap report.
        Every other call (centers, gates, trial points of the ratio test, terminal test,
        probes of the refinement potential, the returned point) gets validated values."""
        names, fr = set(), sys._getframe(2)
        while fr is not None:
            names.add(fr.f_code.co_name)
            fr = fr.f_back
        for n in ("solve_subproblem", "refine_at", "estimate_M_H"):
            if n in names:
                return n
        return None

    class ValidatedSemilinearCase(m3.SemilinearCase):
        """certify() with validated quadrature (see the module docstring)."""

        def certify(self, net, c, args_):
            t0 = time.perf_counter()
            base = super().certify(net, c, args_)
            caller = model_only_caller()
            rec = dict(call=len(calls), c=np.asarray(c, float).tolist(), kind=caller or "decision",
                       grid=dict(J=base["J"], g=np.asarray(base["g"]).tolist(),
                                 eta_J=base["eta_J"], eta_g=base["eta_g"], res=base["res"]))
            if A.mode == "grid" or caller is not None:
                # grid run, or a call that only needs the model values J, g (trust-region
                # subproblem) or steers training (refinement heuristics, Hessian probe)
                rec["seconds"] = time.perf_counter() - t0
                calls.append(rec)
                return base
            sd = {k: v.detach().cpu().double().numpy() for k, v in net.state_dict().items()}
            keys = sorted([k for k in sd if k.endswith("weight")], key=lambda s: int(s.split(".")[-2]))
            Ws = [sd[k] for k in keys]
            bs = [sd[k.replace("weight", "bias")] for k in keys]
            cv = np.asarray(c, float)
            alpha = float(self.alpha)
            ckey = hashlib.sha256(b"".join(np.ascontiguousarray(w).tobytes() for w in Ws + bs)
                                  + cv.tobytes()).hexdigest()
            if ckey in cache:
                out = dict(base)
                out.update(cache[ckey]["eta"])
                rec.update(validated=cache[ckey]["rec"], cells=A.cells, cached=True,
                           seconds=time.perf_counter() - t0)
                calls.append(rec)
                return out
            if not any(q.get("validated") for q in calls):
                # the numpy jets must reproduce the torch certificate on the run's grid
                gc = nqb.grid_certificate(Ws, bs, cv, alpha, int(args_.n_cert))
                dev = max(abs(gc["eta_g"] - base["eta_g"]) / base["eta_g"],
                          abs(gc["J"] - base["J"]) / max(abs(base["J"]), 1e-300))
                rec["jets_vs_torch_rel_dev"] = dev
                assert dev < 1e-8, f"numpy jets do not reproduce the torch certificate: {dev:.2e}"
            res = nqb.validated_chunked(Ws, bs, cv, A.cells, chunk=2000, workers=A.workers)
            CF, CINF = nqb.CF_1D, nqb.CINF
            rho_up = math.sqrt(res["rho2"][2])
            mu0 = CF ** 2 * rho_up
            einf = CINF * CF * rho_up
            Mv = 2 * res["v_sup"] + einf
            um = math.sqrt(res["mis2"][2])
            # J_theta (exact integrals) lies in [J_lo, J_hi]
            reg = 0.5 * alpha * float(cv @ cv)
            J_lo = 0.5 * (res["mis2"][0] - res["mis2"][1]) + reg
            J_hi = 0.5 * res["mis2"][2] + reg
            dJ = max(base["J"] - J_lo, J_hi - base["J"], 0.0)
            eta_J_exact = 0.5 * (2 * um + mu0) * mu0
            eg, dg = [], []
            g_mid = np.asarray(base["g"], float)
            for j in range(self.p):
                muV = CF ** 2 * (math.sqrt(res[f"rhoj2_{j}"][2]) + 3 * Mv * res[f"om_sup_{j}"] * mu0)
                nw = math.sqrt(res[f"om2_{j}"][2])
                eg.append(mu0 * nw + (um + mu0) * muV)
                lo = res[f"inner_{j}"][0] + alpha * cv[j]
                hi = res[f"inner_{j}"][1] + alpha * cv[j]
                dg.append(max(g_mid[j] - lo, hi - g_mid[j], 0.0))
            eta_g_exact = float(np.sqrt(np.sum(np.square(eg))))
            quad_g = float(np.sqrt(np.sum(np.square(dg))))
            out = dict(base)
            out.update(eta_J=eta_J_exact + dJ, eta_g=eta_g_exact + quad_g, mu0=mu0, res=rho_up)
            rec.update(validated=dict(eta_J=out["eta_J"], eta_g=out["eta_g"], eta_J_exact=eta_J_exact,
                                      quad_J=dJ, eta_g_exact=eta_g_exact, quad_g=quad_g, mu0=mu0,
                                      rho_upper=rho_up, rho2=res["rho2"], mis2=res["mis2"]),
                       cells=A.cells, cached=False, seconds=time.perf_counter() - t0)
            cache[ckey] = dict(eta=dict(eta_J=out["eta_J"], eta_g=out["eta_g"], mu0=mu0, res=rho_up),
                               rec=rec["validated"])
            calls.append(rec)
            print(f"      [E1] certify #{rec['call']}: eta_g grid {base['eta_g']:.3e} -> validated "
                  f"{out['eta_g']:.3e} (exact-integral majorant {eta_g_exact:.3e} + quadrature {quad_g:.1e}); "
                  f"eta_J {base['eta_J']:.3e} -> {out['eta_J']:.3e}  ({rec['seconds']:.0f}s)", flush=True)
            return out

    cls = ValidatedSemilinearCase
    case = cfg.build(cls, args)
    t0 = time.time()
    try:
        res = run_sa_cpitr(case, args)
    finally:
        os.makedirs(outdir, exist_ok=True)
        common.write_json(os.path.join(outdir, "certify_calls.json"),
                          dict(mode=A.mode, cells=A.cells if A.mode == "validated" else None,
                               n_calls=len(calls), seconds_total=time.time() - t0,
                               platform=common.platform_note(), torch=torch.__version__,
                               args_differing_from_logged_cpitr_c3=diff, calls=calls))
    print(f"[E1] {name}: status={res.get('status') if isinstance(res, dict) else res}  "
          f"certify calls={len(calls)}  wall={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
