#!/usr/bin/env python3
"""E2: classical solver-in-the-loop optimization with the same certified stopping test.

The paper compares SA-CPITR's solve counts with the solve counts of the
reference optimizer of solvers/reference_optima.py, which runs SLSQP to
ftol = 1e-14 and is not stopped by any certificate.  This experiment makes
the comparison matched:

  * same problem: the reference case with the logged constants, at mesh
    level 0 of the anchor ladder (the solver and mesh SA-CPITR's anchors use);
  * same start: the case's c0, the start of every logged run;
  * same stopping test: the first feasible iterate whose anchored terminal
    certificate passes, chi_a + eta_g^a <= tol = 1e-4, with the solver's own
    majorants (code/certified_slsqp.py);
  * solves counted in two conventions (tangent: 1 + p solves per gradient
    evaluation; adjoint: 1 state + 1 adjoint solve per gradient, plus p
    tangent solves at the iterates where the certificate is evaluated);
  * two optimizers: SLSQP (the paper's reference optimizer) and SciPy's
    trust-constr with BFGS Hessian approximation, to show how much the
    counts depend on the optimizer.

Also recorded: SLSQP run to its own convergence without certified stopping
(the setting of the paper's reference counts, rerun on this platform), the
SA-CPITR solve counts of the logged runs, and the measured time per state
and per tangent solve on this machine.

Outputs (new files only):
  data/e2_traces.json             per-iteration traces of every run
  results/e2_classical_certified.csv  one row per case and optimizer
  results/e2_summary.json         platform, settings and the rows above
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import numpy as np

import common
from common import CASES, LABEL, TOL

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--supp", default=None, help="root of the supplementary code")
    ap.add_argument("--cases", nargs="*", default=CASES)
    ap.add_argument("--trust_constr_maxiter", type=int, default=1000)
    A = ap.parse_args(argv)
    root = common.supp_root(A.supp)
    from certified_slsqp import run_certified_slsqp
    ref = common.reference(root)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    rows, traces = [], []
    for key in A.cases:
        case, kw = common.build_case(root, key, 0)
        A6 = common.c6_state_rows(case) if key == "case6" else None
        S = common.summary(root, "sa_cpitr", key)
        n_sa = S["sa"]["n_state_solves"] + S["sa"]["n_tangent_solves"]
        c_ref = np.array(ref[key]["c_ref"], float)
        runs = [("SLSQP", True, 300), ("trust-constr", True, A.trust_constr_maxiter),
                ("SLSQP", False, 300)]
        for method, stop, maxiter in runs:
            t0 = time.perf_counter()
            r = run_certified_slsqp(case, key, case.c0, A6=A6, method=method, maxiter=maxiter,
                                    stop_on_certificate=stop)
            dt = time.perf_counter() - t0
            traces.append(dict(case=key, method=method, certified_stop=stop, trace=r.pop("trace")))
            row = dict(case=LABEL[key], p=case.p, optimizer=method,
                       stopping="certified (chi_a + eta_g^a <= tol)" if stop else "optimizer's own (ftol 1e-14)",
                       certified=r["certified"], iterations=r["stop_k"],
                       state_solves=r["n_state"], gradient_evaluations=r["n_grad"],
                       certificate_triggers=r["n_trigger"],
                       solves_tangent_convention=r["solves_tangent_convention"],
                       solves_adjoint_convention=r["solves_adjoint_convention"],
                       bound_at_stop=r["bound_stop"], chi_a_at_stop=r["chi_stop"],
                       eta_g_a_at_stop=r["eta_g_stop"], infeasibility_at_stop=r["infeas_stop"],
                       dist_to_c_ref=float(np.linalg.norm(np.array(r["c_stop"]) - c_ref)),
                       J_at_stop=r["J_stop"], optimizer_message=r["slsqp_message"],
                       wall_seconds_here=dt, t_state_median_here=r["t_state_median"],
                       t_tangent_median_here=r["t_tangent_median"],
                       sa_cpitr_solves=n_sa, sa_cpitr_status=S["status"],
                       reference_json_state_solves=ref[key]["n_state_solves"],
                       reference_json_tangent_solves=ref[key]["n_tangent_solves"])
            rows.append(row)
            print(f"{LABEL[key]} {method:12s} {'cert' if stop else 'conv'}: certified={r['certified']} "
                  f"it={r['stop_k']} state={r['n_state']} grad={r['n_grad']} -> tangent {r['solves_tangent_convention']}, "
                  f"adjoint {r['solves_adjoint_convention']}  bound {r['bound_stop']:.2e}  "
                  f"|c-c_ref| {row['dist_to_c_ref']:.1e}  SA-CPITR {n_sa}  ({dt:.1f}s)", flush=True)

    common.write_json(os.path.join(common.DATA, "e2_traces.json"), traces)
    common.write_csv(os.path.join(common.RESULTS, "e2_classical_certified.csv"), rows)
    common.write_json(os.path.join(common.RESULTS, "e2_summary.json"),
                      dict(tol=TOL, feasibility_tolerance=1e-10, mesh_level=0,
                           platform=common.platform_note(), rows=rows))


if __name__ == "__main__":
    main()
