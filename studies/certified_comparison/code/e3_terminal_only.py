#!/usr/bin/env python3
"""E3: "optimize the surrogate, then verify at the end" against SA-CPITR.

For every case C1-C6 and every logged arm (frozen surrogate, solver-free
CPITR, SA-CPITR) a terminal solver check is applied at the returned control
c_ret, as a user would apply it after optimizing a surrogate:

  1. one state and p tangent solves at c_ret (the reference solver at mesh
     level 0 of the anchor ladder, the level SA-CPITR's anchors start at);
  2. the anchored terminal test chi_a + eta_g^a <= tol on the solver's
     quadrature grid (what an in-loop anchor computes);
  3. for C1-C5 the same test with every integral evaluated exactly
     (analysis/anchored_terminal_exact.py of the supplement); for C5 the
     exact test is stated on the exact feasible set, and since the returned
     controls satisfy the run's discrete equality but not the exact one, it
     is repeated at the projection c_bar of c_ret onto the exact set (one
     more anchor, 1 + p solves, counted separately as the exact-set
     confirmation; the check passes only if both tests pass);
  4. for C6 the state is the exact solution (u'' + z = 0 holds exactly for
     the solver output), so the grid test is the test; chi_a is computed
     on the solver's feasible set (state constraint at the 41 points of the
     reference solver, power budget, box).  This is NOT the set of the C6
     certificates of the runs: SA-CPITR and CPITR certify criticality
     relative to the inner set Cad_theta (the state constraint tightened by
     the certified state margin), so a failed C6 check here says that the
     returned control is not critical for the solver's set, which the paper's
     audit already reports; C6 is therefore kept out of the C1-C5 totals.

A failed check leaves the user with a control that is not certified.  Step 5
measures the cost of repairing it classically: SLSQP with the certified
stopping test (code/certified_slsqp.py) warm-started at c_ret.

Ground truth for comparison (true criticality, distance to the reference
optimum) is read from data/derived/ground_truth/ of the supplement.  For C6
the stored true criticality is relative to the box only, so the table
reports the full-set chi_a of step 4 instead (state exact, so chi_a is the
true criticality up to the quadrature of the misfit integrals).

Outputs (new files only):
  data/e3_terminal_tests.json        every evaluated quantity, per case and arm
  data/e3_repair_traces.json         per-iteration traces of the repair runs
  results/e3_terminal_only.csv       one row per case and arm
  results/e3_terminal_only_totals.csv  certified designs and solves per strategy
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import common
from common import CASES, LABEL, TOL


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--supp", default=None, help="root of the supplementary code")
    ap.add_argument("--no_repair", action="store_true", help="skip step 5 (repair runs)")
    A = ap.parse_args(argv)
    root = common.supp_root(A.supp)
    from solvers.cases import CF_1D, CF_2D, CINF
    from solvers.basis import bspline_basis
    from certified_slsqp import run_certified_slsqp
    X = common.exact_tools(root)
    ref = common.reference(root)

    rows, full, repairs = [], [], []
    for key in CASES:
        case, kw = common.build_case(root, key, 0)
        A6 = common.c6_state_rows(case) if key == "case6" else None
        G = json.load(open(os.path.join(root, "data", "derived", "ground_truth", f"{key}.json")))
        c_ref = np.array(ref[key]["c_ref"], float)
        for arm, garm in [("frozen", "frozen"), ("cpitr", "cpitr"), ("sa_cpitr", "sa")]:
            S = common.summary(root, arm, key)
            c = np.array(S["c_final"], float)
            grid = common.anchored_terminal(case, key, c, A6)
            solves = 1 + case.p
            rec = dict(case=key, arm=arm, status=S["status"], c=c.tolist(),
                       surrogate_bound=S["returned_bound"],
                       sa_solves_in_run=(S["sa"]["n_state_solves"] + S["sa"]["n_tangent_solves"]) if arm == "sa_cpitr" else 0,
                       dist_to_ref=float(np.linalg.norm(c - c_ref)),
                       grid=dict(chi=grid["chi"], eta_g=grid["eta_g"], bound=grid["bound"],
                                 J=grid["J"], eta_J=grid["eta_J"]),
                       infeas_solver_set=common.infeasibility(case, key, c, A6))
            gt = G["arms"][garm]["ret"]
            rec["chi_true_groundtruth"] = None if key == "case6" else gt["chi_true"]
            exact = None
            if key == "case1":
                exact = X.c1_exact(case, c, CF_2D)
            elif key == "case2":
                exact = X.c2_exact(case, c, CF_1D)
            elif key == "case3":
                exact = X.c3_exact(case, c, CF_1D, CINF)
            elif key == "case4":
                exact = X.c4_exact(case, c, CF_1D)
            elif key == "case5":
                xm = (np.arange(192) + 0.5) / 192
                w_run = bspline_basis(xm, case.p).mean(0)
                exact = X.c5_exact(case, c, CF_1D, w_run)
                c_bar = X.project_hyperplane_ball(c, case.wk, 0.0, case.P_MAX, case.bounds)
                ex_bar = X.c5_exact(case, c_bar, CF_1D, w_run)
                rec["c5_confirmation_solves"] = 1 + case.p
                rec["c5_projected"] = dict(c_bar=c_bar.tolist(), dist=float(np.linalg.norm(c_bar - c)),
                                           bound_exact_set=ex_bar["bound_exact_set"],
                                           chi_exact_set=ex_bar["chi_exact_set"], eta_g=ex_bar["eta_g"])
            if exact is not None:
                b = exact["bound_exact_set"] if key == "case5" else exact["bound"]
                rec["exact"] = dict(chi=exact["chi"], eta_g=exact["eta_g"], bound=b,
                                    method=exact["method"])
            if key == "case5":
                # the check at c_ret (run's discrete equality) and the exact-set
                # confirmation at its projection c_bar must both pass
                passed = (exact["bound_run_set"] <= TOL
                          and rec["c5_projected"]["bound_exact_set"] <= TOL)
                rec["exact"]["bound_run_set"] = exact["bound_run_set"]
            elif key == "case6":
                passed = grid["bound"] <= TOL and rec["infeas_solver_set"] <= 1e-10
            else:
                passed = rec["exact"]["bound"] <= TOL
            rec["terminal_check_solves"] = solves
            rec["terminal_check_passes"] = bool(passed)
            full.append(rec)
            print(f"{LABEL[key]} {arm:9s} dist {rec['dist_to_ref']:.2e}  grid {grid['bound']:.3e}"
                  f"  exact {rec.get('exact', {}).get('bound', float('nan')):.3e}"
                  + (f"  c_bar {rec['c5_projected']['bound_exact_set']:.3e}" if key == "case5" else "")
                  + f"  pass {passed}  ({solves} solves)", flush=True)
            row = dict(case=LABEL[key], arm=arm, status=S["status"], p=case.p,
                       dist_to_ref=rec["dist_to_ref"], surrogate_bound=S["returned_bound"],
                       chi_true=rec["chi_true_groundtruth"] if key != "case6" else grid["chi"],
                       grid_chi_a=grid["chi"], grid_eta_g_a=grid["eta_g"], grid_bound=grid["bound"],
                       exact_bound=rec.get("exact", {}).get("bound"),
                       c5_exact_bound_run_set=rec.get("exact", {}).get("bound_run_set"),
                       c5_projected_exact_bound=rec.get("c5_projected", {}).get("bound_exact_set"),
                       terminal_check_solves=solves, c5_confirmation_solves=rec.get("c5_confirmation_solves", 0),
                       terminal_check_passes=passed,
                       repair_solves_tangent=None, repair_solves_adjoint=None, repair_certified=None)
            # ---- step 5: classical repair from a failed check -----------------
            if not passed and not A.no_repair:
                r = run_certified_slsqp(case, key, c, A6=A6)
                repairs.append(dict(arm=arm, start="returned control of the arm", **r))
                row.update(repair_solves_tangent=r["solves_tangent_convention"],
                           repair_solves_adjoint=r["solves_adjoint_convention"],
                           repair_certified=r["certified"])
                print(f"     repair: certified {r['certified']} after {r['stop_k']} SLSQP iterations, "
                      f"{r['solves_tangent_convention']} solves (tangent) / {r['solves_adjoint_convention']} (adjoint)", flush=True)
            rows.append(row)

    # ---- totals per strategy over C1-C5 and C1-C6 --------------------------
    tot = []
    for label, keys in [("C1-C5", CASES[:5]), ("C1-C6", CASES)]:
        labs = [LABEL[k] for k in keys]
        for arm, strategy in [("frozen", "frozen surrogate + terminal solver check"),
                              ("cpitr", "solver-free CPITR + terminal solver check")]:
            sel = [r for r in rows if r["arm"] == arm and r["case"] in labs]
            n_ok = sum(bool(r["terminal_check_passes"]) for r in sel)
            n_s = sum(r["terminal_check_solves"] for r in sel)
            n_conf = sum(r["c5_confirmation_solves"] for r in sel)
            n_rep = sum((r["repair_solves_tangent"] or 0) for r in sel)
            n_rep_adj = sum((r["repair_solves_adjoint"] or 0) for r in sel)
            n_ok_rep = n_ok + sum(bool(r["repair_certified"]) for r in sel if not r["terminal_check_passes"])
            tot.append(dict(cases=label, strategy=strategy, certified_after_check=n_ok,
                            solves_check=n_s, solves_c5_exact_set_confirmation=n_conf,
                            certified_after_repair=n_ok_rep,
                            solves_check_plus_repair_tangent=n_s + n_rep,
                            solves_check_plus_repair_adjoint=n_s + n_rep_adj, n_cases=len(sel)))
        sel = [r for r in full if r["arm"] == "sa_cpitr" and r["case"] in keys]
        n_ok = sum(common.summary(root, "sa_cpitr", r["case"])["status"].startswith("certified") for r in sel)
        tot.append(dict(cases=label, strategy="SA-CPITR (anchors in the run)", certified_after_check=n_ok,
                        solves_check=sum(r["sa_solves_in_run"] for r in sel),
                        solves_c5_exact_set_confirmation=sum(r.get("c5_confirmation_solves", 0) for r in sel),
                        certified_after_repair=n_ok,
                        solves_check_plus_repair_tangent=sum(r["sa_solves_in_run"] for r in sel),
                        solves_check_plus_repair_adjoint=None, n_cases=len(sel)))
    for t in tot:
        print(t)

    common.write_json(os.path.join(common.DATA, "e3_terminal_tests.json"),
                      dict(tol=TOL, platform=common.platform_note(), records=full))
    common.write_json(os.path.join(common.DATA, "e3_repair_traces.json"), repairs)
    common.write_csv(os.path.join(common.RESULTS, "e3_terminal_only.csv"), rows)
    common.write_csv(os.path.join(common.RESULTS, "e3_terminal_only_totals.csv"), tot)


if __name__ == "__main__":
    main()
