#!/usr/bin/env python3
"""SA-CPITR runs of the p-sweep at p = 4, 8, 16 (data/runs/fix_*) and the runs of the earlier
sweep (data/runs_cpitr_and_p2: CPITR at every p, SA-CPITR at p = 2), campaign capacity.

Per run:
  status, certified, the certifying bound (for an anchored stop: chi_a + eta_g^h of the anchored
  terminal test, from summary best_certified_bound and r3_attempts), the bound the summary
  reports at the returned control (chi_theta + eta_g of the final certificate, a different and
  looser bound for runs certified by the anchored test), the exact criticality and objective at
  the returned control (closed form), iterations, accepted steps, solve events by role, PDE solves
  (1 per state anchor, 1 + p per gradient anchor), Mode A entries, wall and offline time.

Per logged row of the fix runs: the audit of the logged certificate against the closed form at the
trust-region centre (|J_theta - J| <= eta_J; |chi_logged - chi| <= eta_g), and for step rows the
cause of a rejection: certificate-limited (rho_raw >= eta1 but rho < eta1) or not.

State-anchor (R1) events of the fix runs from the console output: eta_J before and after, or the
failed gain discipline.

Pairs: each fix run against the CPITR run of the same p and seed, row by row (wall clock excluded): first differing row and its columns.

Outputs (new files in --out): b1_runs.csv, b1_iterations.csv, b1_r1_events.csv, b1_pairs.csv.

    python b1_runs.py --runs ../data/runs --sept ../data/runs_cpitr_and_p2 --out <new folder>
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

import psweep_common as P

ETA1 = 0.1
R1_OK = re.compile(r"\[SA\] R1 sharpened eta_J ([0-9.eE+-]+) -> ([0-9.eE+-]+)")
R1_FAIL = re.compile(r"\[SA\] R1 gain discipline FAILED at k=(\d+): eta_J ([0-9.eE+-]+) -> ([0-9.eE+-]+)")
R1_SOLVE = re.compile(r"\[SA\] R1 solve at k=(\d+)")


def run_row(name, src, p, arm, seed, S, L):
    sa = S.get("sa", {}) or {}
    by = sa.get("solves_by_role", {}) or {}
    c = np.asarray(S["c_final"], float)
    chi_ex = P.chi_exact(c)
    r3 = sa.get("r3_attempts") or []
    cert = bool(S["terminal_certificate"])
    certifying = S["best_certified_bound"] if cert else float("nan")
    pde = int(by.get("R1", 0)) + (1 + p) * (int(by.get("R2", 0)) + int(by.get("R3", 0)))
    acc_rows = [r for r in L if str(r.get("accepted")) == "1" and P.f(r["pred"]) > 0]
    rej = [r for r in L if str(r.get("accepted")) == "0" and P.f(r["pred"]) > 0]
    cert_lim = [r for r in rej if P.f(r["rho_raw"]) >= ETA1]
    return dict(run=name, source=src, p=p, arm=arm, seed=seed, status=S["status"], certified=cert,
                certifying_bound_over_tol=certifying / P.TOL,
                r3_tests=";".join(f"k{a['k']}:{a['bound'] / P.TOL:.3f}" for a in r3),
                reported_returned_bound_over_tol=S["returned_bound"] / P.TOL,
                chi_exact_at_return_over_tol=chi_ex / P.TOL, exact_test_passes=bool(chi_ex <= P.TOL),
                J_at_return=P.J_exact(c), dist_to_Astar=float(np.linalg.norm(c - P.a_star(p))),
                iterations=S["iters"], accepted_steps=S["accepts"], rejected_steps=len(rej),
                rejected_certificate_limited=len(cert_lim),
                solve_events=int(sa.get("solves_spent", 0) or 0), R1=int(by.get("R1", 0)), R2=int(by.get("R2", 0)),
                R3=int(by.get("R3", 0)), pde_solves=pde,
                mode_A_entries=";".join(map(str, sa.get("mode_A_iters", []) or [])),
                anchored_rows=sa.get("anchored_rows"), wall_h=S["wall_seconds"] / 3600,
                offline_h=S["offline_seconds"] / 3600, eta_g_k0=P.f(L[0]["eta_g"]), eta_J_k0=P.f(L[0]["eta_J"]))


def compare(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        d = sorted(k for k in set(a[i]) | set(b[i]) if k != "t" and a[i].get(k) != b[i].get(k))
        if d:
            return i, d
    return (None, []) if len(a) == len(b) else (n, ["(row count)"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--sept", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    names = ["b1_runs.csv", "b1_iterations.csv", "b1_r1_events.csv", "b1_pairs.csv"]
    for n in names:
        if os.path.exists(os.path.join(A.out, n)):
            sys.exit(f"{n} exists")
    runs, iters, r1, pairs = [], [], [], []
    sept = {}
    for d in sorted(glob.glob(os.path.join(A.sept, "p*_*_s*"))):
        pr = P.parse_run(os.path.basename(d))
        if pr is None or pr[0] > 16:
            continue
        S, L = P.load_summary(d), P.load_log(d)
        if S is None or L is None:
            continue
        sept[os.path.basename(d)] = (S, L)
        runs.append(run_row(os.path.basename(d), "september", *pr, S, L))
    for d in sorted(glob.glob(os.path.join(A.runs, "fix_p*_sa_s*"))):
        jid = os.path.basename(d)
        m = re.match(r"fix_p(\d+)_sa_s(\d+)$", jid)
        p, seed = int(m.group(1)), int(m.group(2))
        cd = os.path.join(d, "run", "c2p_heat1d_pmodes")
        S = json.load(open(os.path.join(cd, "summary.json")))
        L = list(csv.DictReader(open(os.path.join(cd, "log.csv"))))
        runs.append(run_row(jid, "v2 (fix)", p, "sa", seed, S, L))
        C = P.centres(L, p)
        for i, r in enumerate(L):
            ck = C[i]
            chi_l, eg, Jt, eJ = P.f(r["chi"]), P.f(r["eta_g"]), P.f(r["J_th"]), P.f(r["eta_J"])
            che, Je = P.chi_exact(ck), P.J_exact(ck)
            step = P.f(r["pred"]) > 0 and r.get("accepted") in ("0", "1")
            iters.append(dict(run=jid, p=p, seed=seed, row=i, k=int(P.f(r["k"])), mode=r.get("mode"),
                              sa_mode=r.get("sa_mode"), sa_event=r.get("sa_event"), sa_anchored=r.get("sa_anchored"),
                              accepted=r.get("accepted"), rho=P.f(r["rho"]), rho_raw=P.f(r["rho_raw"]),
                              pred=P.f(r["pred"]), eta_J=eJ, eta_J_cand=P.f(r.get("eta_J_cand")),
                              sum_etaJ=P.f(r.get("sum_etaJ")), chi_logged=chi_l, eta_g=eg,
                              chi_exact=che, J_theta=Jt, J_exact=Je,
                              ratio_chi_error_to_eta_g=abs(chi_l - che) / eg if eg > 0 else float("inf"),
                              ratio_J_error_to_eta_J=abs(Jt - Je) / eJ if eJ > 0 else float("inf"),
                              rejection=("" if not step or r["accepted"] == "1" else
                                         ("certificate-limited" if P.f(r["rho_raw"]) >= ETA1 else "model")),
                              seconds=P.f(r["t"])))
        txt = open(os.path.join(d, "stdout.txt"), errors="replace").read()
        ks = [int(x) for x in R1_SOLVE.findall(txt)]
        oks = R1_OK.findall(txt)
        fails = R1_FAIL.findall(txt)
        fi = 0
        oi = 0
        for k in ks:
            if fi < len(fails) and int(fails[fi][0]) == k:
                r1.append(dict(run=jid, p=p, k=k, outcome="gain discipline failed", eta_J_before=float(fails[fi][1]),
                               eta_J_after=float(fails[fi][2])))
                fi += 1
            elif oi < len(oks):
                r1.append(dict(run=jid, p=p, k=k, outcome="sharpened", eta_J_before=float(oks[oi][0]),
                               eta_J_after=float(oks[oi][1]), factor=float(oks[oi][0]) / float(oks[oi][1])))
                oi += 1
        for arm in ("base", "sa"):
            key = f"p{p:02d}_{arm}_s{seed}"
            if key in sept:
                i, cols = compare(sept[key][1], L)
                first_solve_new = next((j for j, r in enumerate(L) if int(P.f(r.get("sa_solves")) or 0) > 0), None)
                pairs.append(dict(run=jid, against=key, rows_new=len(L), rows_september=len(sept[key][1]),
                                  first_differing_row=i, columns=";".join(cols[:12]),
                                  first_row_after_a_solve_new=first_solve_new))
    for n, rows in zip(names, (runs, iters, r1, pairs)):
        P.write_csv(os.path.join(A.out, n), rows)
    print("\nrun                  src         status                         cert  certifying  reported  exact chi  solves(R1/R2/R3) pde  iters acc")
    for r in runs:
        print(f"{r['run']:20s} {r['source']:10s} {r['status']:30s} {str(r['certified']):5s} {r['certifying_bound_over_tol']:9.3f} "
              f"{r['reported_returned_bound_over_tol']:9.3f} {r['chi_exact_at_return_over_tol']:9.3f}  "
              f"{r['solve_events']}({r['R1']}/{r['R2']}/{r['R3']})  {r['pde_solves']:3d}  {r['iterations']:3d} {r['accepted_steps']:3d}")
    v = [x for x in iters if x["ratio_J_error_to_eta_J"] > 1 or x["ratio_chi_error_to_eta_g"] > 1]
    print(f"\naudit: {len(iters)} rows of the new runs, violations {len(v)}; max |J_th-J|/eta_J "
          f"{max(x['ratio_J_error_to_eta_J'] for x in iters):.3g}, max |chi-chi_exact|/eta_g "
          f"{max(x['ratio_chi_error_to_eta_g'] for x in iters):.3g}")
    for r in r1:
        print("R1", r)
    for r in pairs:
        print("pair", r)


if __name__ == "__main__":
    main()
