#!/usr/bin/env python3
"""The p-sweep at p = 8 with the capacity chosen by the capacity rule
(data/capacity_selection.json), SA-CPITR (budget 5) and CPITR (budget 0), seeds 0-2.

Checks and outputs (new files in --out):
  b5_checks.csv      runner manifests (structure via tools/validate_manifest.py, exit 0, results
                     present, pinned inputs unchanged during the run and equal to the local package
                     and of the supplement),
                     run manifests (loop from src/ of the supplement, case from psweep_src, anchored-
                     certificate monitor), the capacity actually used (width, collocation points,
                     epochs from run_manifest.json);
  b5_runs.csv        per run: run_row() of b1_runs.py (status, certifying and reported bound, exact
                     chi at the returned control, solves by role, PDE solves, iterations);
  b5_iterations.csv  per logged row, both arms: |J_theta - J| / eta_J and |chi - chi_exact| / eta_g
                     at the trust-region centre, against the closed form of psweep_common.py;
  b5_pairs.csv       SA-CPITR against CPITR of the same seed, row by row: first differing row and the
                     first row after a solve (the two arms share the network up to the first solve).
Reuses psweep_common.py and run_row()/compare() of b1_runs.py.

    python b5_capacity.py --runs ../data/runs --tar_results ../data --pkg .. --revised ../../.. \\
        --campaign_runs <b1_runs.csv> --out <new folder>
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import psweep_common as P  # noqa: E402
from b1_runs import run_row, compare, R1_OK, R1_FAIL, R1_SOLVE  # noqa: E402


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write(path, rows):
    if os.path.exists(path):
        sys.exit(f"{path} exists")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("--runs", "--tar_results", "--pkg", "--revised", "--campaign_runs", "--out"):
        ap.add_argument(a, required=True)
    A = ap.parse_args()
    val = os.path.join(A.pkg, "tools", "validate_manifest.py")
    sel = json.load(open(os.path.join(A.tar_results, "capacity_selection.json")))
    checks, runs, iters, pairs, logs = [], [], [], [], {}
    for d in sorted(glob.glob(os.path.join(A.runs, "cap_p08_*_s*"))):
        jid = os.path.basename(d)
        arm, seed = jid.split("_")[2], int(jid[-1])
        m = json.load(open(os.path.join(d, "manifest.json")))
        r = subprocess.run([sys.executable, val, os.path.join(d, "manifest.json")], capture_output=True, text=True)
        unchanged = local = 0
        for inp in m["input_artifacts"]:
            path = inp["path"]
            unchanged += inp["sha256"] == inp["sha256_after"]
            if path == "psweep_v2/results/capacity_selection.json":
                loc = os.path.join(A.tar_results, "capacity_selection.json")
            elif path.startswith("psweep_v2/"):
                loc = os.path.join(A.pkg, path[len("psweep_v2/"):])
            elif path == "supplementary_code_revised/REVISED_FILES.json":
                loc = os.path.join(A.pkg, "data", "REVISED_FILES.json")   # kept with the run records
            elif path.startswith("supplementary_code_revised/"):
                loc = os.path.join(A.revised, path[len("supplementary_code_revised/"):])
            else:
                loc = None
            local += bool(loc and os.path.exists(loc) and sha(loc) == inp["sha256"])
        rm = json.load(open(os.path.join(d, "run", "run_manifest.json")))
        job = rm["job"]
        mon = rm["anchor_monitor"]
        checks.append(dict(job=jid, manifest_valid=r.returncode == 0, exit_status=m["run"]["exit_status"],
                           missing_results=len(m["run"]["missing_results"]), invalid_results=len(m["run"]["invalid_results"]),
                           pinned_inputs=len(m["input_artifacts"]), unchanged_during_run=unchanged,
                           equal_to_local_or_tar_copy=local, loop_from_revised_src=rm["loop_from_revised_src"],
                           case_from_psweep_src=rm["case_from_psweep_src"], anchor_requests=mon["attempts"],
                           anchored=mon["anchored"], anchor_not_evaluated=mon["skips"],
                           width=job.get("width"), n_col=job.get("n_col"), epochs=job.get("offline_epochs"), solve_budget=job.get("solve_budget"),
                           runtime_h=m["run"]["runtime_seconds"] / 3600, run_status=rm["status"]))
        cd = os.path.join(d, "run", "c2p_heat1d_pmodes")
        S = json.load(open(os.path.join(cd, "summary.json")))
        L = list(csv.DictReader(open(os.path.join(cd, "log.csv"))))
        logs[(arm, seed)] = L
        runs.append(run_row(jid, "night 2 (capacity)", 8, arm, seed, S, L))
        C = P.centres(L, 8)
        for i, row in enumerate(L):
            ck = C[i]
            chi_l, eg, Jt, eJ = P.f(row["chi"]), P.f(row["eta_g"]), P.f(row["J_th"]), P.f(row["eta_J"])
            che, Je = P.chi_exact(ck), P.J_exact(ck)
            iters.append(dict(run=jid, arm=arm, seed=seed, row=i, k=int(P.f(row["k"])), accepted=row.get("accepted"),
                              chi_logged=chi_l, eta_g=eg, chi_exact=che, J_theta=Jt, eta_J=eJ, J_exact=Je,
                              ratio_J_error_to_eta_J=abs(Jt - Je) / eJ if eJ > 0 else float("inf"),
                              ratio_chi_error_to_eta_g=abs(chi_l - che) / eg if eg > 0 else float("inf")))
        txt = open(os.path.join(d, "stdout.txt"), errors="replace").read()
        runs[-1]["R1_sharpened"] = ";".join(f"{float(a)/float(b):.0f}x" for a, b in R1_OK.findall(txt))
        runs[-1]["R1_failed"] = len(R1_FAIL.findall(txt))
        runs[-1]["R1_solve_k"] = ";".join(R1_SOLVE.findall(txt))
    for seed in (0, 1, 2):
        a, b = logs.get(("sa", seed)), logs.get(("base", seed))
        if a and b:
            i, cols = compare(b, a)
            first_solve = next((j for j, r in enumerate(a) if int(P.f(r.get("sa_solves")) or 0) > 0), None)
            pairs.append(dict(sa=f"cap_p08_sa_s{seed}", base=f"cap_p08_base_s{seed}", rows_sa=len(a), rows_base=len(b),
                              first_differing_row=i, columns=";".join(cols[:10]), first_row_after_a_solve_sa=first_solve))
    os.makedirs(A.out, exist_ok=True)
    write(os.path.join(A.out, "b5_checks.csv"), checks)
    write(os.path.join(A.out, "b5_runs.csv"), runs)
    write(os.path.join(A.out, "b5_iterations.csv"), iters)
    write(os.path.join(A.out, "b5_pairs.csv"), pairs)
    camp = [r for r in csv.DictReader(open(A.campaign_runs)) if r["p"] == "8"]

    print("capacity selection (tar):", json.dumps(sel)[:400])
    ok = all(c["manifest_valid"] and c["exit_status"] == 0 and c["missing_results"] == 0 and c["invalid_results"] == 0
             and c["unchanged_during_run"] == c["pinned_inputs"] == c["equal_to_local_or_tar_copy"]
             and c["loop_from_revised_src"] and c["case_from_psweep_src"] and c["anchor_not_evaluated"] == 0 for c in checks)
    print(f"checks: {len(checks)} jobs, all pass: {ok}")
    for c in checks:
        print(f"  {c['job']:18s} inputs {c['equal_to_local_or_tar_copy']}/{c['pinned_inputs']} width {c['width']} "
              f"n_col {c['n_col']} epochs {c['epochs']} anchored {c['anchored']}/{c['anchor_requests']} "
              f"skipped {c['anchor_not_evaluated']} {c['runtime_h']:.2f} h")
    print("\nrun                certified certifying reported  exact_chi  events(R1/R2/R3) pde iters acc  R1")
    for r in runs + [dict(r, run=r["run"] + " (campaign)") for r in camp]:
        print(f"{r['run']:28s} {str(r['certified']):5s} {float(r['certifying_bound_over_tol']):8.3f} "
              f"{float(r['reported_returned_bound_over_tol']):8.3f} {float(r['chi_exact_at_return_over_tol']):8.3f}  "
              f"{r['solve_events']}({r['R1']}/{r['R2']}/{r['R3']})  {r['pde_solves']:>3}  {r['iterations']:>3} {r['accepted_steps']:>3}"
              f"  {r.get('R1_sharpened', '')}")
    v = [x for x in iters if x["ratio_J_error_to_eta_J"] > 1 or x["ratio_chi_error_to_eta_g"] > 1]
    print(f"\naudit: {len(iters)} rows (both arms), violations {len(v)}; max |J_th-J|/eta_J "
          f"{max(x['ratio_J_error_to_eta_J'] for x in iters):.3g}, max |chi-chi_exact|/eta_g "
          f"{max(x['ratio_chi_error_to_eta_g'] for x in iters):.3g}")
    for p_ in pairs:
        print("pair", p_)
    return 0 if ok and not v else 1


if __name__ == "__main__":
    sys.exit(main())
