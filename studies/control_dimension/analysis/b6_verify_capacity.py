#!/usr/bin/env python3
"""Independent checks of the capacity analysis (b5_capacity.py), in the manner of b4_verify.py.

W1  exact criticality at the returned control of all six runs: the closed form (psweep_common)
    against the p-mode reference solver (psweep_src/solvers_pmodes.C2Heat1DP at nq = 240), relative
    difference;
W2  certified runs: the certifying bound of b5 equals the last anchored terminal test of the run
    (summary r3_attempts) and the value of the console line 'CERTIFIED STOP (anchored)', is <= tol and
    agrees with the exact criticality at the returned control to 1 %;
W3  pairs SA-CPITR / CPITR of the same seed: a second implementation (rows as tuples of strings, wall
    clock dropped) gives the first differing row of b5_pairs.csv, and that row is the first SA row
    after a solve;
W4  certified counts per arm from the summaries directly equal those of b5_runs.csv;
W5  the capacity of every job (run_manifest.json) is the configuration chosen for p = 8 in
    data/capacity_selection.json, and the chosen configuration follows the stated rule
    (first in grid order with r <= 1, otherwise the smallest r);
W6  returned controls: for each seed, the largest componentwise difference between the controls of
    the two arms (whether SA-CPITR certifies the control at which CPITR stops).

Output (new file): <results>/b6_verify.txt.

    python b6_verify_capacity.py --runs ../data/runs --tar_results ../data --pkg .. --revised ../../.. \\
        --results <folder with the outputs of b5>
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import psweep_common as P  # noqa: E402

L, OK = [], [True]


def say(s):
    print(s)
    L.append(s)


def check(name, ok, detail=""):
    say(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    OK[0] &= bool(ok)


def rows_of(path):
    with open(path) as fh:
        r = list(csv.reader(fh))
    head, body = r[0], r[1:]
    it = head.index("t")
    return [tuple(v for j, v in enumerate(row) if j != it) for row in body], [h for j, h in enumerate(head) if j != it]


def summ(d):
    return json.load(open(os.path.join(d, "run", "c2p_heat1d_pmodes", "summary.json")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("--runs", "--tar_results", "--pkg", "--revised", "--results"):
        ap.add_argument(a, required=True)
    A = ap.parse_args()
    out = os.path.join(A.results, "b6_verify.txt")
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    sys.path.insert(0, os.path.join(A.pkg, "psweep_src"))
    sys.path.insert(0, os.path.join(A.revised, "src"))
    from solvers_pmodes import C2Heat1DP
    runs = {r["run"]: r for r in csv.DictReader(open(os.path.join(A.results, "b5_runs.csv")))}
    dirs = sorted(glob.glob(os.path.join(A.runs, "cap_p08_*_s*")))

    worst, det = 0.0, []
    for d in dirs:
        c = np.asarray(summ(d)["c_final"], float)
        _, g = C2Heat1DP(p=c.size, nq=240).reduced(c)
        chi_sol, chi_cf = P.chi_box(c, g), P.chi_exact(c)
        worst = max(worst, abs(chi_sol - chi_cf) / chi_cf)
        det.append(f"{os.path.basename(d)} {chi_sol / P.TOL:.4f}")
    check("W1 exact criticality at the returned controls: closed form = reference solver", worst < 1e-6,
          f"max relative difference {worst:.1e}; reference-solver chi/tol: " + ", ".join(det))

    ok, det = True, []
    for jid, r in runs.items():
        if r["certified"] != "True":
            continue
        d = os.path.join(A.runs, jid)
        S = summ(d)
        last = S["sa"]["r3_attempts"][-1]["bound"]
        txt = open(os.path.join(d, "stdout.txt"), errors="replace").read()
        m = re.findall(r"CERTIFIED STOP \(anchored\): chi_a\+eta_g\^h=([0-9.eE+-]+) <= tol", txt)
        b = float(r["certifying_bound_over_tol"]) * P.TOL
        chi_ex = float(r["chi_exact_at_return_over_tol"]) * P.TOL
        good = (abs(b - last) <= 1e-15 and m and abs(float(m[-1]) - b) <= 5e-4 * b and b <= P.TOL
                and abs(b - chi_ex) <= 0.01 * chi_ex)
        ok &= bool(good)
        det.append(f"{jid} {b / P.TOL:.3f} tol (exact chi {chi_ex / P.TOL:.3f}, console {m[-1] if m else 'missing'})")
    check("W2 certifying bounds = last anchored terminal test = console value, <= tol, close to the exact chi", ok,
          "; ".join(det))

    pairs = list(csv.DictReader(open(os.path.join(A.results, "b5_pairs.csv"))))
    ok = True
    for pr in pairs:
        a, ha = rows_of(os.path.join(A.runs, pr["base"], "run", "c2p_heat1d_pmodes", "log.csv"))
        b, hb = rows_of(os.path.join(A.runs, pr["sa"], "run", "c2p_heat1d_pmodes", "log.csv"))
        first = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
        if first is None and len(a) != len(b):
            first = min(len(a), len(b))
        ok &= ha == hb and str(first) == pr["first_differing_row"] == pr["first_row_after_a_solve_sa"]
    check("W3 pairs identical up to the first SA solve, reproduced by a second implementation", ok, f"{len(pairs)} pairs")

    cnt, tab = {}, {}
    for d in dirs:
        arm = os.path.basename(d).split("_")[2]
        cnt.setdefault(arm, [0, 0])
        cnt[arm][0] += bool(summ(d)["terminal_certificate"])
        cnt[arm][1] += 1
    for r in runs.values():
        tab.setdefault(r["arm"], [0, 0])
        tab[r["arm"]][0] += r["certified"] == "True"
        tab[r["arm"]][1] += 1
    check("W4 certified counts per arm", cnt == tab, json.dumps({k: f"{v[0]}/{v[1]}" for k, v in sorted(cnt.items())}))

    sel = json.load(open(os.path.join(A.tar_results, "capacity_selection.json")))
    cand = sel["candidates"]["8"]
    hit = [c for c in cand if c["r"] <= 1]
    rule = hit[0] if hit else min(cand, key=lambda c: (c["r"], c["order"]))
    chosen = sel["chosen"]["8"]["config"]
    ok = rule["config"] == chosen
    for d in dirs:
        job = json.load(open(os.path.join(d, "run", "run_manifest.json")))["job"]
        ok &= {k: job[k] for k in ("width", "n_col", "offline_epochs")} == chosen
    check("W5 capacity of all jobs = configuration chosen by the rule for p = 8", ok,
          f"{chosen}, r = {sel['chosen']['8']['r']:.3f}, target reached: {sel['chosen']['8']['target_reached']}")

    det = []
    for s in (0, 1, 2):
        ca = np.asarray(summ(os.path.join(A.runs, f"cap_p08_sa_s{s}"))["c_final"], float)
        cb = np.asarray(summ(os.path.join(A.runs, f"cap_p08_base_s{s}"))["c_final"], float)
        det.append(f"seed {s}: max |c_SA - c_CPITR| = {np.max(np.abs(ca - cb)):.3e}")
    say("INFO  W6 returned controls of the two arms  [" + "; ".join(det) + "]")
    say("ALL PASS" if OK[0] else "SOME CHECKS FAILED")
    open(out, "w").write("\n".join(L) + "\n")
    return 0 if OK[0] else 1


if __name__ == "__main__":
    sys.exit(main())
