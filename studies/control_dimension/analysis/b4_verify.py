#!/usr/bin/env python3
"""Independent checks of the p-sweep analysis (b1, b2).

V1  exact criticality at the returned control of every new run: the closed form (psweep_common)
    against the p-mode reference solver (psweep_src/solvers_pmodes.C2Heat1DP at nq = 240, gradient
    by its own assembly), relative difference;
V2  certified runs: the certifying bound of b1 equals the last anchored terminal test of the run
    (summary r3_attempts) and the value in the console line 'CERTIFIED STOP (anchored)', and is <= tol;
    it agrees with the exact criticality at the returned control;
V3  row identity of the fix runs and the CPITR runs up to the first solve: a second implementation (rows as
    tuples of strings, wall clock dropped) gives the same first differing row as b1_pairs.csv;
V4  certified counts per p and arm from the summaries directly equal those of b1_runs.csv;
V5  b2: the reference values are the medians of the three p = 4 calibrations and every ratio is
    eta / reference.

Output (new file): <results>/b4_verify.txt.

    python b4_verify.py --runs ../data/runs --sept ../data/runs_cpitr_and_p2 --pkg .. --revised ../../.. \\
        --results <folder with the outputs of b1 and b2>
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys

import numpy as np

import psweep_common as P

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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("--runs", "--sept", "--pkg", "--revised", "--results"):
        ap.add_argument(a, required=True)
    A = ap.parse_args()
    out = os.path.join(A.results, "b4_verify.txt")
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    sys.path.insert(0, os.path.join(A.pkg, "psweep_src"))
    sys.path.insert(0, os.path.join(A.revised, "src"))
    from solvers_pmodes import C2Heat1DP
    runs = {r["run"]: r for r in csv.DictReader(open(os.path.join(A.results, "b1_runs.csv")))}
    worst = 0.0
    for d in sorted(glob.glob(os.path.join(A.runs, "fix_p*_sa_s*"))):
        S = json.load(open(os.path.join(d, "run", "c2p_heat1d_pmodes", "summary.json")))
        c = np.asarray(S["c_final"], float)
        sol = C2Heat1DP(p=c.size, nq=240)
        _, g = sol.reduced(c)
        chi_sol = P.chi_box(c, g)
        chi_cf = P.chi_exact(c)
        worst = max(worst, abs(chi_sol - chi_cf) / chi_cf)
    check("V1 exact criticality at the returned controls: closed form = reference solver", worst < 1e-6,
          f"max relative difference {worst:.1e}")
    ok, det = True, []
    for jid, r in runs.items():
        if r["source"] != "v2 (fix)" or r["certified"] != "True":
            continue
        d = os.path.join(A.runs, jid)
        S = json.load(open(os.path.join(d, "run", "c2p_heat1d_pmodes", "summary.json")))
        last = S["sa"]["r3_attempts"][-1]["bound"]
        txt = open(os.path.join(d, "stdout.txt"), errors="replace").read()
        m = re.findall(r"CERTIFIED STOP \(anchored\): chi_a\+eta_g\^h=([0-9.eE+-]+) <= tol", txt)
        b = float(r["certifying_bound_over_tol"]) * P.TOL
        chi_ex = float(r["chi_exact_at_return_over_tol"]) * P.TOL
        good = (abs(b - last) <= 1e-15 and m and abs(float(m[-1]) - b) <= 5e-4 * b and b <= P.TOL
                and abs(b - chi_ex) <= 0.01 * chi_ex)
        ok &= bool(good)
        det.append(f"{jid} {b / P.TOL:.3f} tol (exact chi {chi_ex / P.TOL:.3f})")
    check("V2 certifying bounds = last anchored terminal test = console value, <= tol, close to the exact chi", ok,
          "; ".join(det))
    pairs = list(csv.DictReader(open(os.path.join(A.results, "b1_pairs.csv"))))
    ok = True
    for pr in pairs:
        a, ha = rows_of(os.path.join(A.sept, pr["against"], "c2p_heat1d_pmodes", "log.csv"))
        b, hb = rows_of(os.path.join(A.runs, pr["run"], "run", "c2p_heat1d_pmodes", "log.csv"))
        same_head = ha == hb
        first = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
        if first is None and len(a) != len(b):
            first = min(len(a), len(b))
        ok &= same_head and str(first if first is not None else "") == pr["first_differing_row"]
    check("V3 first differing row of every pair reproduced by a second implementation", ok, f"{len(pairs)} pairs")
    cnt = {}
    for d in glob.glob(os.path.join(A.runs, "fix_p*_sa_s*")):
        p = int(re.search(r"fix_p(\d+)", d).group(1))
        S = json.load(open(os.path.join(d, "run", "c2p_heat1d_pmodes", "summary.json")))
        cnt.setdefault(p, [0, 0])
        cnt[p][0] += bool(S["terminal_certificate"])
        cnt[p][1] += 1
    tab = {}
    for r in runs.values():
        if r["source"] == "v2 (fix)":
            tab.setdefault(int(r["p"]), [0, 0])
            tab[int(r["p"])][0] += r["certified"] == "True"
            tab[int(r["p"])][1] += 1
    check("V4 certified counts of the new runs per p", cnt == tab, json.dumps({k: f"{v[0]}/{v[1]}" for k, v in sorted(cnt.items())}))
    cal = list(csv.DictReader(open(os.path.join(A.results, "b2_calibration.csv"))))
    sel = json.load(open(os.path.join(A.results, "b2_selection.json")))
    ref = [r for r in cal if r["p"] == "4"]
    gm = statistics.median(float(r["eta_g_c0"]) for r in ref)
    jm = statistics.median(float(r["eta_J_c0"]) for r in ref)
    ok = abs(gm - sel["reference"]["eta_g"]) == 0 and abs(jm - sel["reference"]["eta_J"]) == 0
    ok &= all(abs(float(r["eta_g_over_ref"]) - float(r["eta_g_c0"]) / gm) < 1e-12 and
              abs(float(r["eta_J_over_ref"]) - float(r["eta_J_c0"]) / jm) < 1e-12 for r in cal)
    check("V5 calibration reference = median of the three p = 4 jobs; ratios consistent", ok)
    say("ALL PASS" if OK[0] else "SOME CHECKS FAILED")
    open(out, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
