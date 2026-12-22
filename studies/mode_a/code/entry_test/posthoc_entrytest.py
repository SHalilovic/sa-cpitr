#!/usr/bin/env python3
"""Effect of the anchored terminal test at Mode A entries, derived from the logs of runs made
with the futility-count fix (or unchanged by it).

The entry test (entrytest.py) acts at the R2 entries made before the step of an iteration:
E1 and the budget-first of the futility rule outside tolerance.  Right after the entry the
centre is recertified; for arm on (Mode A applied, as in the supplement) the log row of that
iteration keeps exactly this certificate: chi is not recomputed later in the iteration and
the gradient certificate at the Mode A centre is the solver's eta_g^h.  The test changes a
run in two ways only:

  1. if the logged bound of such a row is <= tol, the run stops there as certified, at the
     entry centre (the earlier run went on with the step of that iteration);
  2. otherwise the bound enters the best-iterate record; the record drives no decision
     (test_entrytest.py, check 4), so the trajectory is unchanged and only the returned
     control can change: the run returns the best record when it stops uncertified and the
     record is below the bound of its last iterate (the return rule of the loop).

Arm off of the forks is not analysed: there the entry is suppressed, the gradient
certificate at the centre is the surrogate's and later refinements in the same iteration
change the logged value, so the log does not hold the entry bound exactly; arm off is a
device of the forks, not the supplement's algorithm.

For every arm on of the biased-gradient and stress forks (the rerun with the futility-count
fix where there is one, the earlier run otherwise, which that fix leaves unchanged) and for
any run folder given with --extra: the eligible entries, whether the run would stop at an
entry, the record and returned control before and after, and for a changed returned control
the post hoc exact test, J / J* - 1 and the distance to the reference optimum.

Output (new file): posthoc_entrytest.csv

    python posthoc_entrytest.py --e1fix_runs <runs_modeA_e1fix> --regimeA_runs <runs> --stress_runs <runs> \\
        --supp $SACPITR_SUPP --out ../results/posthoc_entrytest.csv [--extra name=<arm folder> ...]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stress_common as sc  # noqa: E402


def eligible_entries(d):
    """Iterations with an R2 entry made before the step: E1, or budget-first of the futility
    rule with role R2.  Returns {k: trigger}; iterations with two entries are flagged."""
    S = d["S"]
    bfe = (S.get("sa", {}) or {}).get("budget_first_events") or S.get("budget_first_events") or []
    fut_r2 = {int(b["k"]) for b in bfe if b.get("reason") == "futility" and b.get("role") == "R2"}
    out = {}
    for e in d["F"]:
        if not e.get("applied", True):
            continue
        k, t = int(e["k"]), sc.trigger_of(e)
        if t.startswith("E1") or (t.startswith("budget-first") and k in fut_r2 and "dead zone" not in t):
            out[k] = (out[k] + ";" + t) if k in out else t
    return out


def predict(d):
    S, rows, p = d["S"], d["rows"], d["p"]
    tol = float(S.get("constants", {}).get("tol", 1e-4))
    E = eligible_entries(d)
    by_k = {int(r["k"]): (i, r) for i, r in enumerate(rows)}
    cands = []
    for k, t in sorted(E.items()):
        if ";" in t or k not in by_k:
            continue
        i, r = by_k[k]
        centre = sc.centre_of_row(rows, i, p)
        if centre is None:                  # no entry can happen in iteration 0
            continue
        cands.append(dict(k=k, trigger=t, bound=sc.bound(r), centre=np.asarray(centre, float),
                          step_accepted=bool(sc.accepted_step(r))))
    old_best = float(S.get("best_certified_bound") or float("inf"))
    old_ret = np.asarray(S["c_final"], float)
    status = S["status"]
    rec = dict(entries=";".join(f"k{c['k']}:{c['trigger']}:{c['bound'] / tol:.4g}tol" for c in cands),
               status_before=status, logged_iterations_before=len(rows), best_before_over_tol=old_best / tol)
    cert = next((c for c in cands if c["bound"] <= tol), None)
    if cert is not None:
        rec.update(status_after="certified_critical_anchored", logged_iterations_after=cert["k"] + 1,
                   certified_at_entry_k=cert["k"], best_after_over_tol=cert["bound"] / tol,
                   returned_after=cert["centre"], certified_before_at_same_centre=bool(
                       status.startswith("certified") and np.max(np.abs(old_ret - cert["centre"])) == 0))
        return rec, tol
    certified = status.startswith("certified") or status == "gap_target_reached"
    best_val, best_pt = old_best, None
    for c in cands:
        if c["bound"] < best_val:
            best_val, best_pt = c["bound"], c["centre"]
    ret = old_ret
    if best_pt is not None and not certified:
        term = sc.bound(rows[-1]) if rows else float("inf")
        if best_val < term:
            ret = best_pt
    rec.update(status_after=status, logged_iterations_after=len(rows), certified_at_entry_k=None,
               best_after_over_tol=best_val / tol, returned_after=ret, certified_before_at_same_centre=None)
    return rec, tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1fix_runs", required=True)
    ap.add_argument("--regimeA_runs", required=True)
    ap.add_argument("--stress_runs", required=True)
    ap.add_argument("--supp", default=os.environ.get("SACPITR_SUPP"))
    ap.add_argument("--extra", nargs="*", default=[], help="name=<arm folder> of further runs (e.g. CPU pilots)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    T = sc.truth_tools(os.path.abspath(a.supp))
    runs = []
    for fork, root in (("biased-gradient", a.regimeA_runs), ("stress", a.stress_runs)):
        for fx in sorted(os.listdir(root)):
            ad = os.path.join(root, fx, "on")
            if not os.path.isdir(ad):
                continue
            nd = os.path.join(a.e1fix_runs, fx, "on")
            runs.append((fork, fx, nd if os.path.isdir(nd) else ad, "rerun with the futility fix" if os.path.isdir(nd) else "earlier"))
    for x in a.extra:
        name, path = x.split("=", 1)
        runs.append(("extra", name, path, "given"))
    out = []
    for fork, fx, ad, src in runs:
        d = sc.load_arm(ad)
        if d is None or d["S"] is None:
            continue
        rec, tol = predict(d)
        key = sc.case_key(d["case"])
        old_ret = np.asarray(d["S"]["c_final"], float)
        new_ret = rec.pop("returned_after")
        changed = bool(np.max(np.abs(new_ret - old_ret)) > 0)
        row = dict(fork=fork, fixture=fx, source=src, **rec, returned_control_changes=changed)
        if changed:
            for tag, c in (("before", old_ret), ("after", new_ret)):
                tr = sc.truth_at(T, key, c, d["S"])
                row[f"exact_over_tol_{tag}"] = tr["exact_bound"] / tol
                row[f"J_rel_{tag}"] = tr["J_solver"] / tr["J_ref"] - 1.0 if key != "case2" else float("nan")
                row[f"dist_{tag}"] = tr["dist_to_ref"]
        out.append(row)
        flag = ("stops at entry k=%s" % rec["certified_at_entry_k"]) if rec["certified_at_entry_k"] is not None else ""
        print(f"{fork:15s} {fx:22s} {src[:7]:7s} entries[{rec['entries']}] {flag} returned changes: {changed}", flush=True)
    keys = []
    for r in out:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    print(f"wrote {a.out}: {len(out)} runs, {sum(1 for r in out if r['certified_at_entry_k'] is not None)} stop at an "
          f"entry, {sum(1 for r in out if r['returned_control_changes'])} change their returned control")


if __name__ == "__main__":
    main()
