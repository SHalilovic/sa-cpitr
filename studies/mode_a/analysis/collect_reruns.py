#!/usr/bin/env python3
"""Rows of the ten runs with a Mode A entry (policy study and out-of-distribution study), collected
from their records in data/reruns/ with the repository's experiments/collect_runs.py, and compared
with the rows of data/policy_study/policy_runs.csv and data/ood/ood_runs.csv.

    python collect_reruns.py --out <new csv>
"""
import argparse, csv, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUPP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(SUPP, "experiments"))
import collect_runs as CR  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--out", required=True)
A = ap.parse_args()
if os.path.exists(A.out):
    sys.exit(f"{A.out} exists")
ref = json.load(open(os.path.join(SUPP, "src", "solvers", "reference_optima.json")))
shipped = {}
for t in ("data/policy_study/policy_runs.csv", "data/ood/ood_runs.csv"):
    for r in csv.DictReader(open(os.path.join(SUPP, t))):
        shipped[r["path"]] = r
rows, bad = [], 0
for run in sorted(glob.glob(os.path.join(HERE, "..", "data", "reruns", "*"))):
    for path in glob.glob(os.path.join(run, "**", "summary.json"), recursive=True):
        cwd = os.getcwd(); os.chdir(run)
        rel = os.path.relpath(path, run)
        row = CR.one(rel, ref)
        if "ood_runs" in rel:
            S = json.load(open(rel)); lo, hi, level = CR.box_of(S)
            row["ood_level"] = level
            row["arm"] = "frozen" if row.get("frozen") else ("sa" if int(row.get("solve_budget") or 0) > 0 else "base")
            row.update(CR.trajectory(rel, lo, hi))
        os.chdir(cwd)
        s = shipped[row["path"]]
        for k, v in row.items():
            a, b = "" if v is None else str(v), s.get(k, "")
            if a != b:
                try:
                    if abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(b))):
                        continue
                except ValueError:
                    pass
                bad += 1
                print("differs:", row["path"], k, a[:40], b[:40])
        rows.append(row)
keys = []
for r in rows:
    keys += [k for k in r if k not in keys]
with open(A.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows collected, {bad} cells differ from the shipped tables")
sys.exit(1 if bad else 0)
