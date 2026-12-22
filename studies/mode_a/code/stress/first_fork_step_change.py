#!/usr/bin/env python3
"""Reference value of the family A regime criterion in the first fork.

For every Mode A entry of the first fork's arms on (fork_events.json), the
relative correction ||g_a - g_theta|| / ||g_a|| and the relative change of the
projected-gradient step ||s(g_a) - s(g_theta)|| / ||s(g_a)||, s(g) = P(c - g) - c
on the run's feasible set (same projection as analyze_stress.py).  The largest
step change is the "first fork max" line of stress_outcomes.pdf.

    python first_fork_step_change.py --first_fork ../../modeA_fork/runs_modeA_fork \\
        --supp $SACPITR_SUPP --out ../reference/first_fork_step_change.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

import stress_common as sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first_fork", required=True, help="runs_modeA_fork of the first fork")
    ap.add_argument("--supp", required=True, help="supplementary code folder")
    ap.add_argument("--out", required=True, help="new JSON file")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; give a new file name")
    T = sc.truth_tools(a.supp)
    rows = []
    for fx in sorted(os.listdir(a.first_fork)):
        for p in sorted(glob.glob(os.path.join(a.first_fork, fx, "on", "*", "fork_events.json"))):
            d = os.path.dirname(p)
            case_name = os.path.basename(d)
            S = json.load(open(os.path.join(d, "summary.json")))
            F = json.load(open(p))
            F = F if isinstance(F, list) else F.get("events", [])
            key = sc.case_key(case_name)
            case = sc.make_case(T, key, S)
            for i, e in enumerate(F):
                if not e.get("applied", True) or "g_a" not in e:
                    continue
                ga, gt = np.asarray(e["g_a"], float), np.asarray(e["g_theta"], float)
                sa = sc.projected_step(T, key, case, e["c_k"], ga)
                st = sc.projected_step(T, key, case, e["c_k"], gt)
                rows.append(dict(fixture=fx, case=case_name, entry=i, k=int(e["k"]),
                                 rel_correction=float(np.linalg.norm(ga - gt) / np.linalg.norm(ga)),
                                 rel_projected_step_change=float(np.linalg.norm(sa - st) / np.linalg.norm(sa))))
    first = [r for r in rows if r["entry"] == 0]
    out = dict(rows=rows,
               max_rel_correction_all_entries=max(r["rel_correction"] for r in rows),
               max_rel_projected_step_change_all_entries=max(r["rel_projected_step_change"] for r in rows),
               max_rel_correction_first_entries=max(r["rel_correction"] for r in first),
               max_rel_projected_step_change_first_entries=max(r["rel_projected_step_change"] for r in first))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for k in ("max_rel_correction_all_entries", "max_rel_projected_step_change_all_entries",
              "max_rel_correction_first_entries", "max_rel_projected_step_change_first_entries"):
        print(f"{k}: {out[k]:.4f}")


if __name__ == "__main__":
    main()
