#!/usr/bin/env python3
"""State of every p-sweep job: open, running (last iteration line), done or failed, with the
outcome of finished jobs (status, iterations, solves, bounds, anchored certificates, wall clock,
GPU memory peak).  Read-only.

    python psweep_status.py [--outroot <package>/runs] [--csv <new file>]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import psweep_jobs as PJ                                                   # noqa: E402
from psweep_queue import alive                                             # noqa: E402

ITER = re.compile(r"^\[k=\s*(\d+)\].*")


def last_iter(stdout):
    if not os.path.exists(stdout):
        return ""
    last = ""
    with open(stdout, errors="replace") as fh:
        for line in fh:
            if ITER.match(line):
                last = line.strip()
    return last[:110]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outroot", default=os.path.join(PKG, "runs"))
    ap.add_argument("--selection", default=os.path.join(PKG, "results", "capacity_selection.json"))
    ap.add_argument("--csv", default=None)
    A = ap.parse_args(argv)
    jobs = PJ.all_jobs(PJ.load_selection(A.selection))
    q = os.path.join(A.outroot, "_queue")
    rows = []
    for jid, j in jobs.items():
        d = os.path.join(A.outroot, jid)
        r = dict(job=jid, stage=j["stage"], p=j["p"], seed=j["seed"], budget=j["solve_budget"],
                 config=PJ.cfg_tag(j), mem_est_gb=j["mem_gb"])
        claimed = os.path.isdir(os.path.join(q, "claimed", jid))
        man = os.path.join(d, "manifest.json")
        rman = os.path.join(d, "run", "run_manifest.json")
        summ = os.path.join(d, "run", PJ.CASE_DIR, "summary.json")
        if os.path.exists(man):
            m = json.load(open(man))
            run = m.get("run", {})
            r.update(state="done" if run.get("exit_status") == 0 else "failed",
                     runner_exit=run.get("exit_status"), runtime_h=round((run.get("runtime_seconds") or 0) / 3600, 2))
        elif claimed:
            live = False
            reg = os.path.join(q, "running", f"{jid}.json")
            if os.path.exists(reg):
                try:
                    live = alive(json.load(open(reg))["pid"])
                except (OSError, ValueError, KeyError):
                    live = False
            r.update(state=("running" if live else "interrupted"), now=last_iter(os.path.join(d, "stdout.txt")))
        else:
            r.update(state="open")
        if os.path.exists(rman):
            rm = json.load(open(rman))
            mon = rm.get("anchor_monitor", {})
            r.update(status=rm.get("status"), anchor_requests=mon.get("attempts"), anchored=mon.get("anchored"),
                     anchor_not_evaluated=mon.get("skips"),
                     gpu_peak_reserved_gb=round((rm.get("gpu_memory_peak") or {}).get("max_reserved_gb") or 0, 2),
                     loop_from_revised_src=rm.get("loop_from_revised_src"))
        if os.path.exists(summ):
            S = json.load(open(summ))
            sa = S.get("sa") or {}
            r.update(certified=S.get("terminal_certificate"), iters=S.get("iters"), accepts=S.get("accepts"),
                     solves=sa.get("solves_spent"), by_role=json.dumps(sa.get("solves_by_role")),
                     returned_bound_over_tol=round(S["returned_bound"] / 1e-4, 4),
                     best_over_tol=round(S["best_certified_bound"] / 1e-4, 4) if S.get("best_certified_bound") not in (None, float("inf")) else None,
                     eta_g_final=S.get("eta_g_final"), eta_J_final=S.get("eta_J_final"),
                     eta_g_probe=S.get("eta_g_probe"), offline_h=round(S.get("offline_seconds", 0) / 3600, 3),
                     wall_h=round(S.get("wall_seconds", 0) / 3600, 2))
        rows.append(r)
    keys = ["job", "state", "status", "certified", "iters", "solves", "returned_bound_over_tol", "anchored",
            "anchor_requests", "anchor_not_evaluated", "wall_h", "gpu_peak_reserved_gb", "mem_est_gb"]
    print(f"{'job':34s} " + " ".join(f"{k[:12]:>12s}" for k in keys[1:]))
    for r in rows:
        print(f"{r['job']:34s} " + " ".join(f"{str(r.get(k, ''))[:12]:>12s}" for k in keys[1:]))
        if r.get("state") in ("running", "interrupted") and r.get("now"):
            print(f"{'':>13s}{r['now']}")
    n = {s: sum(1 for r in rows if r.get("state") == s) for s in ("open", "running", "interrupted", "done", "failed")}
    print(n)
    if A.csv:
        if os.path.exists(A.csv):
            sys.exit(f"{A.csv} exists")
        allk = []
        for r in rows:
            allk += [k for k in r if k not in allk]
        with open(A.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=allk)
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
