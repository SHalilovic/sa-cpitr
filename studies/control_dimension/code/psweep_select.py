#!/usr/bin/env python3
"""Choose the capacity of step 3 from the calibration jobs (rule: psweep_jobs.SELECTION_RULE).

Reads <outroot>/cal_*/run/c2p_heat1d_pmodes/summary.json of the 19 calibration jobs, checks that
each finished with runner exit 0 and status max_iters (no iteration, as configured), applies the
rule and writes results/capacity_selection.json (new file) with the reference values, every
candidate (certificates at c0, ratios, probe value, offline time per epoch, memory estimate) and
the configuration chosen for p = 8 and p = 16.  Prints the jobs of night 2.

    python psweep_select.py [--outroot <package>/runs] [--out <package>/results/capacity_selection.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import psweep_jobs as PJ                                                   # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outroot", default=os.path.join(PKG, "runs"))
    ap.add_argument("--out", default=os.path.join(PKG, "results", "capacity_selection.json"))
    A = ap.parse_args(argv)
    if os.path.exists(A.out):
        sys.exit(f"{A.out} exists")
    cal, problems = {}, []
    for j in PJ.cal_jobs():
        d = os.path.join(A.outroot, j["id"])
        man = os.path.join(d, "manifest.json")
        summ = os.path.join(d, "run", PJ.CASE_DIR, "summary.json")
        if not (os.path.exists(man) and os.path.exists(summ)):
            problems.append(f"{j['id']}: not finished")
            continue
        m = json.load(open(man))
        if m.get("run", {}).get("exit_status") != 0:
            problems.append(f"{j['id']}: runner exit {m.get('run', {}).get('exit_status')}")
            continue
        S = json.load(open(summ))
        if S.get("iters") != 0 or S["args"]["solve_budget"] != 0:
            problems.append(f"{j['id']}: not a calibration run (iters {S.get('iters')})")
            continue
        for k, v in (("width", j["width"]), ("n_col", j["n_col"]), ("offline_epochs", j["offline_epochs"]),
                     ("seed", j["seed"]), ("p", j["p"])):
            if S["args"][k] != v:
                problems.append(f"{j['id']}: {k} = {S['args'][k]}, expected {v}")
        cal[j["id"]] = S
    if problems:
        print("\n".join(problems))
        sys.exit("calibration incomplete; nothing written")
    sel = PJ.select_capacity(cal)
    sel["calibration_summaries"] = {k: os.path.relpath(os.path.join(A.outroot, k, "run", PJ.CASE_DIR, "summary.json"), PKG)
                                    for k in cal}
    with open(A.out, "w") as fh:
        json.dump(sel, fh, indent=1)
    ref = sel["reference"]
    print(f"reference p = 4: eta_g {ref['eta_g']:.3e}, eta_J {ref['eta_J']:.3e} (median of seeds 0-2)")
    for p in PJ.CAL_P:
        print(f"\np = {p}")
        for r in sel["candidates"][str(p)]:
            probe = "n/a" if r["eta_g_probe"] is None else f"{r['eta_g_probe']:.3e}"
            print(f"  {PJ.cfg_tag(r['config']):22s} eta_g {r['eta_g']:.3e} (x{r['r_g']:.2f})  eta_J {r['eta_J']:.3e} "
                  f"(x{r['r_J']:.2f})  probe {probe}  {r['seconds_per_epoch']:.3f} s/epoch  "
                  f"mem {r['mem_gb_estimate']} GB")
        c = sel["chosen"][str(p)]
        print(f"  chosen: {PJ.cfg_tag(c['config'])}  r = {c['r']:.2f}  target reached: {c['target_reached']}")
    print("\nnight 2:")
    for jid in PJ.night2_order(sel):
        j = PJ.all_jobs(sel)[jid]
        print(f"  {jid:20s} mem {j['mem_gb']:5.1f} GB  {' '.join(j['argv'])}")
    print(f"\nwrote {A.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
