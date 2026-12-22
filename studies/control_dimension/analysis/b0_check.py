#!/usr/bin/env python3
"""Checks of the p-sweep run records: runner manifests and run manifests.

For every job folder <runs>/<job>/:
  * manifest.json (provenance runner): structurally valid (tools/validate_manifest.py), exit 0,
    no missing or invalid results, every pinned input unchanged during the run (sha256 before =
    after) and equal to the file of this study or of the supplement;
  * run/run_manifest.json (driver): loop and certificates from src/ of the supplement, case and solver
    from psweep_src, anchored-certificate monitor (requests, anchored, not evaluated), GPU and
    torch version, measured GPU peak.

Output (new file): the given CSV; prints a summary.

    python b0_check.py --runs ../data/runs --pkg .. --revised ../../.. --out <new csv>
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--revised", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    if os.path.exists(A.out):
        sys.exit(f"{A.out} exists")
    val = os.path.join(A.pkg, "tools", "validate_manifest.py")
    rows = []
    for d in sorted(glob.glob(os.path.join(A.runs, "*"))):
        jid = os.path.basename(d)
        if jid.startswith("_") or not os.path.isdir(d):
            continue
        m = json.load(open(os.path.join(d, "manifest.json")))
        r = subprocess.run([sys.executable, val, os.path.join(d, "manifest.json")], capture_output=True, text=True)
        same_run, same_local, missing_local = 0, 0, []
        for inp in m["input_artifacts"]:
            path = inp["path"]
            same_run += inp["sha256"] == inp["sha256_after"]
            if path == "psweep_v2/results/capacity_selection.json":
                loc = os.path.join(A.pkg, "data", "capacity_selection.json")
            elif path.startswith("psweep_v2/"):
                loc = os.path.join(A.pkg, path[len("psweep_v2/"):])
            elif path == "supplementary_code_revised/REVISED_FILES.json":
                loc = os.path.join(A.pkg, "data", "REVISED_FILES.json")   # kept with the run records
            elif path.startswith("supplementary_code_revised/"):
                loc = os.path.join(A.revised, path[len("supplementary_code_revised/"):])
            else:
                loc = None
            if loc and os.path.exists(loc):
                same_local += sha(loc) == inp["sha256"]
            else:
                missing_local.append(path)
        rm = json.load(open(os.path.join(d, "run", "run_manifest.json")))
        mon = rm["anchor_monitor"]
        rows.append(dict(job=jid, manifest_valid=r.returncode == 0, exit_status=m["run"]["exit_status"],
                         runner_status=m["run"]["status"], missing_results=len(m["run"]["missing_results"]),
                         invalid_results=len(m["run"]["invalid_results"]), pinned_inputs=len(m["input_artifacts"]),
                         unchanged_during_run=same_run, equal_to_local_copy=same_local,
                         not_found_locally=";".join(missing_local),
                         loop_from_revised_src=rm["loop_from_revised_src"], case_from_psweep_src=rm["case_from_psweep_src"],
                         status=rm["status"], anchor_requests=mon["attempts"], anchored=mon["anchored"],
                         anchor_not_evaluated=mon["skips"], gpu=rm["gpu"], torch=rm["torch"],
                         gpu_peak_reserved_gb=(rm.get("gpu_memory_peak") or {}).get("max_reserved_gb"),
                         mem_estimate_gb=rm["job"]["mem_gb"], runtime_h=m["run"]["runtime_seconds"] / 3600))
    keys = list(rows[0])
    with open(A.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ok = all(r["manifest_valid"] and r["exit_status"] == 0 and r["missing_results"] == 0 and r["invalid_results"] == 0
             and r["unchanged_during_run"] == r["pinned_inputs"] == r["equal_to_local_copy"]
             and r["loop_from_revised_src"] and r["case_from_psweep_src"] and r["anchor_not_evaluated"] == 0
             for r in rows)
    print(f"{len(rows)} jobs; all checks pass: {ok}")
    for r in rows:
        print(f"  {r['job']:32s} exit {r['exit_status']} valid {r['manifest_valid']} inputs {r['equal_to_local_copy']}/"
              f"{r['pinned_inputs']} anchored {r['anchored']}/{r['anchor_requests']} skipped {r['anchor_not_evaluated']} "
              f"peak {r['gpu_peak_reserved_gb']:.2f}/{r['mem_estimate_gb']} GB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
