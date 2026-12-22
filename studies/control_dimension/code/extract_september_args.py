#!/usr/bin/env python3
"""Resolved arguments and outcome of the September p-sweep runs at p <= 16 (summary.json of each
run folder), for the argument-equivalence test of test_psweep.py and for the analysis.

    python extract_september_args.py --root "<Revision>/OLD p-sweep from GPU/psweep" --out ../results/september_runs.json
"""
import argparse
import glob
import hashlib
import json
import os
import re

RUN_RE = re.compile(r"p(\d+)_(base|sa)_s(\d+)$")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    if os.path.exists(A.out):
        raise SystemExit(f"{A.out} exists")
    out = {}
    for d in sorted(glob.glob(os.path.join(A.root, "p*_*_s*"))):
        m = RUN_RE.match(os.path.basename(d))
        if not m or int(m.group(1)) > 16:
            continue
        f = os.path.join(d, "c2p_heat1d_pmodes", "summary.json")
        if not os.path.exists(f):
            continue
        S = json.load(open(f))
        out[os.path.basename(d)] = dict(
            p=int(m.group(1)), arm=m.group(2), seed=int(m.group(3)),
            summary_sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(),
            args=S["args"], status=S["status"], iters=S["iters"], accepts=S["accepts"],
            returned_bound=S["returned_bound"], best_certified_bound=S["best_certified_bound"],
            solves=(S.get("sa") or {}).get("solves_spent"), solves_by_role=(S.get("sa") or {}).get("solves_by_role"),
            mode_A_iters=(S.get("sa") or {}).get("mode_A_iters"), wall_seconds=S["wall_seconds"],
            offline_seconds=S["offline_seconds"], eta_g_final=S["eta_g_final"], eta_J_final=S["eta_J_final"])
    json.dump(out, open(A.out, "w"), indent=1, sort_keys=True)
    print(f"{len(out)} runs -> {A.out}")


if __name__ == "__main__":
    main()
