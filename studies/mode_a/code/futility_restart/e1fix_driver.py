#!/usr/bin/env python3
"""Rerun one fixture and arm of an earlier Mode A fork with the futility-count fix.

The earlier forks ran the supplement's loop (src/sa_cpitr/run_hybrid.py) through their
drivers: regimeA_driver.py (biased-gradient fork, families S and R) and stress_driver.py
(stress fork).  This wrapper runs exactly those drivers (unchanged copies in
base_drivers/, sha256 in base_drivers/SHA256SUMS.json) with one change: the loop is
loaded from supplement_patch/run_hybrid.py (e1fix.py).  Arms, fixtures, fork records,
deterministic settings and output layout are those of the base driver.

One fixture is added to the stress driver's table at run time: fork1_bad_c5_s1, the
configuration of the first fork's bad_c5_s1 (C5, width 16, a quarter of the training,
seed 1, cap 20).  Its arm off is the only first-fork run that the fix can change; arm
off of the stress driver and of the first-fork driver both leave the model gradient
unchanged, so the rerun is comparable with the first fork's arm off row by row.

Outputs: those of the base driver in --rundir (run folder, fork_events.json,
run_manifest.json), and --rundir/e1fix_manifest.json (patched file and its sha256, the
sha256 of the supplement file it replaces, of the diff and of the base-driver copies,
and the check that the loop of the run came from the patched file).

    python e1fix_driver.py --list
    python e1fix_driver.py --base regimeA --fixture S_c4w_w0_s2 --arm on  --supp <supplementary_code> --rundir <new folder>
    python e1fix_driver.py --base stress  --fixture C_e1_c4w_s0 --arm off --supp <supplementary_code> --rundir <new folder>
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASES = {"regimeA": ("regimeA", "regimeA_driver"), "stress": ("stress", "stress_driver")}
EXTRA_FIXTURES = {
    "stress": {
        "fork1_bad_c5_s1": dict(
            family="F1", driver="campaign",
            args=["--cases", "case5", "--solve_budget", "5", "--seed", "1", "--width", "16",
                  "--offline_scale", "0.25", "--max_iters", "20"],
            intent="first Mode A fork, fixture bad_c5_s1 (C5 weak, seed 1, cap 20); its arm off had an "
                   "E1 entry and a futility firing in the same iteration"),
    },
}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_copies():
    """The base-driver copies must equal the files of the earlier packages."""
    sums = json.load(open(os.path.join(HERE, "base_drivers", "SHA256SUMS.json")))
    bad = []
    for rel, rec in sums["files"].items():
        p = os.path.join(HERE, "base_drivers", rel)
        if not os.path.exists(p) or sha_file(p) != rec["sha256"]:
            bad.append(rel)
    if bad:
        raise SystemExit(f"base-driver copies differ from SHA256SUMS.json: {bad}")
    return {rel: rec["sha256"] for rel, rec in sums["files"].items()}


def load_base(base):
    sub, name = BASES[base]
    d = os.path.join(HERE, "base_drivers", sub)
    if d not in sys.path:
        sys.path.insert(0, d)
    mod = importlib.import_module(name)          # module level: os.environ defaults, FIXTURES table
    for k, v in EXTRA_FIXTURES.get(base, {}).items():
        if k in mod.FIXTURES:
            raise SystemExit(f"fixture {k} already defined by {name}")
        mod.FIXTURES[k] = v
    return mod


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], add_help=False)
    ap.add_argument("--base", choices=sorted(BASES))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--supp", default=os.environ.get("SACPITR_SUPP"))
    ap.add_argument("--rundir")
    A, _ = ap.parse_known_args(argv)
    if A.list:
        for b in sorted(BASES):
            mod = load_base(b)
            for k, f in mod.FIXTURES.items():
                print(f"{b:8s} {k:24s} {f['family']:3s} {' '.join(f['args'])}")
        return 0
    if not (A.base and A.supp and A.rundir):
        sys.exit("--base, --supp (or SACPITR_SUPP) and --rundir are required (base-driver options follow)")
    rest = [a for a in argv]
    i = rest.index("--base")
    del rest[i:i + 2]
    copies = check_copies()
    mod = load_base(A.base)                      # sets CUBLAS_WORKSPACE_CONFIG, PYTHONHASHSEED defaults
    import e1fix
    rec = e1fix.install(A.supp)
    t0 = time.time()
    rc = mod.main(rest)
    ver = e1fix.verify_loaded(A.supp)
    ok = ver["module_file_is_patched"] and not ver["modules_from_original_file"]
    out = dict(fix="futility count restarted after the Mode A entries of E1, E3 and the value-dead-zone "
                   "budget-first (as after the futility rule's own budget-first solve); E1 iteration logged "
                   "in its new mode",
               base_driver=A.base, base_driver_copies_sha256=copies,
               e1fix_driver_sha256=sha_file(os.path.abspath(__file__)),
               extra_fixtures=sorted(EXTRA_FIXTURES.get(A.base, {})), **rec, loaded=ver, loaded_ok=ok,
               base_exit=rc, wall_seconds=time.time() - t0)
    rundir = os.path.abspath(A.rundir)
    if os.path.isdir(rundir):
        with open(os.path.join(rundir, "e1fix_manifest.json"), "w") as fh:
            json.dump(out, fh, indent=1, default=str)
    print(f"[e1fix] loop from the patched file: {ok}; base driver exit {rc}", flush=True)
    if not ok:
        return 3
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
