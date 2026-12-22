#!/usr/bin/env python3
"""Make a failed or interrupted job available to the queue again, keeping its files.

Moves <outroot>/<job>/ to <outroot>/_failed/<job>_<time>/ (nothing is deleted) and removes the
empty claim folder <outroot>/_queue/claimed/<job>/.  Refuses while the job is registered as
running by a live process, and for a job that finished with runner exit 0 unless --force.

    python psweep_requeue.py --job fix_p16_sa_s1 [--outroot <package>/runs] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from psweep_queue import alive                                             # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", required=True)
    ap.add_argument("--outroot", default=os.path.join(PKG, "runs"))
    ap.add_argument("--force", action="store_true")
    A = ap.parse_args(argv)
    q = os.path.join(A.outroot, "_queue")
    reg = os.path.join(q, "running", f"{A.job}.json")
    if os.path.exists(reg):
        r = json.load(open(reg))
        if alive(r["pid"]) and r.get("host") == socket.gethostname():
            sys.exit(f"{A.job} is running (pid {r['pid']}); stop its session first")
        os.remove(reg)
    d = os.path.join(A.outroot, A.job)
    man = os.path.join(d, "manifest.json")
    if os.path.exists(man) and json.load(open(man)).get("run", {}).get("exit_status") == 0 and not A.force:
        sys.exit(f"{A.job} finished with runner exit 0; use --force to run it again")
    if os.path.exists(d):
        dest = os.path.join(A.outroot, "_failed", f"{A.job}_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.move(d, dest)
        print(f"moved {d} -> {dest}")
    c = os.path.join(q, "claimed", A.job)
    if os.path.isdir(c):
        os.rmdir(c)
        print(f"claim of {A.job} released")
    return 0


if __name__ == "__main__":
    sys.exit(main())
