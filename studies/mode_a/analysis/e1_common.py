"""Shared helpers of the futility-fix analysis (numpy, scipy; no torch).

The loaders, the Mode A step attribution and the outcome comparison are those of the
package (modeA_e1fix/code: stress_common.py, analyze_e1fix.py); this module imports them
from the package code folder given to set_package().  Writers refuse to overwrite.
"""
from __future__ import annotations

import csv
import json
import os
import sys

SC = AE = PA = None


def set_package(code_dir):
    """Import stress_common, analyze_e1fix and predict_affected from the package code."""
    global SC, AE, PA
    d = os.path.abspath(code_dir)
    if d not in sys.path:
        sys.path.insert(0, d)
    import stress_common as sc_
    import analyze_e1fix as ae_
    import predict_affected as pa_
    SC, AE, PA = sc_, ae_, pa_
    return SC, AE, PA


def earlier_dir(fx, arm, regimeA_runs, stress_runs, fork_runs):
    if fx == "fork1_bad_c5_s1":
        return os.path.join(fork_runs, "bad_c5_s1", arm)
    if fx.startswith(("S_", "R_")):
        return os.path.join(regimeA_runs, fx, arm)
    return os.path.join(stress_runs, fx, arm)


def read_csv(path):
    return list(csv.DictReader(open(path)))


def write_csv(path, rows):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; not overwritten")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def write_json(path, obj):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; not overwritten")
    json.dump(obj, open(path, "w"), indent=1, default=float)
    print(f"wrote {path}")


def write_text(path, text):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; not overwritten")
    open(path, "w").write(text)
    print(f"wrote {path}")


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")
