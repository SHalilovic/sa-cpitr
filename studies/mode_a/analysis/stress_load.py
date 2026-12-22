"""Loaders shared by the analysis scripts of the Mode A stress runs (standard library + numpy)."""
from __future__ import annotations

import csv
import glob
import json
import os

ETA1 = 0.1
FAMILY = {"A": "biased surrogate gradient", "B": "chi close to tol", "C": "entry through E1",
          "D": "entry through E3", "F": "first-fork fixtures, corrected"}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def case_dir(arm_dir):
    p = sorted(glob.glob(os.path.join(arm_dir, "run", "*", "log.csv")))
    return os.path.dirname(p[0]) if p else None


def load_arm(runs, fx, arm):
    d = case_dir(os.path.join(runs, fx, arm))
    if d is None:
        return None
    rows = list(csv.DictReader(open(os.path.join(d, "log.csv"))))
    S = json.load(open(os.path.join(d, "summary.json")))
    FE = json.load(open(os.path.join(d, "fork_events.json")))
    return dict(rows=rows, S=S, F=FE.get("events", []), REC=FE.get("delta_recomputations", []),
                case=os.path.basename(d), tol=float(S["constants"]["tol"]))


def fixtures(runs):
    return sorted(x for x in os.listdir(runs) if x[:2] in ("A_", "B_", "C_", "D_", "F_"))


def bound(r):
    return f(r["chi"]) + f(r["eta_g"])


def step_attempted(r):
    return f(r["pred"]) > 0 and r.get("rho", "") not in ("", "nan")


def accepted_step(r):
    return f(r["pred"]) > 0 and int(f(r["accepted"])) == 1


def rejection_class(r):
    """certificate-limited: the raw ratio passes, the certified ratio fails (noise_reject = 1);
    model-limited: the raw ratio is below eta_1."""
    if accepted_step(r) or not step_attempted(r):
        return ""
    if str(r.get("noise_reject")) in ("1", "True"):
        return "certificate"
    if f(r.get("rho_raw")) < ETA1:
        return "model"
    return "other"


def modeA_step_flags(d):
    """For arm on: per row, whether the step of that iteration was computed with the Mode A
    model.  The row label sa_mode is not used for this: an entry through E1 happens after the
    label of the iteration is set, so that row is labelled 'tr'.  Mode A is active from the
    entry iteration (futility, E1, E3; the E3 row has no step) or from the next iteration
    (value dead zone, entered after the step) until and including the next accepted step."""
    start = {}
    for e in d["F"]:
        if not e.get("applied", True):
            continue
        k0 = int(e["k"]) + (1 if "dead zone" in str(e.get("trigger", "")) else 0)
        start[k0] = True
    flags, active = [], False
    for r in d["rows"]:
        k = int(r["k"])
        if start.get(k):
            active = True
        flags.append(active and step_attempted(r))
        if active and accepted_step(r):
            active = False
    return flags


def controls(r):
    return tuple(r[c] for c in sorted((c for c in r if c[:1] == "c" and c[1:].isdigit()), key=lambda c: int(c[1:])))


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
    print(f"wrote {os.path.basename(path)} ({len(rows)} rows)")


def write_json(path, obj):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; not overwritten")
    json.dump(obj, open(path, "w"), indent=1, default=float)
    print(f"wrote {os.path.basename(path)}")
