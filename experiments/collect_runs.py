#!/usr/bin/env python3
"""Collect finished runs into one flat CSV (one row per run).

Walks the given folders, reads every summary.json a run wrote (and, with
--ood, its log.csv) and writes a table with

  identity       path, study, tag (from <study>/<tag>/<case>/), case, p, seed
  configuration  width, depth, offline_epochs, offline_scale, solve_budget,
                 frozen, e1_guard, gate_constants, tol, abstain_policy, ej_policy
  outcome        status, certified (status-based), certified_ap (returned
                 bound <= tol: the a-posteriori terminal certificate at the
                 returned point, the definition used in the paper), anchored,
                 returned_bound, chi_final, eta_g_final, eta_J_final,
                 best_bound, solves and solves per role R1/R2/R3, mode_A_iters,
                 observed curvature (kappa_hat, kappa_C_max, kappa_s_max),
                 iters, accepts, offline_seconds, wall_seconds
  ground truth   dist_to_ref = ||c_final - c*_ref|| against
                 src/solvers/reference_optima.json, and the scalar entries of
                 the run's own validation block as val_<key>

With --ood it adds, for the out-of-distribution runs, the arm (frozen / base /
sa), the training-box parameter (ood_level) and trajectory statistics
relative to the training box: first iterate outside (traj_k_exit), fraction
of iterates outside, largest and final distance, refinement rounds spent
outside the box, gate stalls outside, iterates with an invalid certificate
(n_inf_cert), first mode-A iterate.

    python experiments/collect_runs.py --roots runs/ablation --out results/ablation_runs.csv
    python experiments/collect_runs.py --roots runs/policy_study --out results/policy_runs.csv
    python experiments/collect_runs.py --roots runs/ood --ood --out results/ood_runs.csv

The shipped tables data/ablation/ablation_runs.csv,
data/policy_study/policy_runs.csv and data/ood/*.csv were written this way
(the ablation table with a subset of these columns).  CPU only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = os.path.join(ROOT, "src", "solvers", "reference_optima.json")


def load_reference(path=REFERENCE):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return {}


def flatten_validation(val, out):
    if not isinstance(val, dict):
        return
    for k, v in val.items():
        if isinstance(v, (int, float)) and np.isfinite(float(v)):
            out[f"val_{k}"] = float(v)


def one(path, ref):
    """One CSV row from one summary.json."""
    S = json.load(open(path))
    a = S.get("args", {}) or {}
    sa = S.get("sa", {}) or {}
    by = sa.get("solves_by_role", {}) or {}
    rel = os.path.relpath(os.path.dirname(path))
    parts = rel.split(os.sep)
    row = dict(
        path=rel,
        study=parts[-3] if len(parts) >= 3 else "",
        tag=parts[-2] if len(parts) >= 2 else "",
        case=S.get("case", ""), p=S.get("p"),
        seed=S.get("seed", a.get("seed")),
        width=S.get("width"), depth=S.get("depth"),
        offline_epochs=a.get("offline_epochs"),
        offline_scale=S.get("offline_scale", 1.0),
        solve_budget=a.get("solve_budget"),
        frozen=int(bool(S.get("frozen_surrogate", False))),
        e1_guard=S.get("e1_guard", ""),
        gate_constants=a.get("gate_constants", ""),
        status=S.get("status", ""),
        certified=int(bool(S.get("terminal_certificate"))),
        anchored=int(bool(S.get("terminal_certificate_anchored"))),
        returned_bound=S.get("returned_bound"),
        chi_final=S.get("chi_final"), eta_g_final=S.get("eta_g_final"),
        eta_J_final=S.get("eta_J_final"),
        best_bound=S.get("best_certified_bound"),
        solves=sa.get("solves_spent", 0),
        R1=by.get("R1", 0), R2=by.get("R2", 0), R3=by.get("R3", 0),
        mode_A_iters=len(sa.get("mode_A_iters", []) or []),
        kappa_hat=(S.get("kappa_hat") or {}).get("kappa_hat"),
        kappa_C_max=(S.get("kappa_hat") or {}).get("kappa_C_max"),
        kappa_s_max=(S.get("kappa_hat") or {}).get("kappa_s_max"),
        iters=S.get("iters"), accepts=S.get("accepts"),
        offline_seconds=S.get("offline_seconds"),
        wall_seconds=S.get("wall_seconds"),
        tol=a.get("tol"),
        abstain_policy=S.get("abstain_policy", ""),
        ej_policy=S.get("ej_policy", ""),
        r1_gain_expect=S.get("r1_gain_expect"),
        abstained_with_budget=S.get("abstained_with_budget"),
        n_e2_suppressed=len(S.get("e2_suppressed_iters", []) or []),
        n_budget_first=len(S.get("budget_first_events", []) or []),
        c_final=json.dumps(S.get("c_final")),
    )
    try:
        row["certified_ap"] = int(float(row["returned_bound"]) <= float(a.get("tol", 1e-4)))
    except (TypeError, ValueError):
        row["certified_ap"] = None
    ck = row["case"].split("_")[0]
    cref = (ref.get(ck) or {}).get("c_ref")
    cfin = S.get("c_final")
    if cref is not None and cfin is not None and len(cref) == len(cfin):
        row["dist_to_ref"] = float(np.linalg.norm(np.asarray(cfin, float) - np.asarray(cref, float)))
        row["J_ref_opt"] = (ref.get(ck) or {}).get("J_ref")
    flatten_validation(S.get("validation"), row)
    return row


# ------------------------------------------------------------ out of distribution
def box_of(S):
    """Training box of an out-of-distribution run as (lo, hi, label)."""
    a = S.get("args", {}) or {}
    val = S.get("validation", {}) or {}
    p = int(S.get("p") or 0)
    if a.get("ood_train_hi") is not None:
        h = [float(v) for v in a["ood_train_hi"]]
        return np.array([-1.0, -1.0]), np.array(h), ",".join(f"{v:g}" for v in h)
    if a.get("train_rad") is not None:
        r = float(a["train_rad"])
        return -r * np.ones(p), r * np.ones(p), f"{r:g}"
    if "ood_train_rad" in val:
        r = float(val["ood_train_rad"])
        return -r * np.ones(p), r * np.ones(p), f"{r:g}"
    return None, None, ""


def _dist(c, lo, hi):
    c = np.asarray(c, float)
    return float(np.linalg.norm(np.maximum(lo - c, 0) + np.maximum(c - hi, 0)))


def trajectory(path, lo, hi):
    """Trajectory statistics relative to the training box, from log.csv."""
    out = dict(traj_k_exit=-1, traj_frac_out=float("nan"), traj_max_dist=float("nan"),
               traj_final_dist=float("nan"), gate_rounds_tot=0, gate_rounds_out=0,
               n_stall_out=0, n_inf_cert=0, first_modeA_k=-1)
    lp = os.path.join(os.path.dirname(path), "log.csv")
    if lo is None or not os.path.exists(lp):
        return out
    p = len(lo)
    rows = list(csv.DictReader(open(lp)))
    k_exit, n_out, ds = -1, 0, []
    for r in rows:
        try:
            c = [float(r[f"c{i+1}"]) for i in range(min(p, 20))]
        except (KeyError, ValueError):
            continue
        dist = _dist(c, lo[:len(c)], hi[:len(c)])
        ds.append(dist)
        k = int(float(r.get("k", len(ds) - 1)))
        outside = dist > 0.0
        if outside:
            n_out += 1
            if k_exit < 0:
                k_exit = k
        gr = int(float(r.get("gate_rounds", 0) or 0))
        out["gate_rounds_tot"] += gr
        if outside:
            out["gate_rounds_out"] += gr
            out["n_stall_out"] += int(float(r.get("stall", 0) or 0))
        try:
            if math.isinf(float(r.get("eta_g", ""))):
                out["n_inf_cert"] += 1
        except ValueError:
            pass
        if out["first_modeA_k"] < 0 and r.get("sa_mode", "") == "modeA":
            out["first_modeA_k"] = k
    if ds:
        out.update(traj_k_exit=k_exit, traj_frac_out=n_out / len(ds),
                   traj_max_dist=max(ds), traj_final_dist=ds[-1])
    return out


def main():
    ap = argparse.ArgumentParser(description="Collect finished runs into one CSV.")
    ap.add_argument("--roots", nargs="+", required=True, help="folders to search for summary.json")
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--ood", action="store_true", help="add the out-of-distribution columns")
    A = ap.parse_args()
    ref = load_reference()
    rows = []
    for root in A.roots:
        for dp, _dn, fn in sorted(os.walk(root)):
            if "summary.json" not in fn:
                continue
            path = os.path.join(dp, "summary.json")
            try:
                row = one(path, ref)
                if A.ood:
                    S = json.load(open(path))
                    lo, hi, level = box_of(S)
                    row["ood_level"] = level
                    row["arm"] = ("frozen" if row.get("frozen") else
                                  ("sa" if int(row.get("solve_budget") or 0) > 0 else "base"))
                    row.update(trajectory(path, lo, hi))
                rows.append(row)
            except Exception as exc:                               # noqa: BLE001
                print(f"skip {dp}: {type(exc).__name__}: {exc}")
    if not rows:
        sys.exit("no summary.json found under the given roots")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    with open(A.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {A.out}: {len(rows)} runs, {len(keys)} columns")


if __name__ == "__main__":
    main()
