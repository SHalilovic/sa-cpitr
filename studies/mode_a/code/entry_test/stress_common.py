"""Shared helpers of the Mode A stress analysis (numpy, scipy; no torch).

Run layout written by run_stress_gpu.sh:
  <runs>/<fixture>/<arm>/manifest.json          provenance record of the runner
  <runs>/<fixture>/<arm>/stdout.txt, stderr.txt console output
  <runs>/<fixture>/<arm>/run/run_manifest.json  driver record (versions, code hashes)
  <runs>/<fixture>/<arm>/run/<case>/{log.csv, summary.json, fork_events.json, ...}
The first fork (experiments_gpu/modeA_fork) has <runs>/<fixture>/<arm>/<case>/.

Conventions: the centre of log row k is the control of row k-1 (row k logs the
centre after the step decision); bound = chi + eta_g; an accepted step is a
row with pred > 0 and accepted = 1.  Writers refuse to overwrite.
"""
from __future__ import annotations

import csv
import glob
import importlib.util
import json
import os
import sys

import numpy as np

FORK_KEYS = ("k", "Delta", "c_k", "g_a", "g_theta", "eta_g_h", "net_hash", "rows_hash",
             "solves_spent", "anchors", "solver_level", "rng")


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def bound(row):
    return f(row["chi"]) + f(row["eta_g"])


def accepted_step(row):
    return f(row["pred"]) > 0 and int(f(row["accepted"])) == 1


def ctrl(row, p):
    return np.array([float(row[f"c{j + 1}"]) for j in range(p)])


def centre_of_row(rows, i, p):
    return None if i == 0 else ctrl(rows[i - 1], p)


def trigger_of(e):
    """Trigger of a Mode A entry: recorded by the stress driver, else derived from the
    caller recorded by the first-fork driver (line numbers of the submitted run_hybrid.py)."""
    t = e.get("trigger")
    if t:
        return t
    caller = str(e.get("caller", ""))
    if caller.startswith("budget_first"):
        return "budget-first"
    return {"run_sa_cpitr:815": "E1 lost race", "run_sa_cpitr:839": "E3 stalled collapse",
            "run_sa_cpitr:562": "mode-A gate escalation (re-entry)"}.get(caller, f"unknown ({caller})")


def load_case_dir(cd):
    rows = list(csv.DictReader(open(os.path.join(cd, "log.csv")))) if os.path.exists(os.path.join(cd, "log.csv")) else []
    S = json.load(open(os.path.join(cd, "summary.json"))) if os.path.exists(os.path.join(cd, "summary.json")) else None
    FE = json.load(open(os.path.join(cd, "fork_events.json"))) if os.path.exists(os.path.join(cd, "fork_events.json")) else {}
    return dict(rows=rows, S=S, F=FE.get("events", []), REC=FE.get("delta_recomputations", []),
                case=os.path.basename(cd), dir=cd)


def find_case_dir(arm_dir):
    """<arm>/run/<case>/ (stress runs) or <arm>/<case>/ (first fork)."""
    for base in (os.path.join(arm_dir, "run"), arm_dir):
        if os.path.isdir(base):
            subs = [p for p in glob.glob(os.path.join(base, "*")) if os.path.isdir(p)
                    and os.path.exists(os.path.join(p, "log.csv"))]
            if len(subs) == 1:
                return subs[0]
    return None


def load_arm(arm_dir):
    cd = find_case_dir(arm_dir)
    if cd is None:
        return None
    d = load_case_dir(cd)
    for name in ("run/run_manifest.json", "manifest.json"):
        p = os.path.join(arm_dir, name)
        if os.path.exists(p):
            d.setdefault("manifests", {})[name] = json.load(open(p))
    d["p"] = int(d["S"]["p"]) if d["S"] else None
    return d


def case_key(case_name):
    return case_name[:5]


def truth_tools(supp):
    src = os.path.join(supp, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from solvers.cases import ALL_CASES, CF_1D
    from solvers.basis import bspline_basis
    spec = importlib.util.spec_from_file_location("_ate", os.path.join(supp, "analysis", "anchored_terminal_exact.py"))
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)
    ref = json.load(open(os.path.join(src, "solvers", "reference_optima.json")))
    return dict(ALL_CASES=ALL_CASES, CF=CF_1D, basis=bspline_basis, X=X, ref=ref)


def make_case(T, key, S=None):
    case = T["ALL_CASES"][key](**dict(T["ref"][key]["constants"]))
    if key == "case2" and S is not None and "_ood" in S.get("case", ""):
        # the OOD variant optimizes over [-1, H]^2 (case2_heat1d_ood.py, --ood_big_hi, default 20)
        H = float((S.get("args") or {}).get("ood_big_hi", 20.0))
        case.bounds = [(-1.0, H), (-1.0, H)]
    return case


def projected_step(T, key, case, c, g):
    """P(c - g) - c on the run's feasible set (as in the loop's criticality)."""
    X = T["X"]
    c, g = np.asarray(c, float), np.asarray(g, float)
    y = c - g
    if key in ("case2", "case4"):
        x = X.project_box(y, case.bounds)
        if key == "case4":
            assert x @ x <= case.E_MAX, "energy ball active"
    else:
        xm = (np.arange(192) + 0.5) / 192
        w_run = T["basis"](xm, case.p).mean(0)
        x = X.project_hyperplane_ball(y, w_run, float(w_run @ c), case.P_MAX, case.bounds)
    return x - c


def chi_with(T, key, case, c, g):
    """Projected-gradient criticality on the run's feasible set (as in the loop)."""
    return float(np.linalg.norm(projected_step(T, key, case, c, g)))


def truth_at(T, key, c, S=None):
    """Exact anchored terminal test (reference solver, exact integrals; C5 on the
    run's feasible set), objective at solver accuracy, distance to the reference
    optimum.  Not used by any run."""
    case = make_case(T, key, S)
    X, ref = T["X"], T["ref"]
    c = np.asarray(c, float)
    out = dict(dist_to_ref=float(np.linalg.norm(c - np.asarray(ref[key]["c_ref"], float))),
               J_ref=float(ref[key]["J_ref"]))
    u = case.state(c)
    t = case.tangents(c, u)
    zero = ((0.0, 0.0), [(0.0, 0.0)] * case.p) if key == "case4" else (0.0, np.zeros(case.p))
    out["J_solver"] = float(case.assemble(u, t, c, *zero)["J"])
    if key == "case2":
        ex = X.c2_exact(case, c, T["CF"])
        out.update(exact_bound=float(ex["bound"]), chi_exact=float(ex["chi"]), eta_g_exact=float(ex["eta_g"]),
                   g_exact=list(map(float, ex["g"])))
    elif key == "case4":
        ex = X.c4_exact(case, c, T["CF"])
        out.update(exact_bound=float(ex["bound"]), chi_exact=float(ex["chi"]), eta_g_exact=float(ex["eta_g"]),
                   g_exact=list(map(float, ex["g"])))
    else:
        xm = (np.arange(192) + 0.5) / 192
        ex = X.c5_exact(case, c, T["CF"], T["basis"](xm, case.p).mean(0))
        out.update(exact_bound=float(ex["bound_run_set"]), exact_bound_exact_set=float(ex["bound_exact_set"]),
                   chi_exact=float(ex["chi_run_set"]), eta_g_exact=float(ex["eta_g"]),
                   g_exact=list(map(float, ex["g"])))
    return out


def _refuse(path):
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; this script never overwrites")


def write_csv(path, rows):
    _refuse(path)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys or ["empty"])
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    _refuse(path)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def write_text(path, text):
    _refuse(path)
    with open(path, "w") as fh:
        fh.write(text)
