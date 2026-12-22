"""Shared helpers for the analysis of the p-sweep (C2 with p sine modes).

The problem (psweep_src/case2_heat1d_pmodes.py, solvers_pmodes.py):

    u_t - D u_xx = sum_{k=1..p} c_k sin(k pi x)  on Q = (0,1)^2,  u = 0 on x = 0, 1 and t = 0,
    J(c) = ||u(c) - u(A*)||^2_{L2(Q)},  A*_k = 5/k,  c in [-1, 7]^p,  c0 = (1, ..., 1).

The state is affine in c and the modes are orthogonal in x, so the reduced objective is an exact
diagonal quadratic,

    J(c) = sum_k G_k (c_k - A*_k)^2,   G_k = 1/2 int_0^1 ((1 - exp(-lam_k t)) / lam_k)^2 dt,
    lam_k = D (k pi)^2,

with gradient g_k = 2 G_k (c_k - A*_k) and the box-projected criticality of the loop,
chi(c) = || P_box(c - g) - c ||.  These closed forms are the truth used below; the reference
solver of the p-sweep (solvers_pmodes.C2Heat1DP) evaluates the same quantities by quadrature and is
used as an independent check (b4_verify.py, b6_verify_capacity.py).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re

import numpy as np

D = 0.1
TOL = 1e-4
LO, HI = -1.0, 7.0
P_VALUES = [2, 4, 8, 16, 32, 64]
ARMS = ["base", "sa"]
SEEDS = [0, 1, 2]
RUN_RE = re.compile(r"p(\d+)_(base|sa)_s(\d+)$")


def run_id(p, arm, seed):
    return f"p{p:02d}_{arm}_s{seed}"


def parse_run(name):
    m = RUN_RE.match(name)
    if not m:
        return None
    return int(m.group(1)), m.group(2), int(m.group(3))


# ------------------------------------------------------------------ exact problem
def a_star(p):
    return 5.0 / np.arange(1, p + 1, dtype=float)


def lam(p):
    k = np.arange(1, p + 1, dtype=float)
    return D * (k * np.pi) ** 2


def G_diag(p):
    """G_k = 1/2 int_0^1 ((1 - e^{-l t}) / l)^2 dt in closed form."""
    lk = lam(p)
    integ = 1.0 - 2.0 * (1.0 - np.exp(-lk)) / lk + (1.0 - np.exp(-2.0 * lk)) / (2.0 * lk)
    return 0.5 * integ / lk ** 2


def J_exact(c):
    c = np.asarray(c, float)
    p = c.size
    return float(np.sum(G_diag(p) * (c - a_star(p)) ** 2))


def grad_exact(c):
    c = np.asarray(c, float)
    p = c.size
    return 2.0 * G_diag(p) * (c - a_star(p))


def chi_box(c, g):
    c = np.asarray(c, float)
    return float(np.linalg.norm(np.clip(c - np.asarray(g, float), LO, HI) - c))


def chi_exact(c):
    return chi_box(c, grad_exact(c))


# ------------------------------------------------------------------ data access
def run_dirs(root):
    """{run id: folder} for every run folder under <root>/psweep."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "psweep", "p*_*_s*"))):
        if os.path.isdir(d) and parse_run(os.path.basename(d)):
            out[os.path.basename(d)] = d
    return out


def case_dir(run_folder):
    return os.path.join(run_folder, "c2p_heat1d_pmodes")


def load_summary(run_folder):
    p = os.path.join(case_dir(run_folder), "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def load_log(run_folder):
    p = os.path.join(case_dir(run_folder), "log.csv")
    return list(csv.DictReader(open(p))) if os.path.exists(p) else None


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def ctrl(row, p):
    return np.array([f(row[f"c{i}"]) for i in range(1, p + 1)])


def centres(rows, p):
    """Trust-region centre at which each log row's certificate and chi were computed.

    run_hybrid logs a step row after the step: its control columns hold the NEXT centre (the
    candidate if accepted, the old centre if rejected), while J_th, chi, eta_g and eta_J belong
    to the centre of that iteration.  Rows written at a stop (certified, gap target, refine-only)
    hold the centre itself, which is also the next centre.  So the centre of row i is the
    control of row i-1, and c0 for row 0.  Only min(p, 20) control columns are logged; for
    p > 20 the centres are known only if no step was ever accepted (then all equal c0); None is
    returned otherwise.
    """
    c0 = np.ones(p)
    if p > 20:
        if any(int(f(r["accepted"]) or 0) == 1 and str(r.get("mode")) == "tr" and f(r["pred"]) > 0
               for r in rows):
            return None
        return [c0.copy() for _ in rows]
    out = [c0]
    for r in rows[:-1]:
        out.append(ctrl(r, p))
    return out


# ------------------------------------------------------------------ session logs
def session_blocks(root):
    """Split the four session logs into one text block per started run.

    A block starts at the '=====' banner line that precedes '  c2p_heat1d_pmodes   p=..' and
    is attributed to a run by the '[cfg] ... outdir=psweep/<run>/c2p_heat1d_pmodes' line.
    Returns {run: dict(session, position, text)}.
    """
    out = {}
    for s in "ABCD":
        path = os.path.join(root, "psweep", f"session{s}.log")
        if not os.path.exists(path):
            continue
        lines = open(path, errors="replace").read().splitlines()
        starts = [i for i, l in enumerate(lines) if l.startswith("  c2p_heat1d_pmodes   p=")]
        for j, i0 in enumerate(starts):
            i1 = starts[j + 1] - 1 if j + 1 < len(starts) else len(lines)
            text = "\n".join(lines[max(0, i0 - 1):i1])
            m = re.search(r"outdir=psweep/(p\d+_(?:base|sa)_s\d+)/", text)
            if m:
                out[m.group(1)] = dict(session=s, position=j + 1, text=text)
    return out


def planned_runs(root):
    """[(session, position, run id, command)] from runs_psweep_session{A..D}.sh."""
    out = []
    for s in "ABCD":
        path = os.path.join(root, f"runs_psweep_session{s}.sh")
        pos = 0
        for line in open(path):
            if line.startswith("python run_psweep.py"):
                pos += 1
                m = re.search(r"--outdir psweep/(\S+)", line)
                out.append((s, pos, m.group(1), line.strip()))
    return out


def write_csv(path, rows):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; not overwritten")
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def write_json(path, obj):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; not overwritten")
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    print(f"wrote {path}")
