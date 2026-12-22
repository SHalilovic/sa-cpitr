"""Job table of the p-sweep runs with the revised supplement, and the rules they follow.

Problem: C2 with p sine modes (psweep_src/case2_heat1d_pmodes.py, psweep_src/solvers_pmodes.py,
the files of the September sweep, unchanged): u_t - D u_xx = sum_k c_k sin(k pi x) on (0,1)^2,
J(c) = ||u(c) - u(A*)||^2, A*_k = 5/k, c in [-1, 7]^p, c0 = (1, ..., 1), tol = 1e-4.

Three stages.

  fix   Step 2.  SA-CPITR (solve budget 5) at the September capacity (width 64, n_col 1024,
        6000 offline epochs) for p = 4, 8, 16 and seeds 0-2, with the revised supplement and the
        anchored certificates evaluated on the space-time grid (the September runs never applied
        them, see psweep_run.py).  The surrogate-only arm of September is not repeated: it spends
        no solve, so neither the grid fix nor the revision touches it.
  cal   Calibration for step 3.  Offline training only (max_iters 0, solve budget 0): the
        certificates of the trained network at c0, and eta_g after the four refinement rounds of
        the terminal probe.  Reference: p = 4 at the September capacity, seeds 0-2.  Candidates:
        p = 8 and 16, seed 0, the grid CAL_GRID.
  cap   Step 3.  Both arms (solve budget 0 and 5) at p = 8 and 16, seeds 0-2, with the capacity
        chosen from the calibration by the rule of select_capacity() below, fixed before any run.

Memory.  The certificate keeps the second-derivative graphs of all p tangents at once, so its
memory grows with p and the width.  Measured on a CPU in double precision (peak resident memory
above the idle process): certificate 0.243 GB * p * width/64 (n_cert 64), physics loss
0.061 GB * p * width/64 * n_col/1024, solver-grid probe 0.8 GB * width/64 at the first mesh
level and 1.8 GB at the second.  For p = 32 and width 128 this gives 15.6 GB for the
certificate, consistent with the three September runs that ran out of GPU memory in their first
certificate while other sessions held 13 and 26 GB.  Width 256 at p = 16 (15.6 GB per run) is
therefore not in the grid: six capacity runs at p = 16 could not run side by side.
"""
from __future__ import annotations

import json
import os

CASE_DIR = "c2p_heat1d_pmodes"

# ------------------------------------------------------------------- stages
FIX_P = (4, 8, 16)
SEEDS = (0, 1, 2)
SEPT = dict(width=64, n_col=1024, offline_epochs=6000)       # capacity of the September sweep

CAL_REF_P = 4
CAL_P = (8, 16)
# candidate configurations, in the order of their cost in the loop: offline epochs cost only the
# one-time training, n_col every refinement epoch, the width every refinement epoch and every
# certificate (the inner NLP evaluates hundreds of certificates per iteration)
CAL_GRID = (
    dict(width=64, n_col=1024, offline_epochs=6000),
    dict(width=64, n_col=1024, offline_epochs=24000),
    dict(width=64, n_col=4096, offline_epochs=6000),
    dict(width=64, n_col=4096, offline_epochs=24000),
    dict(width=128, n_col=1024, offline_epochs=6000),
    dict(width=128, n_col=1024, offline_epochs=24000),
    dict(width=128, n_col=4096, offline_epochs=6000),
    dict(width=128, n_col=4096, offline_epochs=24000),
)
CAP_P = (8, 16)
ARMS = {"base": 0, "sa": 5}                                   # solve budget per arm


def cfg_tag(c):
    return f"w{c['width']}_n{c['n_col']}_e{c['offline_epochs']}"


def mem_gb(p, width, n_col, sa):
    """GPU memory estimate of one run (GB): CUDA context + 1.2 x the largest of the three peaks."""
    w = width / 64.0
    certificate = 0.243 * p * w
    loss = 0.061 * p * w * n_col / 1024.0
    probe = (1.8 if sa else 0.0) * w
    return round(0.8 + 1.2 * max(certificate, loss, probe), 2)


def _job(jid, stage, p, seed, width, n_col, offline_epochs, budget, extra=()):
    argv = ["--p", str(p), "--width", str(width), "--n_col", str(n_col),
            "--offline_epochs", str(offline_epochs), "--solve_budget", str(budget),
            "--seed", str(seed)] + list(extra)
    return dict(id=jid, stage=stage, p=p, seed=seed, width=width, n_col=n_col,
                offline_epochs=offline_epochs, solve_budget=budget, argv=argv,
                mem_gb=mem_gb(p, width, n_col, budget > 0),
                results=["log.csv", "summary.json"] if stage != "cal" else ["summary.json"])


def fix_jobs():
    return [_job(f"fix_p{p:02d}_sa_s{s}", "fix", p, s, budget=5, **SEPT) for p in FIX_P for s in SEEDS]


def cal_jobs():
    out = [_job(f"cal_p{CAL_REF_P:02d}_{cfg_tag(SEPT)}_s{s}", "cal", CAL_REF_P, s, budget=0,
                extra=("--max_iters", "0"), **SEPT) for s in SEEDS]
    for p in CAL_P:
        for c in CAL_GRID:
            out.append(_job(f"cal_p{p:02d}_{cfg_tag(c)}_s0", "cal", p, 0, budget=0,
                            extra=("--max_iters", "0"), **c))
    return out


def cap_jobs(selection):
    """Capacity jobs; `selection` is the content of results/capacity_selection.json."""
    out = []
    for p in CAP_P:
        c = selection["chosen"][str(p)]["config"]
        for arm, budget in ARMS.items():
            for s in SEEDS:
                out.append(_job(f"cap_p{p:02d}_{arm}_s{s}", "cap", p, s, budget=budget,
                                width=c["width"], n_col=c["n_col"], offline_epochs=c["offline_epochs"]))
    return out


def load_selection(path):
    if path is None or not os.path.exists(path):
        return None
    return json.load(open(path))


def all_jobs(selection=None):
    jobs = fix_jobs() + cal_jobs() + (cap_jobs(selection) if selection else [])
    return {j["id"]: j for j in jobs}


# ------------------------------------------------------------- queue order
def night1_order():
    """Longest first, so that the sessions finish together: the p = 16 runs (about 12-16 h in
    September), the long calibrations, the p = 8 runs, the rest."""
    fj = {j["id"]: j for j in fix_jobs()}
    cj = {j["id"]: j for j in cal_jobs()}
    order = [f"fix_p16_sa_s{s}" for s in SEEDS]
    order += [k for k in cj if k.startswith("cal_p16") and k.endswith("e24000_s0")]
    order += [f"fix_p08_sa_s{s}" for s in SEEDS]
    order += [k for k in cj if k.startswith("cal_p16") and k.endswith("e6000_s0")]
    order += [k for k in cj if k.startswith("cal_p08")]
    order += [f"fix_p04_sa_s{s}" for s in SEEDS]
    order += [k for k in cj if k.startswith("cal_p04")]
    assert sorted(order) == sorted(list(fj) + list(cj)), "night 1 order must list every job once"
    return order


def night2_order(selection):
    cj = cap_jobs(selection)
    ids = [j["id"] for j in cj]
    order = [i for i in ids if i.startswith("cap_p16_sa")] + [i for i in ids if i.startswith("cap_p16_base")]
    order += [i for i in ids if i.startswith("cap_p08_sa")] + [i for i in ids if i.startswith("cap_p08_base")]
    assert sorted(order) == sorted(ids)
    return order


# ------------------------------------------------------------ selection rule
SELECTION_RULE = (
    "Reference: the median over seeds 0-2 of eta_g and of eta_J at c0 of the offline-trained network "
    "at p = 4 and the September capacity (width 64, n_col 1024, 6000 epochs).  For p = 8 and p = 16 "
    "each grid configuration (seed 0) gets r = max(eta_g / eta_g_ref, eta_J / eta_J_ref) at c0.  The "
    "chosen configuration is the first in the grid order (cost order) with r <= 1; if none reaches "
    "r <= 1, the one with the smallest r (ties: the earlier in the grid order).  Measured times and "
    "the probe value eta_g after four refinement rounds are reported, not used.")


def select_capacity(cal):
    """cal: {job id: summary dict}.  Returns the selection record (see SELECTION_RULE)."""
    import statistics
    ref = [cal.get(f"cal_p{CAL_REF_P:02d}_{cfg_tag(SEPT)}_s{s}") for s in SEEDS]
    if any(r is None for r in ref):
        raise ValueError("the three p = 4 reference calibrations are required")
    g_ref = statistics.median(float(r["eta_g_final"]) for r in ref)
    j_ref = statistics.median(float(r["eta_J_final"]) for r in ref)
    out = dict(rule=SELECTION_RULE, reference=dict(p=CAL_REF_P, config=dict(SEPT), eta_g=g_ref, eta_J=j_ref,
                                                   per_seed=[dict(seed=s, eta_g=float(r["eta_g_final"]),
                                                                  eta_J=float(r["eta_J_final"]))
                                                             for s, r in zip(SEEDS, ref)]),
               candidates={}, chosen={})
    for p in CAL_P:
        rows = []
        for i, c in enumerate(CAL_GRID):
            jid = f"cal_p{p:02d}_{cfg_tag(c)}_s0"
            s = cal.get(jid)
            if s is None:
                raise ValueError(f"calibration {jid} is missing")
            rg = float(s["eta_g_final"]) / g_ref
            rj = float(s["eta_J_final"]) / j_ref
            rows.append(dict(order=i, job=jid, config=dict(c), eta_g=float(s["eta_g_final"]),
                             eta_J=float(s["eta_J_final"]), r_g=rg, r_J=rj, r=max(rg, rj),
                             eta_g_probe=s.get("eta_g_probe"),
                             offline_seconds=float(s.get("offline_seconds") or float("nan")),
                             seconds_per_epoch=float(s.get("offline_seconds") or float("nan")) / c["offline_epochs"],
                             mem_gb_estimate=mem_gb(p, c["width"], c["n_col"], True)))
        ok = [r for r in rows if r["r"] <= 1.0]
        pick = ok[0] if ok else min(rows, key=lambda r: (r["r"], r["order"]))
        out["candidates"][str(p)] = rows
        out["chosen"][str(p)] = dict(job=pick["job"], config=pick["config"], r=pick["r"],
                                     target_reached=bool(ok))
    return out
