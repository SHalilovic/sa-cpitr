#!/usr/bin/env python3
"""Recompute the tables and the key numbers of the paper from the logged run records.

Every table of the experiments and of their appendices that is built from run
records is recomputed here, printed in readable form and written to --out as
one CSV file per table:

  main_results.csv      Main results at seed 0
  solver_cost.csv       Solver cost, distance to the reference optima and wall clock
  audit.csv             The theory against ground truth, per arm
  validation.csv        Ground-truth validation of the campaign
  cauchy_ratio.csv      Minimum observed Cauchy ratio per case and campaign
  ablation_paired.csv   Paired outcomes by study (240-run ablation)
  ablation_seeds.csv    Seed study: certified runs out of five seeds
  policy_c5.csv         C5 seed study under the budget-before-abstention rule
  ood_c2.csv            C2 out of distribution
  ood_c5_long.csv       C5 out of distribution with an eight-hour budget
  key_numbers.csv       the numbers the text quotes next to these tables

Inputs (read-only):
  data/campaign/{sa_cpitr,cpitr,frozen}/<case>/{summary.json,log.csv}
  data/derived/checks/{theory_audit,c6_convex_gap_dual,c6_convex_gap_dual_base}.json
  data/ablation/ablation_runs.csv, data/policy_study/policy_runs.csv
  data/ood/ood_runs.csv, data/ood/ood_long_runs.csv
  src/solvers/reference_optima.json
Post-processing only (numpy, pandas): no network, solver or optimizer is run.

A run counts as certified when its returned bound chi + eta_g is at most
tol = 1e-4, i.e. the terminal test read a posteriori at the returned control.

Usage, from the root of the supplement:

    python analysis/tables.py
    python analysis/tables.py --data data --out results/tables
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 1e-4

# paper label -> run folder and case name used in the run records
CASES = {
    "C1": "case1_poisson2d_scalarA",
    "C2": "case2_heat1d_twoparam",
    "C3": "case3_semilinear1d",
    "C4": "case4_wave_spline",
    "C5": "case5_burgers_budget_gap",
    "C6": "case6_state_constraint",
}
C1_C5 = ["C1", "C2", "C3", "C4", "C5"]
# short keys of theory_audit.json and reference_optima.json
SHORT = {lab: f"case{i}" for i, lab in enumerate(CASES, 1)}
# campaign arms: folder under data/campaign and key in theory_audit.json
ARMS = {"SA": ("sa_cpitr", "sa"), "SF": ("cpitr", "cpitr")}

STATUS = {
    "certified_critical": "crit.",
    "certified_critical_anchored": "crit. (anch.)",
    "gap_target_reached": "gap target",
    "max_iters": "max iters",
    "certification_futile": "futile",
}
EVENT = {"R1": "state", "R2": "grad.", "R3": "grad."}


# ----------------------------------------------------------------- formatting
def sci(x, sig=3):
    """Scientific notation with `sig` significant digits: 4.158e-05 -> '4.16e-5'."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "---"
    if math.isinf(x):
        return "inf"
    mant, exp = f"{x:.{sig - 1}e}".split("e")
    return f"{mant}e{int(exp)}"


def num(x, sig=3):
    """`sig` significant digits, fixed point for values of at least 0.1: 27.96 -> '28.0'."""
    if abs(x) < 0.1:
        return sci(x, sig)
    return f"{x:.{max(sig - 1 - math.floor(math.log10(abs(x))), 0)}f}"


def span(values, fmt=num):
    """Range of the values as 'lo to hi'."""
    return f"{fmt(min(values))} to {fmt(max(values))}"


def eff(x):
    """Effectivity with three significant digits: 1.00, 3.82, 127."""
    return f"{x:.0f}" if x >= 100 else f"{x:.{2 if x < 10 else 1}f}"


def joined(values, fmt=str):
    return "/".join(fmt(v) for v in values)


# ----------------------------------------------------------------- run records
def read_json(path):
    with open(path) as f:
        return json.load(f)


def summary(data, folder, lab):
    return read_json(os.path.join(data, "campaign", folder, CASES[lab], "summary.json"))


def run_log(data, folder, lab):
    return pd.read_csv(os.path.join(data, "campaign", folder, CASES[lab], "log.csv"))


def check(data, name):
    return read_json(os.path.join(data, "derived", "checks", name))


def pde_solves(s):
    """PDE solves a run spent: one per state anchor, 1 + p per gradient anchor."""
    sa = s.get("sa") or {}
    return int(sa.get("n_state_solves", 0)) + int(sa.get("n_tangent_solves", 0))


def anchor_events(s):
    return [e["role"] for e in (s.get("sa") or {}).get("solve_events", [])]


def terminal_bound(s):
    """Terminal bound the run reports at its returned control: the anchored
    chi_a + eta_g^a when the terminal test passed at a gradient anchor, else the
    surrogate's chi + eta_g."""
    return s["best_certified_bound"] if s.get("terminal_certificate_anchored") else s["returned_bound"]


def c6_feasible(surrogate_max, margin, u_max):
    """Feasibility test of the state-constraint theorem: surrogate maximum on the
    constrained set plus the certified L-infinity margin at most u_max.  The runs
    log the margin with the embedding constant 1/sqrt(2) instead of the sharp 1/2,
    i.e. sqrt(2) times the margin of the theorem, hence the division."""
    return bool(surrogate_max + margin / math.sqrt(2) <= u_max)


def c6_feasible_run(s):
    v = s["validation"]
    return c6_feasible(v["surrogate_max_on_S"], v["certified_Linf_margin"], v["u_max_limit"])


def c6_offline_gaps(data):
    """Offline optimality gaps J(c_ret) - min J of C6 with the exact solution map:
    the dual lower bound of the node relaxation certifies min J from below."""
    sa = check(data, "c6_convex_gap_dual.json")
    sf = check(data, "c6_convex_gap_dual_base.json")
    j_frozen = summary(data, "frozen", "C6")["validation"]["J_true"]
    return {"SA": sa["gap_dual_rigorous"], "SF": sf["gap_dual_rigorous"],
            "frozen": j_frozen - sa["dual_value_rigorous"]}


# ----------------------------------------------------------------- tables
def main_results(data):
    """Main results at seed 0: the frozen surrogate's diagnostic bound, and status,
    certified bound and solver cost of CPITR (solve budget 0) and SA-CPITR (budget 5).

    bound: the run's best certified bound chi + eta_g (chi_a + eta_g^a for an
    anchored certificate; summary field best_certified_bound); on C6 the offline
    optimality gap instead, which is verified with the exact solution map and is
    not a certificate of the method.  diag.: the same bound at the frozen
    surrogate's returned point.  PDE: solves spent by the anchor event.
    """
    gaps = c6_offline_gaps(data)
    rows, notes = [], []
    for lab in CASES:
        fz = summary(data, "frozen", lab)
        row = {"case": lab, "frozen diag.": sci(fz["returned_bound"])}
        for arm, name in (("SF", "CPITR"), ("SA", "SA-CPITR")):
            s = summary(data, ARMS[arm][0], lab)
            if lab == "C6":   # C6 claims feasibility of the returned control, not criticality
                row[f"{name} status"] = "feas." if c6_feasible_run(s) else "not feas."
                row[f"{name} bound"] = sci(gaps[arm])
            else:
                row[f"{name} status"] = STATUS[s["status"]]
                row[f"{name} bound"] = sci(s["best_certified_bound"])
        sa = summary(data, "sa_cpitr", lab)
        row["event"] = ", ".join(EVENT[r] for r in anchor_events(sa)) or "---"
        row["PDE"] = pde_solves(sa)
        rows.append(row)

    sa = {lab: summary(data, "sa_cpitr", lab) for lab in C1_C5}
    sf = {lab: summary(data, "cpitr", lab) for lab in C1_C5}
    n_diag = sum(summary(data, "frozen", lab)["returned_bound"] <= TOL for lab in C1_C5)
    n_sf = sum(s["best_certified_bound"] <= TOL for s in sf.values())
    n_sa = sum(s["best_certified_bound"] <= TOL for s in sa.values())
    n_ev = sum(len(anchor_events(s)) for s in sa.values())
    n_pde = sum(pde_solves(s) for s in sa.values())
    sf_solves = sum(pde_solves(s) for s in sf.values())
    rows.append({"case": "C1-C5", "frozen diag.": f"{n_diag}/5 <= tol",
                 "CPITR status": f"crit. {n_sf}/5", "CPITR bound": f"{sf_solves} solves",
                 "SA-CPITR status": f"crit. {n_sa}/5", "SA-CPITR bound": "",
                 "event": f"{n_ev} events", "PDE": n_pde})
    top = max(C1_C5, key=lambda lab: pde_solves(sa[lab]))
    notes += [
        ("frozen diag. <= tol on C1-C5", f"{n_diag}/5"),
        ("CPITR: certified terminal criticality on C1-C5", f"{n_sf}/5"),
        ("SA-CPITR: certified terminal criticality on C1-C5", f"{n_sa}/5"),
        ("SA-CPITR anchor events on C1-C5", n_ev),
        ("SA-CPITR PDE solves on C1-C5", n_pde),
        ("SA-CPITR largest PDE solves on one case", f"{pde_solves(sa[top])} ({top})"),
        ("C6 offline gap, SA-CPITR point", sci(gaps["SA"])),
        ("C6 offline gap, CPITR point", sci(gaps["SF"])),
        ("C6 offline gap, frozen surrogate's feasible point", sci(gaps["frozen"])),
    ]
    return pd.DataFrame(rows), notes


def solver_cost(data, reference):
    """Solver cost, distance to the reference optima and wall clock of the seed-0 runs.

    The reference optimizer (SLSQP on the classical discretizations, one state and
    p tangent solves per objective-gradient evaluation) against the PDE solves of
    the campaign's anchors; the distance |c_ret - c*_ref| of each arm's returned
    control; and the wall clock of a complete run, offline training included.
    """
    ref = read_json(reference)
    folders = {"SA-CPITR": "sa_cpitr", "CPITR": "cpitr", "frozen": "frozen"}
    rows = []
    for lab in CASES:
        r = ref[SHORT[lab]]
        c_ref = np.atleast_1d(np.asarray(r["c_ref"], float))
        row = {"case": lab,
               "reference PDE solves": int(r["n_state_solves"]) + int(r["n_tangent_solves"]),
               "reference wall (s)": r["wall_seconds"],
               "anchor PDE solves": pde_solves(summary(data, "sa_cpitr", lab))}
        for name, folder in folders.items():
            s = summary(data, folder, lab)
            c = np.atleast_1d(np.asarray(s["c_final"], float))
            row[f"dist {name}"] = sci(float(np.linalg.norm(c - c_ref)))
        for name, folder in folders.items():
            row[f"wall {name} (min)"] = f"{summary(data, folder, lab)['wall_seconds'] / 60:.1f}"
        rows.append(row)
    t = pd.DataFrame(rows)
    minutes = {name: [round(summary(data, folder, lab)["wall_seconds"] / 60) for lab in CASES]
               for name, folder in folders.items()}
    frozen_h = sum(summary(data, "frozen", lab)["wall_seconds"] for lab in CASES) / 3600
    notes = [
        ("reference optimizer PDE solves C1-C6", joined(t["reference PDE solves"])),
        ("campaign anchor PDE solves C1-C6", joined(t["anchor PDE solves"])),
        ("one reference query (s)", span(t["reference wall (s)"], lambda x: f"{x:.1f}")),
        ("SA-CPITR returned controls: distance to the reference optima C1-C6", joined(t["dist SA-CPITR"])),
        ("frozen surrogate on C4: distance to the reference optimum",
         f"{float(t.set_index('case').loc['C4', 'dist frozen']):.2g}"),
        ("wall clock SA-CPITR C1-C6 (min)", joined(minutes["SA-CPITR"])),
        ("wall clock CPITR C1-C6 (min)", joined(minutes["CPITR"])),
        ("wall clock frozen surrogate, all six cases (h)", f"{frozen_h:.2f}"),
    ]
    return t, notes


def audit(data):
    """The theory against ground truth, per arm (seed-0 campaign).

    n: logged centers; (A), (B): worst ratio of true error to certificate for the
    objective and for the criticality transfer; steps: accepted steps; rho: range
    of the true ratio; gate: gradient-gate failures / those at which the exact
    transfer error met the demand; chi(c_ret): exact criticality at the returned
    point; bound: the reported terminal bound; eff.: bound / chi(c_ret).
    SF = solver-free arm; 'both' where the two arms are identical.  C6 claims
    feasibility and descent, not criticality, so its criticality columns are empty.
    """
    arms = {(a["case"], a["arm"]): a for a in check(data, "theory_audit.json")}
    rows = []
    for lab in CASES:
        pair = []
        for arm, (folder, key) in ARMS.items():
            a = arms[(SHORT[lab], key)]
            rho = [st["rho_true"] for st in a["steps"]]
            row = {"case": lab, "arm": arm, "n": a["n_centers"], "(A)": f"{a['A_worst_margin']:.2f}",
                   "(B)": "---", "steps": a["C_n_accepted"],
                   "rho": f"[{min(rho):.3f}, {max(rho):.3f}]",
                   "gate": "---", "chi(c_ret)": "---", "bound": "---", "eff.": "---"}
            if lab != "C6":
                bound = terminal_bound(summary(data, folder, lab))
                row.update({"(B)": f"{a['B_worst_margin']:.2f}",
                            "gate": f"{a['E_n_gate_fail']}/{a['E_n_gate_fail_transfer_ok']}",
                            "chi(c_ret)": sci(a["F_chi_true_ret"]), "bound": sci(bound),
                            "eff.": eff(bound / a["F_chi_true_ret"])})
            pair.append(row)
        same = all(pair[0][k] == pair[1][k] for k in pair[0] if k != "arm")
        rows += [dict(pair[0], arm="both")] if same else pair

    A = list(arms.values())
    A15 = [a for a in A if a["case"] != "case6"]
    n_fail = sum(a["E_n_gate_fail"] for a in A15)
    n_fail_ok = sum(a["E_n_gate_fail_transfer_ok"] for a in A15)
    notes = [
        ("logged centers, objective certificate valid at all",
         f"{sum(a['n_centers'] for a in A)} (valid: {all(a['A_valid'] for a in A)})"),
        ("tightest objective certificate (1 - worst ratio)",
         f"{100 * (1 - max(a['A_worst_margin'] for a in A)):.0f}%"),
        ("C1-C5 centers, criticality transfer valid at all",
         f"{sum(a['n_centers'] for a in A15)} (valid: {all(a['B_valid'] for a in A15)})"),
        ("accepted steps, all with true descent >= eta_1 pred",
         f"{sum(a['C_n_accepted'] for a in A)} (all: {all(a['C_descent_all'] for a in A)})"),
        ("gradient-gate failures on C1-C5 / truth would have passed", f"{n_fail}/{n_fail_ok}"),
        ("false gate passes on C1-C5", sum(a["E_cert_pass_but_transfer_fail"] for a in A15)),
        ("C1-C5 arms with chi(c_ret) <= tol", f"{sum(a['F_true_critical'] for a in A15)}/{len(A15)}"),
    ]
    return pd.DataFrame(rows), notes


def validation(data):
    """Ground-truth validation of the campaign (SA-CPITR returned controls).

    J_true: exact objective; cert./true error: certified and independently computed
    state errors (the norm is the case's: L2 in space, L2 in space-time for C2,
    terminal L2 for C4), effectivity their ratio; certified gap: the optimality gap
    on the convex cases (a gap whose scope is local is not claimed); on C6 the
    offline gap with the exact solution map, not a certificate of the method.
    """
    pairs = [("certified_state_L2", "true_state_L2"), ("certified_state_L2Q", "true_state_L2Q"),
             ("certified_stateT_L2", "true_stateT_L2")]
    gaps = c6_offline_gaps(data)
    rows = []
    for lab in CASES:
        s = summary(data, "sa_cpitr", lab)
        v = s["validation"]
        cert_key, true_key = next(p for p in pairs if p[0] in v)
        og = s.get("optimality_gap") or {}
        if lab == "C6":
            gap = f"{sci(gaps['SA'])} (offline, exact map)"
        elif og.get("gap_certified") and str(og.get("scope", "")).startswith("global"):
            gap = f"{sci(og['objective_gap'])} (global)"
        else:
            gap = "---"
        rows.append({"case": lab, "J_true": sci(v.get("J_true", v.get("J_true_modal")), 4),
                     "cert. error": sci(v[cert_key], 4), "true error": sci(v[true_key], 4),
                     "effectivity": f"{v['effectivity']:.1f}", "certified gap": gap})
    wave = summary(data, "sa_cpitr", "C4")["validation"]
    burgers = summary(data, "sa_cpitr", "C5")["validation"]
    notes = [
        ("C5 |c|^2 at return / P_max", f"{burgers['power_used']:.3f} / {burgers['power_max']:g}"),
        ("C5 coercivity margin kappa_lin", f"{burgers['coercivity_margin_kappa_lin']:.3f}"),
        ("C4 energy used / budget", f"{wave['energy_used']:.2f} / {wave['energy_max']:g}"),
    ]
    return pd.DataFrame(rows), notes


def cauchy_ratio(data):
    """Minimum over stepping iterations of the observed Cauchy ratio
    pred_k / [chi_k min(Delta_k, chi_k) / 2] per case and campaign; a value >= 1
    means the implied arc curvature kappa^C_k is zero at every step.

    Stepping iterations are the logged rows with pred_k > 0.  A log row carries the
    radius after the update, so Delta_k is the previous row's (--delta0 at k = 0).
    """
    rows, extremes = [], []
    for arm, label in (("SA", "SA-CPITR (budget 5)"), ("SF", "solver-free (budget 0)")):
        row = {"campaign": label}
        for lab in CASES:
            folder = ARMS[arm][0]
            log = run_log(data, folder, lab)
            delta0 = summary(data, folder, lab)["args"]["delta0"]
            radius = np.r_[delta0, log["Delta"].to_numpy()[:-1]]
            ratio = log["pred"] / (0.5 * log["chi"] * np.minimum(radius, log["chi"]))
            ratio = ratio[log["pred"] > 0]
            k_min = int(log["k"][ratio.idxmin()])
            row[lab] = f"{ratio.min():.1f}" if ratio.min() < 20 else f"{ratio.min():.0f}"
            if arm == "SA":
                extremes.append((ratio.min(), lab, k_min, ratio.max()))
        rows.append(row)
    extremes.sort()
    notes = [(f"smallest margins ({lab}, k={k})", f"{r:.1f}") for r, lab, k, _ in extremes[:3]]
    top = max(extremes, key=lambda e: e[3])
    notes.append((f"largest ratio ({top[1]})", f"{top[3]:.0f}"))
    return pd.DataFrame(rows), notes


def ablation_certified(abl):
    abl = abl.copy()
    abl["cert"] = abl["returned_bound"] <= TOL
    return abl


def paired_runs(abl):
    """SA-CPITR / solver-free pairs of the studies that vary the surrogate (seeds,
    width, training budget, bad surrogate): the same configuration run with solve
    budget 5 and 0."""
    runs = abl[abl.study.isin(["seeds", "width", "offline", "rescue"])]
    cfg = ["study", "case", "seed", "width", "depth", "offline_epochs", "offline_scale"]
    sa = runs[runs.solve_budget > 0].set_index(cfg)
    sf = runs[runs.solve_budget == 0].set_index(cfg)
    common = sa.index.intersection(sf.index)
    return sa.loc[common].reset_index(), sf.loc[common].reset_index()


def ablation_paired(abl):
    """Paired outcomes by study (240-run ablation, C1-C5): certified runs per arm,
    pairs decided by the solve in either direction, solves and wall clock of the
    budget-5 arm; the C6 extension is summarized separately."""
    sa, sf = paired_runs(ablation_certified(abl))
    c6 = (sa.case == CASES["C6"]).to_numpy()
    s, b = sa[~c6].reset_index(drop=True), sf[~c6].reset_index(drop=True)
    studies = {"seeds": "S1 seeds", "width": "S2 width", "offline": "S3 training budget",
               "rescue": "S5 bad surrogate"}

    def row(label, m):
        n = int(m.sum())
        return {"study": label,
                "SA certified": f"{int(s.cert[m].sum())}/{n}", "SF certified": f"{int(b.cert[m].sum())}/{n}",
                "SA only": int((s.cert[m] & ~b.cert[m]).sum()), "SF only": int((~s.cert[m] & b.cert[m]).sum()),
                "solves": int(s.solves[m].sum()),
                "wall SA (h)": f"{s.wall_seconds[m].sum() / 3600:.1f}",
                "wall SF (h)": f"{b.wall_seconds[m].sum() / 3600:.1f}"}

    t = pd.DataFrame([row(label, s.study == st) for st, label in studies.items()]
                     + [row("total", s.study == s.study)])
    unique = len(s[["case", "seed", "width", "depth", "offline_epochs", "offline_scale"]].drop_duplicates())
    s6, b6 = sa[c6], sf[c6]
    feasible = lambda x: sum(c6_feasible(r.val_surrogate_max_on_S, r.val_certified_Linf_margin, r.val_u_max_limit)
                             for r in x.itertuples())
    notes = [
        ("paired configurations on C1-C5 (unique)", f"{len(s)} ({unique})"),
        ("SA-CPITR certifies / solver-free certifies", f"{int(s.cert.sum())} / {int(b.cert.sum())}"),
        ("pairs decided for the method / against", f"{int((s.cert & ~b.cert).sum())} / {int((~s.cert & b.cert).sum())}"),
        ("wall clock ratio SA-CPITR / solver-free", f"{s.wall_seconds.sum() / b.wall_seconds.sum():.2f}"),
        ("largest number of events in one budget-5 run", int(s.solves.max())),
        ("C6 extension: pairs, solves", f"{len(s6)}, {int(s6.solves.sum())}"),
        ("C6 extension: wall clock SA / SF (h)",
         f"{s6.wall_seconds.sum() / 3600:.1f} / {b6.wall_seconds.sum() / 3600:.1f}"),
        ("C6 extension: runs passing the feasibility test, SA / SF", f"{feasible(s6)} / {feasible(b6)} of {len(s6)}"),
        ("C6 extension: returned controls truly feasible",
         f"{int(s6.val_true_constraint_satisfied.sum() + b6.val_true_constraint_satisfied.sum())} of {2 * len(s6)}"),
    ]
    return t, notes


def ablation_seeds(abl):
    """Seed study S1: certified runs out of five seeds, solves of the budget-5 arm
    and mean wall clock per run; C6 (extension) counts runs whose returned control
    passes the feasibility test of the state-constraint theorem."""
    abl = ablation_certified(abl)
    S1 = abl[abl.study == "seeds"]
    names = {"C1": "C1 Poisson", "C2": "C2 heat", "C3": "C3 semilinear", "C4": "C4 wave", "C5": "C5 Burgers"}
    rows, tot = [], np.zeros(3, int)
    for lab, name in names.items():
        g = S1[S1.case == CASES[lab]]
        a, b = g[g.solve_budget > 0], g[g.solve_budget == 0]
        counts = np.array([a.cert.sum(), b.cert.sum(), a.solves.sum()], int)
        tot += counts
        rows.append({"case": name, "SA certified": counts[0], "SF certified": counts[1], "solves": counts[2],
                     "mean wall SA (min)": f"{a.wall_seconds.mean() / 60:.1f}",
                     "mean wall SF (min)": f"{b.wall_seconds.mean() / 60:.1f}"})
    g15 = S1[S1.case != CASES["C6"]]
    rows.append({"case": "total C1-C5", "SA certified": tot[0], "SF certified": tot[1], "solves": tot[2],
                 "mean wall SA (min)": f"{g15[g15.solve_budget > 0].wall_seconds.sum() / 3600:.1f} h (sum)",
                 "mean wall SF (min)": f"{g15[g15.solve_budget == 0].wall_seconds.sum() / 3600:.1f} h (sum)"})
    g6 = S1[S1.case == CASES["C6"]]
    a, b = g6[g6.solve_budget > 0], g6[g6.solve_budget == 0]
    feasible = lambda x: sum(c6_feasible(r.val_surrogate_max_on_S, r.val_certified_Linf_margin, r.val_u_max_limit)
                             for r in x.itertuples())
    rows.append({"case": "C6 (ext.), feasible", "SA certified": feasible(a), "SF certified": feasible(b),
                 "solves": int(a.solves.sum()), "mean wall SA (min)": f"{a.wall_seconds.mean() / 60:.1f}",
                 "mean wall SF (min)": f"{b.wall_seconds.mean() / 60:.1f}"})
    decisive = S1[S1.case.isin([CASES[c] for c in ("C2", "C4", "C5")])]
    d_sa, d_sf = decisive[decisive.solve_budget > 0], decisive[decisive.solve_budget == 0]
    won = d_sa[d_sa.cert]
    notes = [
        ("C2, C4, C5: SA-CPITR / solver-free certified",
         f"{int(d_sa.cert.sum())}/{len(d_sa)} / {int(d_sf.cert.sum())}/{len(d_sf)}"),
        ("each of those certificates with a single gradient anchor",
         bool(((won.R3 == 1) & (won.solves == 1)).all())),
    ]
    return pd.DataFrame(rows), notes


def policy_c5(abl, policy):
    """C5 seed study under the budget-before-abstention rule (R1): the returned bound
    of SA-CPITR per seed with the campaign's abstention order and with (R1)."""
    legacy = abl[(abl.study == "seeds") & (abl.solve_budget > 0) & (abl.case == CASES["C5"])].set_index("seed")
    r1 = policy[(policy.study == "policy") & policy.tag.str.startswith("sa_")
                & (policy.case == CASES["C5"])].set_index("seed")
    rows = []
    for seed in sorted(legacy.index):
        a, b = legacy.loc[seed], r1.loc[seed]
        rows.append({"seed": seed,
                     "campaign status": a.status, "campaign bound": sci(a.returned_bound),
                     "campaign certified": bool(a.returned_bound <= TOL), "campaign solves": int(a.solves),
                     "(R1) status": b.status, "(R1) bound": sci(b.returned_bound),
                     "(R1) certified": bool(b.returned_bound <= TOL), "(R1) solves": int(b.solves)})
    t = pd.DataFrame(rows)
    notes = [("C5 seeds certified by SA-CPITR, campaign rule / (R1)",
              f"{int(t['campaign certified'].sum())} / {int(t['(R1) certified'].sum())} of {len(t)}")]
    return t, notes


def ood_c2(ood):
    """C2 out of distribution: six runs per arm (two training-box levels x three
    seeds); certified = chi-bound <= tol at the returned control; distance to the
    exact optimum c* = (5, 2); ranges over the six runs."""
    c2 = ood[ood.case.str.startswith("case2")]
    rows = []
    for arm, label in (("frozen", "frozen surrogate"), ("base", "CPITR"), ("sa", "SA-CPITR")):
        g = c2[c2.arm == arm]
        rows.append({"arm": label, "certified": f"{int((g.returned_bound <= TOL).sum())}/{len(g)}",
                     "|c_T - c*|": span(g.val_abs_A_error), "bound at return": span(g.returned_bound),
                     "wall (min)": span(g.wall_seconds / 60)})
    sf, sa = c2[c2.arm == "base"], c2[c2.arm == "sa"]
    notes = [
        ("CPITR runs holding the design-space gap certificate",
         f"{int((sf.status == 'gap_target_reached').sum())}/{len(sf)}"),
        ("SA-CPITR runs with exactly one gradient anchor",
         f"{int(((sa.R3 == 1) & (sa.solves == 1)).sum())}/{len(sa)}"),
    ]
    return pd.DataFrame(rows), notes


def ood_c5_long(ood_long, reference):
    """C5 out of distribution with an eight-hour budget (moderate level, seed 0):
    the solver-free run and SA-CPITR under the event rules (R1) and (R2)."""
    j_star = read_json(reference)["case5"]["J_ref"]
    rows = []
    for arm, label in (("base", "CPITR"), ("sa", "SA-CPITR")):
        r = ood_long[ood_long.arm == arm].iloc[0]
        rows.append({"arm": label, "status": r.status, "iterations": int(r.iters),
                     "wall (h)": f"{r.wall_seconds / 3600:.1f}", "bound at return": sci(r.returned_bound),
                     "state anchors": int(r.R1), "J_true": sci(r.val_J_true, 4),
                     "J_true / J* - 1": f"{100 * (r.val_J_true / j_star - 1):.1f}%"})
    t = pd.DataFrame(rows)
    notes = [
        ("CPITR stops by futility after (h), at bound", f"{t['wall (h)'][0]}, {t['bound at return'][0]}"),
        ("SA-CPITR ends at bound, state anchors, J_true above J*",
         f"{t['bound at return'][1]}, {t['state anchors'][1]}, {t['J_true / J* - 1'][1]}"),
    ]
    return t, notes


# ----------------------------------------------------------------- driver
def emit(out, name, title, table, notes, key_numbers):
    """Print one table with its notes and write it to <out>/<name>.csv."""
    path = os.path.join(out, name + ".csv")
    table.to_csv(path, index=False)
    print(f"\n== {title} ==   [{os.path.relpath(path)}]")
    print(table.to_string(index=False))
    for item, value in notes:
        print(f"   {item}: {value}")
        key_numbers.append({"table": name, "item": item, "value": value})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"), help="folder of the run records")
    ap.add_argument("--reference", default=os.path.join(ROOT, "src", "solvers", "reference_optima.json"),
                    help="reference optima c*_ref of the six cases")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables"), help="output folder")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    data = args.data
    abl = pd.read_csv(os.path.join(data, "ablation", "ablation_runs.csv"))
    policy = pd.read_csv(os.path.join(data, "policy_study", "policy_runs.csv"))
    ood = pd.read_csv(os.path.join(data, "ood", "ood_runs.csv"))
    ood_long = pd.read_csv(os.path.join(data, "ood", "ood_long_runs.csv"))

    key_numbers = []
    for name, title, (table, notes) in (
        ("main_results", "Main results at seed 0", main_results(data)),
        ("solver_cost", "Solver cost, distance to the reference optima and wall clock",
         solver_cost(data, args.reference)),
        ("audit", "The theory against ground truth, per arm", audit(data)),
        ("validation", "Ground-truth validation of the campaign", validation(data)),
        ("cauchy_ratio", "Minimum observed Cauchy ratio per case and campaign", cauchy_ratio(data)),
        ("ablation_paired", "Paired outcomes by study", ablation_paired(abl)),
        ("ablation_seeds", "Seed study: certified runs out of five seeds", ablation_seeds(abl)),
        ("policy_c5", "C5 seed study under the budget-before-abstention rule", policy_c5(abl, policy)),
        ("ood_c2", "C2 out of distribution", ood_c2(ood)),
        ("ood_c5_long", "C5 out of distribution, eight-hour budget", ood_c5_long(ood_long, args.reference)),
    ):
        emit(args.out, name, title, table, notes, key_numbers)
    pd.DataFrame(key_numbers).to_csv(os.path.join(args.out, "key_numbers.csv"), index=False)
    print(f"\nwrote {len(key_numbers)} key numbers and the tables to {os.path.relpath(args.out)}")


if __name__ == "__main__":
    main()
