#!/usr/bin/env python3
"""Effect of Mode A per fixture of the biased-gradient fork, and the mechanisms behind it.

Inputs: the run folders and the analysis tables of the GPU machine (results_modeA_regimeA:
regime check, fork check, exact anchored test at the returned controls, objective and
distance to the reference optimum).

For every fixture and arm (after the first entry): steps tried and accepted, steps taken
with the Mode A model (attributed from the entry records: an E1 entry happens after the
row label of its iteration is set), their rejection classes, the longest run of rejected
Mode A steps without release, solves by role, stop and whether arm on stopped in the very
iteration of an E1 entry (the futility rule fires on the deficit measured before the
entry).  The returned controls are compared by the true objective (C4: J / J* - 1) or by
the distance to the reference optimum (C2, whose optimal value is ~0), together with the
exact anchored test:

  on better / on worse   the primary measure differs by more than 5% relative and the
                         exact test does not contradict it by more than 5%
  same control           identical returned control
  mixed                  anything else

Outputs (new files): mechanisms.csv, modeA_steps.csv (every Mode A step with the step of
arm off at the same iteration), key_numbers.json.

    python s2_mechanisms.py --runs <runs_modeA_regimeA> --gpu_results <results_modeA_regimeA> --out ../results
"""
from __future__ import annotations

import argparse
import os
import re

import stress_load as L


def stop_info(runs, fx, arm, d):
    p = os.path.join(runs, fx, arm, "stdout.txt")
    txt = open(p).read() if os.path.exists(p) else ""
    term = re.findall(r"^\[k=(\d+)\] (TERMINATE: [^\n]*|CERTIFIED STOP[^\n]*)", txt, flags=re.M)
    k_term, msg = (int(term[-1][0]), term[-1][1][:80]) if term else (None, "")
    e1_k = [int(e["k"]) for e in d["F"] if str(e.get("trigger", "")).startswith("E1")]
    same = bool(k_term is not None and "gate unreachable" in msg and k_term in e1_k)
    return k_term, msg, same


def longest_modeA_rejection_run(d, flags):
    best = cur = 0
    for r, fl in zip(d["rows"], flags):
        if fl and not L.accepted_step(r):
            cur += 1
            best = max(best, cur)
        elif fl:
            cur = 0
    return best


def compare(fx, ron, roff, same_ctrl):
    if same_ctrl:
        return "same control"
    key = "J_rel_to_ref" if "_c4w_" in fx else "dist_to_ref"
    a, b = L.f(ron[key]), L.f(roff[key])
    ea, eb = L.f(ron["exact_bound"]), L.f(roff["exact_bound"])
    rel = (a - b) / max(abs(b), 1e-300)
    erel = (ea - eb) / max(abs(eb), 1e-300)
    if rel < -0.05 and erel < 0.05:
        return "on better"
    if rel > 0.05 and erel > -0.05:
        return "on worse"
    return "mixed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--gpu_results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fxs = {r["fixture"]: r for r in L.read_csv(os.path.join(a.gpu_results, "regimeA_fixtures.csv"))}
    runs = {(r["fixture"], r["arm"]): r for r in L.read_csv(os.path.join(a.gpu_results, "regimeA_runs.csv"))}
    out, steps = [], []
    for fx in L.fixtures(a.runs):
        F = fxs[fx]
        don, doff = L.load_arm(a.runs, fx, "on"), L.load_arm(a.runs, fx, "off")
        kf = don["F"][0]["k"] if don["F"] else None
        flags = L.modeA_step_flags(don)
        rec = dict(fixture=fx, family=fx[0], case="C2" if "_c2w_" in fx else "C4", seed=int(fx.split("_s")[-1]),
                   regime_realized=F["regime_realized"], fork=F["fork"], first_entry_k=kf,
                   first_entry_trigger=F["first_entry_trigger"],
                   step_change_max=L.f(F["max_rel_projected_step_change"]),
                   bias_parallel=L.f(F.get("first_entry_bias_parallel")),
                   bias_perpendicular=L.f(F.get("first_entry_bias_perpendicular")),
                   min_cos=L.f(F["min_cos_g_a_g_theta"]))
        for arm, d in (("on", don), ("off", doff)):
            rows = [r for r in d["rows"] if kf is not None and int(r["k"]) >= kf]
            tried = [r for r in rows if L.step_attempted(r)]
            acc = [r for r in rows if L.accepted_step(r)]
            sa = d["S"].get("sa", {})
            k_term, msg, e1_same = stop_info(a.runs, fx, arm, d)
            R = runs[(fx, arm)]
            rec.update({f"status_{arm}": d["S"]["status"], f"iters_{arm}": d["S"].get("iters"),
                        f"entries_{arm}": len(d["F"]),
                        f"steps_tried_{arm}": len(tried), f"steps_accepted_{arm}": len(acc),
                        f"rej_certificate_{arm}": sum(1 for r in tried if L.rejection_class(r) == "certificate"),
                        f"rej_model_{arm}": sum(1 for r in tried if L.rejection_class(r) == "model"),
                        f"pde_{arm}": (sa.get("n_state_solves") or 0) + (sa.get("n_tangent_solves") or 0),
                        f"R1_{arm}": sa.get("solves_by_role", {}).get("R1"),
                        f"R2_{arm}": sa.get("solves_by_role", {}).get("R2"),
                        f"stop_k_{arm}": k_term, f"stop_msg_{arm}": msg,
                        f"stop_in_E1_iteration_{arm}": e1_same,
                        f"certified_{arm}": R["certified"], f"exact_over_tol_{arm}": L.f(R["exact_bound_over_tol"]),
                        f"J_rel_{arm}": L.f(R["J_rel_to_ref"]), f"dist_{arm}": L.f(R["dist_to_ref"])})
        mA = [r for r, fl in zip(don["rows"], flags) if fl]
        rec.update(modeA_tried=len(mA), modeA_accepted=sum(1 for r in mA if L.accepted_step(r)),
                   modeA_rej_certificate=sum(1 for r in mA if L.rejection_class(r) == "certificate"),
                   modeA_rej_model=sum(1 for r in mA if L.rejection_class(r) == "model"),
                   modeA_longest_rejection_run=longest_modeA_rejection_run(don, flags))
        same_ctrl = F["same_returned_control"] == "True"
        rec["same_returned_control"] = same_ctrl
        rec["outcome"] = ("no Mode A entry" if F["fork"].startswith("no Mode A")
                          else compare(fx, runs[(fx, "on")], runs[(fx, "off")], same_ctrl))
        rec["certification_differs"] = F["same_certification"] == "False"
        out.append(rec)
        off_by_k = {int(r["k"]): r for r in doff["rows"]}
        for r, fl in zip(don["rows"], flags):
            if not fl:
                continue
            o = off_by_k.get(int(r["k"]))
            steps.append(dict(fixture=fx, family=fx[0], k=int(r["k"]), Delta=L.f(r["Delta"]), pred=L.f(r["pred"]),
                              rho=L.f(r["rho"]), rho_raw=L.f(r["rho_raw"]), one_minus_rho_raw=1.0 - L.f(r["rho_raw"]),
                              sum_etaJ_over_pred=L.f(r.get("sum_etaJ")) / max(L.f(r["pred"]), 1e-300),
                              accepted=L.accepted_step(r), rejection=L.rejection_class(r),
                              off_step=bool(o is not None and L.step_attempted(o)),
                              off_rho=L.f(o["rho"]) if o else float("nan"),
                              off_rho_raw=L.f(o["rho_raw"]) if o else float("nan"),
                              off_accepted=bool(o is not None and L.accepted_step(o))))
    os.makedirs(a.out, exist_ok=True)
    L.write_csv(os.path.join(a.out, "mechanisms.csv"), out)
    L.write_csv(os.path.join(a.out, "modeA_steps.csv"), steps)

    S = [r for r in out if r["family"] == "S"]
    Rf = [r for r in out if r["family"] == "R"]

    def counts(rs):
        return {c: sum(1 for r in rs if r["outcome"] == c) for c in sorted({r["outcome"] for r in rs})}
    kn = dict(
        S_regime_realized=[r["fixture"] for r in S if r["regime_realized"] == "True"],
        S_outcomes=counts(S), R_outcomes=counts(Rf),
        S_outcomes_by_case={c: counts([r for r in S if r["case"] == c]) for c in ("C2", "C4")},
        certification_differs=[(r["fixture"], r["certified_on"], r["certified_off"]) for r in out if r["certification_differs"]],
        stop_in_E1_iteration_on=[r["fixture"] for r in out if r["stop_in_E1_iteration_on"]],
        stop_in_E1_iteration_off=[r["fixture"] for r in out if r["stop_in_E1_iteration_off"]],
        pde=dict(S_on=sum(r["pde_on"] for r in S), S_off=sum(r["pde_off"] for r in S),
                 R_on=sum(r["pde_on"] for r in Rf), R_off=sum(r["pde_off"] for r in Rf)),
        modeA_steps=dict(tried=len(steps), accepted=sum(1 for s in steps if s["accepted"]),
                         certificate=sum(1 for s in steps if s["rejection"] == "certificate"),
                         model=sum(1 for s in steps if s["rejection"] == "model"),
                         accepted_where_off_rejected=sum(1 for s in steps if s["accepted"] and s["off_step"] and not s["off_accepted"]),
                         rejected_where_off_accepted=sum(1 for s in steps if not s["accepted"] and s["off_accepted"])),
        longest_modeA_rejection_run={r["fixture"]: r["modeA_longest_rejection_run"] for r in out if r["modeA_tried"]},
    )
    L.write_json(os.path.join(a.out, "key_numbers.json"), kn)


if __name__ == "__main__":
    main()
