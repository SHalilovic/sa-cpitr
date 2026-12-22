#!/usr/bin/env python3
"""Effect of Mode A per fixture: what changed between the arms and through which mechanism.

Inputs: the run folders, the analysis tables of the GPU machine (results_modeA_stress:
exact anchored test at the returned controls, regime check, fork check, family F) and the
CPU pilot of A_c2w_tol2e-5_s0 (for the size of the gradient bias on the two machines).

Outputs (new files):
  mechanisms.csv     one row per fixture: regime, entry, arms after the fork (steps tried,
                     accepted, rejections by class), solves by role, stop, certificates,
                     returned and exact bounds, outcome class
  B_window.csv       the two fixtures of family B, iteration by iteration after the entry:
                     chi and eta_g of both arms against tol
  key_numbers.json   numbers quoted in RESULTS_modeA_stress.md

    python s2_mechanisms.py --runs <runs_modeA_stress> --gpu_results <results_modeA_stress> \\
        --pilot_fixtures <pilot_cpu/analysis_fix_r2_final/stress_fixtures.csv> --out ../results
"""
from __future__ import annotations

import argparse
import os

import stress_load as L


def arm_after_fork(d, kf, arm):
    rows = [r for r in d["rows"] if kf is not None and int(r["k"]) >= kf]
    tried = [r for r in rows if L.step_attempted(r)]
    acc = [r for r in rows if L.accepted_step(r)]
    rej = [L.rejection_class(r) for r in tried if not L.accepted_step(r)]
    flags = L.modeA_step_flags(d) if arm == "on" else [False] * len(d["rows"])
    mA = [r for r, fl in zip(d["rows"], flags) if fl]
    sa = d["S"].get("sa", {})
    roles = sa.get("solves_by_role", {})
    levels = [e.get("level") or 0 for e in sa.get("solve_events", [])]
    return dict(steps_tried=len(tried), steps_accepted=len(acc),
                modeA_steps_tried=len(mA), modeA_steps_accepted=sum(1 for r in mA if L.accepted_step(r)),
                modeA_rej_certificate=sum(1 for r in mA if L.rejection_class(r) == "certificate"),
                modeA_rej_model=sum(1 for r in mA if L.rejection_class(r) == "model"),
                accepted_k=";".join(r["k"] for r in acc),
                modeA_accepted_k=";".join(r["k"] for r in mA if L.accepted_step(r)),
                rej_certificate=rej.count("certificate"), rej_model=rej.count("model"), rej_other=rej.count("other"),
                R1=roles.get("R1", 0), R2=roles.get("R2", 0), R3=roles.get("R3", 0),
                state_solves=sa.get("n_state_solves"), tangent_solves=sa.get("n_tangent_solves"),
                pde_solves=(sa.get("n_state_solves") or 0) + (sa.get("n_tangent_solves") or 0),
                max_mesh_level=max(levels) if levels else 0,
                status=d["S"]["status"], iters=d["S"].get("iters"),
                last_row_bound_over_tol=L.bound(d["rows"][-1]) / d["tol"],
                returned_bound_over_tol=L.f(d["S"].get("returned_bound")) / d["tol"])


def centres_differ(don, doff):
    """First iteration at which the logged iterate differs between the arms (None: never)."""
    off_by_k = {int(r["k"]): r for r in doff["rows"]}
    for r in don["rows"]:
        o = off_by_k.get(int(r["k"]))
        if o is not None and L.controls(r) != L.controls(o):
            return int(r["k"])
    return None


def outcome_class(fx_row, on, off, k_centre):
    if off is None:
        return "arm off not run (family F)"
    if fx_row["fork"].startswith("no Mode A"):
        return "no Mode A entry"
    if fx_row["same_certification"] == "False":
        return "certification differs"
    if fx_row["same_returned_control"] == "False":
        return "returned control differs"
    if k_centre is not None:
        return "iterates differ, same return"
    if on["status"] != off["status"] or on["iters"] != off["iters"]:
        return "same iterates, different stop"
    return "same iterates and stop"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--gpu_results", required=True)
    ap.add_argument("--pilot_fixtures", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fxs = {r["fixture"]: r for r in L.read_csv(os.path.join(a.gpu_results, "stress_fixtures.csv"))}
    runs = {(r["fixture"], r["arm"]): r for r in L.read_csv(os.path.join(a.gpu_results, "stress_runs.csv"))}
    pilot = {r["fixture"]: r for r in L.read_csv(a.pilot_fixtures)}
    out, bwin = [], []
    for fx in L.fixtures(a.runs):
        F = fxs[fx]
        don, doff = L.load_arm(a.runs, fx, "on"), L.load_arm(a.runs, fx, "off")
        kf = don["F"][0]["k"] if don["F"] else None
        on = arm_after_fork(don, kf, "on")
        off = arm_after_fork(doff, kf, "off") if doff else None
        k_centre = centres_differ(don, doff) if doff else None
        ron, roff = runs[(fx, "on")], runs.get((fx, "off"), {})
        rec = dict(fixture=fx, family=fx[0], regime=L.FAMILY[fx[0]], tol=don["tol"],
                   regime_realized=F["regime_realized"], fork=F["fork"], first_entry_k=kf,
                   first_entry_trigger=F["first_entry_trigger"], entries_on=len(don["F"]),
                   rel_projected_step_change=L.f(F["max_rel_projected_step_change"]),
                   chi_theta_entry_over_tol=L.f(F["chi_theta_at_first_entry"]) / don["tol"],
                   anchored_bound_entry_over_tol=L.f(F["anchored_bound_at_first_entry"]) / don["tol"],
                   first_divergent_row=F.get("first_divergent_row"))
        for nm, s in (("on", on), ("off", off)):
            if s is None:
                continue
            for k, v in s.items():
                rec[f"{k}_{nm}"] = v
        for nm, r in (("on", ron), ("off", roff)):
            if r:
                rec[f"certified_{nm}"] = r["certified"]
                rec[f"gap_certified_{nm}"] = r["gap_certified"]
                rec[f"certified_distance_{nm}"] = r["certified_distance"]
                rec[f"exact_over_tol_{nm}"] = L.f(r["exact_bound_over_tol"])
                rec[f"truly_tol_critical_{nm}"] = r["truly_tol_critical"]
                rec[f"dist_to_ref_{nm}"] = L.f(r["dist_to_ref"])
                rec[f"J_rel_to_ref_{nm}"] = L.f(r["J_rel_to_ref"])
        rec["same_returned_control"] = F.get("same_returned_control")
        rec["control_distance"] = L.f(F.get("control_distance"))
        rec["J_on_over_off"] = L.f(F.get("J_on_over_off"))
        rec["first_k_iterates_differ"] = k_centre
        rec["outcome"] = outcome_class(F, on, off, k_centre)
        rec["centre_rows"] = F["centre_rows"]
        rec["centre_max_abs_rel_dev"] = F["centre_max_abs_rel_dev"]
        out.append(rec)
        if fx[0] == "B":
            ron_rows = {int(r["k"]): r for r in don["rows"]}
            for r in doff["rows"]:
                k = int(r["k"])
                if k < kf:
                    continue
                o = ron_rows.get(k)
                bwin.append(dict(fixture=fx, k=k, tol=don["tol"],
                                 chi_on=L.f(o["chi"]) if o else None, eta_g_on=L.f(o["eta_g"]) if o else None,
                                 bound_on_over_tol=(L.bound(o) / don["tol"]) if o else None,
                                 chi_off=L.f(r["chi"]), eta_g_off=L.f(r["eta_g"]),
                                 bound_off_over_tol=L.bound(r) / don["tol"], event_off=r["sa_event"],
                                 event_on=o["sa_event"] if o else None))
    os.makedirs(a.out, exist_ok=True)
    L.write_csv(os.path.join(a.out, "mechanisms.csv"), out)
    L.write_csv(os.path.join(a.out, "B_window.csv"), bwin)

    by = {r["fixture"]: r for r in out}
    forked = [r for r in out if r["family"] != "F"]
    entered = [r for r in forked if not r["fork"].startswith("no Mode A")]
    kn = dict(
        fixtures_forked=len(forked), fixtures_with_entry=len(entered),
        all_forks_clean=all(r["fork"] == "clean" for r in entered),
        outcome_counts={c: sum(1 for r in forked if r["outcome"] == c) for c in sorted({r["outcome"] for r in forked})},
        regime_realized={fam: [r["fixture"] for r in out if r["family"] == fam and r["regime_realized"] == "True"]
                         for fam in "ABCDF"},
        pde_solves_total=dict(on=sum(r["pde_solves_on"] for r in forked), off=sum(r["pde_solves_off"] for r in forked)),
        pde_solves_on_less=[r["fixture"] for r in forked if r["pde_solves_on"] < r["pde_solves_off"]],
        pde_solves_on_more=[r["fixture"] for r in forked if r["pde_solves_on"] > r["pde_solves_off"]],
        modeA_steps_tried_total=sum(r["modeA_steps_tried_on"] for r in forked),
        modeA_steps_accepted_total=sum(r["modeA_steps_accepted_on"] for r in forked),
        modeA_steps_accepted=[(r["fixture"], r["modeA_accepted_k_on"],
                               "off accepted its own step at that iteration"
                               if r["modeA_accepted_k_on"] in r["accepted_k_off"].split(";") else "off rejected")
                              for r in forked if r["modeA_steps_accepted_on"]],
        modeA_rejections=dict(certificate=sum(r["modeA_rej_certificate_on"] for r in forked),
                              model=sum(r["modeA_rej_model_on"] for r in forked)),
        rejections_after_fork_on=dict(certificate=sum(r["rej_certificate_on"] for r in entered),
                                      model=sum(r["rej_model_on"] for r in entered),
                                      other=sum(r["rej_other_on"] for r in entered)),
        A_bias_gpu={r["fixture"]: r["rel_projected_step_change"] for r in out if r["family"] == "A"
                    and r["first_entry_k"] is not None},
        A_bias_cpu_pilot={k: L.f(v["max_rel_projected_step_change"]) for k, v in pilot.items()},
        B={fx: dict(tol=by[fx]["tol"], on_bound_over_tol=by[fx]["anchored_bound_entry_over_tol"],
                    off_min_bound_over_tol=min(w["bound_off_over_tol"] for w in bwin if w["fixture"] == fx),
                    pde=(by[fx]["pde_solves_on"], by[fx]["pde_solves_off"]),
                    exact_over_tol=by[fx]["exact_over_tol_on"], status=(by[fx]["status_on"], by[fx]["status_off"]))
           for fx in by if fx[0] == "B"},
        centre_audit_max_abs_rel_dev=max(L.f(r["centre_max_abs_rel_dev"]) for r in out
                                         if r["centre_max_abs_rel_dev"] not in ("", None)),
    )
    L.write_json(os.path.join(a.out, "key_numbers.json"), kn)


if __name__ == "__main__":
    main()
