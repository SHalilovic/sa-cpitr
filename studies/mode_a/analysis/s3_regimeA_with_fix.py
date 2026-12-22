#!/usr/bin/env python3
"""The biased-gradient fork with the futility-count fix: on against off for all 16 fixtures.

Each arm enters with its rerun if it was rerun (e1fix_outcomes.csv of the GPU analysis,
columns *_rerun) and with its earlier run otherwise (mechanisms.csv of the biased-gradient
analysis); an arm that was not rerun is unchanged by the fix (predict_affected.py).  The
returned controls are compared from the run summaries.  The comparison rule is that of the
biased-gradient analysis (s2_mechanisms.compare): C2 by the distance to the reference
optimum, C4 by J / J* - 1; better or worse when the relative difference exceeds 5% and the
exact terminal test does not move the other way by more than 5%; 'same control' when the
returned controls are equal; no Mode A entry in either arm is reported as such.

Outputs (new files): regimeA_with_fix.csv (with the values before the fix, columns *_before),
regimeA_with_fix.md, regimeA_with_fix_summary.json

    python s3_regimeA_with_fix.py --pkg_code <modeA_e1fix/code> --e1fix_runs <runs_modeA_e1fix> \\
        --gpu_results <results_modeA_e1fix> --regimeA_runs <runs_modeA_regimeA> \\
        --mechanisms <modeA_regimeA_analysis/results/mechanisms.csv> --out ../results
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import e1_common as E


def compare(fx, on, off, same_ctrl):
    if same_ctrl:
        return "same control"
    key = "J_rel" if "_c4w_" in fx else "dist"
    a, b = on[key], off[key]
    ea, eb = on["exact_over_tol"], off["exact_over_tol"]
    rel = (a - b) / max(abs(b), 1e-300)
    erel = (ea - eb) / max(abs(eb), 1e-300)
    if rel < -0.05 and erel < 0.05:
        return "on better"
    if rel > 0.05 and erel > -0.05:
        return "on worse"
    return "mixed"


def main():
    ap = argparse.ArgumentParser()
    for k in ("pkg_code", "e1fix_runs", "gpu_results", "regimeA_runs", "mechanisms", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    SC, AE, _ = E.set_package(a.pkg_code)
    M = {r["fixture"]: r for r in E.read_csv(a.mechanisms)}
    O = {(r["fixture"], r["arm"]): r for r in E.read_csv(os.path.join(a.gpu_results, "e1fix_outcomes.csv"))}
    out = []
    for fx in sorted(M, key=lambda x: (x[0] != "S", x)):
        m = M[fx]
        arms = {}
        for arm in ("on", "off"):
            if (fx, arm) in O:
                o = O[(fx, arm)]
                d = SC.load_arm(os.path.join(a.e1fix_runs, fx, arm))
                arms[arm] = dict(source="rerun", status=o["status_rerun"], iters=int(o["iters_rerun"]),
                                 J_rel=E.f(o["J_rel_to_ref_rerun"]), dist=E.f(o["dist_to_ref_rerun"]),
                                 exact_over_tol=E.f(o["exact_bound_over_tol_rerun"]), pde=int(E.f(o["pde_solves_rerun"])),
                                 modeA=f"{o['modeA_steps_tried_rerun']}/{o['modeA_steps_accepted_rerun']}",
                                 c_final=d["S"]["c_final"])
            else:
                d = SC.load_arm(os.path.join(a.regimeA_runs, fx, arm))
                arms[arm] = dict(source="earlier", status=m[f"status_{arm}"], iters=int(m[f"iters_{arm}"]),
                                 J_rel=E.f(m[f"J_rel_{arm}"]), dist=E.f(m[f"dist_{arm}"]),
                                 exact_over_tol=E.f(m[f"exact_over_tol_{arm}"]), pde=int(E.f(m[f"pde_{arm}"])),
                                 modeA=(f"{m['modeA_tried']}/{m['modeA_accepted']}" if arm == "on" else "-"),
                                 c_final=d["S"]["c_final"])
        on, off = arms["on"], arms["off"]
        same = bool(np.max(np.abs(np.subtract(on["c_final"], off["c_final"]))) == 0)
        if m["outcome"] == "no Mode A entry":
            outcome = "no Mode A entry"
        else:
            outcome = compare(fx, on, off, same)
        rec = dict(fixture=fx, family=m["family"], case=m["case"], seed=m["seed"], regime_realized=m["regime_realized"],
                   outcome_before=m["outcome"], outcome_with_fix=outcome, same_returned_control=same,
                   source_on=on["source"], source_off=off["source"])
        for arm, x in arms.items():
            for k_ in ("status", "iters", "J_rel", "dist", "exact_over_tol", "pde", "modeA"):
                rec[f"{k_}_{arm}"] = x[k_]
        for arm in ("on", "off"):                       # values before the fix (mechanisms.csv)
            for k_ in ("J_rel", "dist", "exact_over_tol", "pde"):
                rec[f"{k_}_{arm}_before"] = E.f(m[f"{k_}_{arm}"])
        out.append(rec)
    E.write_csv(os.path.join(a.out, "regimeA_with_fix.csv"), out)
    S = dict()
    for fam in ("S", "R"):
        rows = [r for r in out if r["family"] == fam]
        S[fam] = dict(
            before={o: sum(1 for r in rows if r["outcome_before"] == o) for o in sorted({r["outcome_before"] for r in rows})},
            with_fix={o: sum(1 for r in rows if r["outcome_with_fix"] == o) for o in sorted({r["outcome_with_fix"] for r in rows})},
            realized_with_fix={o: sum(1 for r in rows if r["regime_realized"] == "True" and r["outcome_with_fix"] == o)
                               for o in sorted({r["outcome_with_fix"] for r in rows})},
            pde_on=sum(r["pde_on"] for r in rows), pde_off=sum(r["pde_off"] for r in rows))
    E.write_json(os.path.join(a.out, "regimeA_with_fix_summary.json"), S)
    lines = ["| fixture | regime realized | on: stop, iterations | off: stop, iterations | Mode A steps tried / accepted "
             "| J/J*−1 (C4) or distance (C2), on / off | exact bound / tol, on / off | PDE solves, on / off "
             "| without the restart | with the restart |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        q = "J_rel" if r["case"] == "C4" else "dist"
        mark = lambda arm: "†" if r[f"source_{arm}"] == "rerun" else ""  # noqa: E731
        lines.append(f"| {r['fixture']} | {'yes' if r['regime_realized'] == 'True' else 'no'} | "
                     f"{r['status_on']}, {r['iters_on']}{mark('on')} | {r['status_off']}, {r['iters_off']}{mark('off')} | "
                     f"{r['modeA_on']} | {r[q + '_on']:.3g} / {r[q + '_off']:.3g} | "
                     f"{r['exact_over_tol_on']:.3g} / {r['exact_over_tol_off']:.3g} | {r['pde_on']} / {r['pde_off']} | "
                     f"{r['outcome_before']} | {r['outcome_with_fix']} |")
    lines.append("")
    lines.append("† run with the futility count restarted after a Mode A entry (data/futility_restart/). The restart leaves the other arms unchanged.")
    E.write_text(os.path.join(a.out, "regimeA_with_fix.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(S)


if __name__ == "__main__":
    main()
