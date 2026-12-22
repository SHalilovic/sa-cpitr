#!/usr/bin/env python3
"""Markdown table of the biased-gradient fork (one row per fixture) from mechanisms.csv.

    python s5_table.py --results ../results --out ../results/regimeA_table.md
"""
from __future__ import annotations

import argparse
import os

import stress_load as L

STOP = {"certified_critical_anchored": "certified (R3)", "certified_critical": "certified",
        "max_iters": "cap", "certification_futile": "futile", "value_dead_zone": "dead zone",
        "radius_collapse_stalled": "radius collapse"}
TRIG = {"budget-first (futility)": "futility", "E1 lost race": "E1", "budget-first (value dead zone)": "dead zone"}


def fmt(x, nd=3):
    return f"{x:.{nd}g}" if x == x else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    rows = sorted(L.read_csv(os.path.join(a.results, "mechanisms.csv")),
                  key=lambda r: (r["family"] != "S", r["case"], int(r["seed"])))
    lines = ["| fixture | regime | first entry | bias at entry, parallel / perpendicular | Mode A steps tried / accepted "
             "| steps accepted after entry, on / off | stop on / off | PDE solves on / off "
             "| returned control on / off | exact bound / tol on / off | outcome |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ent = f"k={r['first_entry_k']}, {TRIG.get(r['first_entry_trigger'], r['first_entry_trigger'])}" \
            if r["first_entry_k"] else "none"
        bias = f"{L.f(r['bias_parallel']):+.2f} / {L.f(r['bias_perpendicular']):.2f}" if r["first_entry_k"] else "-"
        if r["case"] == "C4":
            ret = f"J/J*−1 {fmt(L.f(r['J_rel_on']))} / {fmt(L.f(r['J_rel_off']))}"
        else:
            ret = f"dist {fmt(L.f(r['dist_on']), 2)} / {fmt(L.f(r['dist_off']), 2)}"
        stop_on = STOP.get(r["status_on"], r["status_on"]) + (" (at E1)" if r["stop_in_E1_iteration_on"] == "True" else "")
        stop_off = STOP.get(r["status_off"], r["status_off"])
        lines.append("| " + " | ".join([
            r["fixture"], {"True": "yes", "False": "no"}[r["regime_realized"]], ent, bias,
            f"{r['modeA_tried']} / {r['modeA_accepted']}",
            f"{r['steps_accepted_on']} / {r['steps_accepted_off']}", f"{stop_on} / {stop_off}",
            f"{r['pde_on']} / {r['pde_off']}", ret,
            f"{fmt(L.f(r['exact_over_tol_on']))} / {fmt(L.f(r['exact_over_tol_off']))}", r["outcome"]]) + " |")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
