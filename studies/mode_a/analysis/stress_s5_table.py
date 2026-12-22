#!/usr/bin/env python3
"""Markdown table of the stress fork (one row per fixture) from mechanisms.csv.

    python s5_table.py --results ../results --out ../results/stress_table.md
"""
from __future__ import annotations

import argparse
import os

import stress_load as L

STOP = {"certified_critical_anchored": "certified (anchored)", "gap_target_reached": "gap target",
        "max_iters": "cap", "value_dead_zone": "value dead zone", "certification_futile": "futile",
        "radius_collapse_stalled": "radius collapse"}
TRIG = {"budget-first (futility)": "futility", "budget-first (value dead zone)": "dead zone",
        "E1 lost race": "E1", "E3 stalled collapse": "E3"}


def cert(r, arm):
    c = []
    if r.get(f"certified_{arm}") == "True":
        c.append("stat.")
    if r.get(f"gap_certified_{arm}") == "True":
        c.append("gap")
    return "+".join(c) if c else "no"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    rows = L.read_csv(os.path.join(a.results, "mechanisms.csv"))
    lines = ["| fixture | tol | entry | regime | certified on / off | stop on / off | PDE solves on / off "
             "| exact bound / tol at return, on / off | Mode A steps tried / accepted | outcome |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["family"] == "F":
            continue
        entry = f"k={r['first_entry_k']}, {TRIG.get(r['first_entry_trigger'], r['first_entry_trigger'])}" \
            if r["first_entry_k"] else "none"
        lines.append("| " + " | ".join([
            r["fixture"], f"{float(r['tol']):.3g}", entry,
            {"True": "yes", "False": "no"}.get(r["regime_realized"], r["regime_realized"]),
            f"{cert(r, 'on')} / {cert(r, 'off')}",
            f"{STOP.get(r['status_on'], r['status_on'])} / {STOP.get(r['status_off'], r['status_off'])}",
            f"{r['pde_solves_on']} / {r['pde_solves_off']}",
            f"{float(r['exact_over_tol_on']):.3g} / {float(r['exact_over_tol_off']):.3g}",
            f"{r['modeA_steps_tried_on']} / {r['modeA_steps_accepted_on']}",
            r["outcome"]]) + " |")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
