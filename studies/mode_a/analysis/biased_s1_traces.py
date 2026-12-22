#!/usr/bin/env python3
"""Per-iteration traces and solve events of all runs of the biased-gradient fork (both arms).

  traces.csv        fixture, family, arm, k, radius, chi, eta_g, chi + eta_g, over tol,
                    rho, rho_raw, accepted, pred, mode of the row, event, solves so far,
                    rejection class (certificate / model), after the fork (k >= first entry)
  solve_events.csv  every PDE solve event (role, iteration, note, mesh level) per arm
  entries.csv       every Mode A entry record (iteration, trigger, chi_theta, eta_g_h,
                    ||g_a - g_theta|| / ||g_a||, applied)

    python s1_traces.py --runs <runs_modeA_regimeA> --out ../results
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import stress_load as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tr, ev, en = [], [], []
    for fx in L.fixtures(a.runs):
        fam = fx[0]
        for arm in ("on", "off"):
            d = L.load_arm(a.runs, fx, arm)
            if d is None:
                continue
            kf = d["F"][0]["k"] if d["F"] else None
            for r in d["rows"]:
                b = L.bound(r)
                tr.append(dict(fixture=fx, family=fam, arm=arm, k=int(r["k"]), Delta=L.f(r["Delta"]),
                               chi=L.f(r["chi"]), eta_g=L.f(r["eta_g"]), bound=b, bound_over_tol=b / d["tol"],
                               rho=L.f(r["rho"]), rho_raw=L.f(r["rho_raw"]), accepted=int(L.f(r["accepted"])),
                               pred=L.f(r["pred"]), sa_mode=r["sa_mode"], sa_event=r["sa_event"],
                               sa_anchored=r["sa_anchored"], sa_solves=int(L.f(r["sa_solves"])),
                               gate_rounds=r["gate_rounds"], rejection=L.rejection_class(r),
                               after_fork=bool(kf is not None and int(r["k"]) >= kf)))
            sa = d["S"].get("sa", {})
            for e in sa.get("solve_events", []):
                ev.append(dict(fixture=fx, arm=arm, role=e.get("role"), k=e.get("k"), note=e.get("note"),
                               level=e.get("level"), valid=e.get("valid")))
            for e in d["F"]:
                ga, gt = np.asarray(e["g_a"], float), np.asarray(e["g_theta"], float)
                en.append(dict(fixture=fx, arm=arm, index=e["index"], k=e["k"], trigger=e.get("trigger"),
                               applied=e.get("applied"), Delta=e["Delta"], chi_theta=e.get("chi_center"),
                               eta_g_center=e.get("eta_g_center"), eta_g_h=e["eta_g_h"],
                               rel_correction=float(np.linalg.norm(ga - gt) / np.linalg.norm(ga)),
                               solver_level=e.get("solver_level")))
    os.makedirs(a.out, exist_ok=True)
    L.write_csv(os.path.join(a.out, "traces.csv"), tr)
    L.write_csv(os.path.join(a.out, "solve_events.csv"), ev)
    L.write_csv(os.path.join(a.out, "entries.csv"), en)


if __name__ == "__main__":
    main()
