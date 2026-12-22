#!/usr/bin/env python3
"""Calibration jobs of the p-sweep: certificates of the offline-trained network at c0 for
each capacity, and the capacity rule (psweep_jobs.select_capacity) applied to them.

Per job: eta_g and eta_J at c0 (summary eta_g_final, eta_J_final: no iteration was run), the ratios
to the p = 4 reference (median over seeds 0-2), eta_g after the four refinement rounds of the
terminal probe, the true and the certified state error at c0 (validation block: RMS error of
the network state against the exact state on the certificate grid, and the state majorant mu0),
offline training time, seconds per epoch, measured GPU peak, number of parameters.

Outputs (new files in --out): b2_calibration.csv, b2_selection.json.

    python b2_calibration.py --runs ../data/runs --pkg .. --out <new folder>
"""
import argparse
import csv
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    for n in ("b2_calibration.csv", "b2_selection.json"):
        if os.path.exists(os.path.join(A.out, n)):
            sys.exit(f"{n} exists")
    sys.path.insert(0, os.path.join(A.pkg, "code"))
    import psweep_jobs as PJ
    cal, rows = {}, []
    for j in PJ.cal_jobs():
        d = os.path.join(A.runs, j["id"])
        S = json.load(open(os.path.join(d, "run", PJ.CASE_DIR, "summary.json")))
        rm = json.load(open(os.path.join(d, "run", "run_manifest.json")))
        assert S["iters"] == 0 and S["args"]["width"] == j["width"] and S["args"]["n_col"] == j["n_col"]
        cal[j["id"]] = S
        v = S.get("validation") or {}
        rows.append(dict(job=j["id"], p=j["p"], seed=j["seed"], width=j["width"], n_col=j["n_col"],
                         offline_epochs=j["offline_epochs"], n_parameters=S["n_parameters"],
                         eta_g_c0=S["eta_g_final"], eta_J_c0=S["eta_J_final"], chi_theta_c0=S["chi_final"],
                         eta_g_after_4_rounds=S.get("eta_g_probe"),
                         true_state_error_c0=v.get("true_state_L2Q"), certified_state_error_c0=v.get("certified_state_L2Q"),
                         state_effectivity_c0=v.get("effectivity"),
                         offline_h=S["offline_seconds"] / 3600, seconds_per_epoch=S["offline_seconds"] / j["offline_epochs"],
                         gpu_peak_reserved_gb=rm["gpu_memory_peak"]["max_reserved_gb"]))
    sel = PJ.select_capacity(cal)
    g_ref, j_ref = sel["reference"]["eta_g"], sel["reference"]["eta_J"]
    for r in rows:
        r["eta_g_over_ref"] = r["eta_g_c0"] / g_ref
        r["eta_J_over_ref"] = r["eta_J_c0"] / j_ref
    keys = list(rows[0])
    with open(os.path.join(A.out, "b2_calibration.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    json.dump(sel, open(os.path.join(A.out, "b2_selection.json"), "w"), indent=1)
    print(f"reference p=4: eta_g {g_ref:.3e}  eta_J {j_ref:.3e}")
    print(f"{'job':32s} {'eta_g':>10s} {'xref':>6s} {'eta_J':>10s} {'xref':>6s} {'probe':>10s} {'state err':>10s} "
          f"{'cert':>10s} {'off h':>6s} {'s/ep':>6s} {'GB':>5s}")
    for r in rows:
        print(f"{r['job']:32s} {r['eta_g_c0']:10.3e} {r['eta_g_over_ref']:6.2f} {r['eta_J_c0']:10.3e} {r['eta_J_over_ref']:6.2f} "
              f"{r['eta_g_after_4_rounds']:10.3e} {r['true_state_error_c0']:10.3e} {r['certified_state_error_c0']:10.3e} "
              f"{r['offline_h']:6.2f} {r['seconds_per_epoch']:6.3f} {r['gpu_peak_reserved_gb']:5.2f}")
    for p in ("8", "16"):
        c = sel["chosen"][p]
        print(f"rule, p={p}: {c['job']}  r={c['r']:.2f}  target reached {c['target_reached']}")


if __name__ == "__main__":
    main()
