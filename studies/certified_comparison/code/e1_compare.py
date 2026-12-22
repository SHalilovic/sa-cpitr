#!/usr/bin/env python3
"""E1 comparison: the C3 run with grid certificates against the run with validated ones.

Reads data/e1_runs/<grid>/ and data/e1_runs/<validated>/ (log.csv,
summary.json, certify_calls.json; written by e1_validated_c3.py) and the
logged campaign run of the CPITR arm of C3, and writes

  results/e1_comparison_iterations.csv  one row per run and iteration
                                        (chi, eta_g, eta_J, rho, accepted,
                                        gate rounds, stall)
  results/e1_comparison_summary.json    per run: status, returned control,
                                        returned bound, iterations, accepted
                                        steps, certify() calls, seconds, the
                                        ratio validated/grid of eta_g over all
                                        calls, and the post-hoc truth at the
                                        returned control (exact anchored
                                        terminal test with the reference
                                        solver, 1 + p solves, and the
                                        distance to the reference optimum)
  figures/e1_validated_c3.pdf           (a) eta_g per certify() call, grid
                                        and validated; (b) chi_theta + eta_g
                                        per iteration against tol

Usage:  python e1_compare.py --grid grid --validated validated_20000
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

import common
import plot_style as ps
from plot_style import plt


def load_run(path):
    rows = list(csv.DictReader(open(os.path.join(path, "log.csv"))))
    S = json.load(open(os.path.join(path, "summary.json")))
    calls = json.load(open(os.path.join(path, "certify_calls.json"))) \
        if os.path.exists(os.path.join(path, "certify_calls.json")) else None
    return rows, S, calls


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--supp", default=None, help="root of the supplementary code")
    ap.add_argument("--grid", default="grid")
    ap.add_argument("--validated", default="validated_20000")
    A = ap.parse_args(argv)
    root = common.supp_root(A.supp)
    from solvers.cases import CF_1D, CINF
    X = common.exact_tools(root)
    ref = common.reference(root)
    case, _ = common.build_case(root, "case3", 0)
    c_ref = np.array(ref["case3"]["c_ref"], float)

    runs = {"campaign (GPU, logged)": os.path.join(root, "data", "campaign", "cpitr", common.RUN["case3"]),
            "grid (this machine)": os.path.join(common.DATA, "e1_runs", A.grid),
            "validated (this machine)": os.path.join(common.DATA, "e1_runs", A.validated)}
    it_rows, summ = [], {}
    for name, path in runs.items():
        rows, S, calls = load_run(path)
        for r in rows:
            it_rows.append(dict(run=name, k=int(r["k"]), chi=float(r["chi"]), eta_g=float(r["eta_g"]),
                                eta_J=float(r["eta_J"]), bound=float(r["chi"]) + float(r["eta_g"]),
                                pred=float(r["pred"]), rho=float(r["rho"]) if r["rho"] not in ("", "nan") else None,
                                accepted=int(float(r["accepted"])) == 1 and float(r["pred"]) > 0,
                                gate_rounds=int(float(r["gate_rounds"])), stall=int(float(r["stall"])) == 1,
                                Delta=float(r["Delta"])))
        c = np.array(S["c_final"], float)
        ex = X.c3_exact(case, c, CF_1D, CINF)
        d = dict(status=S["status"], c_final=c.tolist(), returned_bound=S["returned_bound"],
                 iters=S["iters"], accepts=S["accepts"], gate_stall_iters=S["gate_stall_iters"],
                 wall_seconds=S["wall_seconds"], offline_seconds=S["offline_seconds"],
                 truth_at_returned=dict(chi_a_exact=ex["chi"], eta_g_a_exact=ex["eta_g"],
                                        anchored_bound_exact=ex["bound"],
                                        truly_tol_critical=bool(ex["bound"] <= common.TOL),
                                        dist_to_c_ref=float(np.linalg.norm(c - c_ref)),
                                        solves_post_hoc=1 + case.p))
        if calls is not None:
            d["certify_calls"] = calls["n_calls"]
            d["certify_seconds"] = float(sum(q.get("seconds", 0.0) for q in calls["calls"]))
            kinds = {}
            for q in calls["calls"]:
                kinds[q.get("kind", "n/a")] = kinds.get(q.get("kind", "n/a"), 0) + 1
            d["certify_calls_by_kind"] = kinds
            if calls["mode"] == "validated":
                vc = [q for q in calls["calls"] if q.get("validated")]
                d["validated_calls"] = len(vc)
                d["validated_calls_computed"] = sum(1 for q in vc if not q.get("cached"))
                d["validated_seconds"] = float(sum(q["seconds"] for q in vc))
                ratio = [q["validated"]["eta_g"] / q["grid"]["eta_g"] for q in vc]
                ratio_J = [q["validated"]["eta_J"] / q["grid"]["eta_J"] for q in vc]
                qshare = [q["validated"]["quad_g"] / q["validated"]["eta_g"] for q in vc]
                d["eta_J_ratio_validated_over_grid"] = dict(min=float(np.min(ratio_J)), median=float(np.median(ratio_J)),
                                                            max=float(np.max(ratio_J)))
                d.update(cells=calls["cells"], eta_g_ratio_validated_over_grid=dict(
                    min=float(np.min(ratio)), median=float(np.median(ratio)), max=float(np.max(ratio))),
                         quadrature_share_of_validated_eta_g=dict(
                    min=float(np.min(qshare)), median=float(np.median(qshare)), max=float(np.max(qshare))))
        summ[name] = d
        print(name, json.dumps(d, indent=1, default=str)[:1500], flush=True)
    common.write_csv(os.path.join(common.RESULTS, "e1_comparison_iterations.csv"), it_rows)
    common.write_json(os.path.join(common.RESULTS, "e1_comparison_summary.json"), summ)

    # ---- figure -----------------------------------------------------------
    ps.setup()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    calls = [q for q in json.load(open(os.path.join(runs["validated (this machine)"], "certify_calls.json")))["calls"]
             if q.get("validated") and not q.get("cached")]
    i = np.arange(len(calls))
    a1.plot(i, [q["grid"]["eta_g"] for q in calls], color=ps.BLUE, marker="o", markersize=3, lw=1.2,
            label=r"grid $\eta_g$ (midpoint rule)")
    a1.plot(i, [q["validated"]["eta_g"] for q in calls], color=ps.ORANGE, marker="s", markersize=3, lw=1.2,
            label=r"validated $\eta_g$")
    a1.plot(i, [q["validated"]["quad_g"] for q in calls], color=ps.AQUA, ls="--", lw=1.0,
            label=r"  of which $|g_{mid}-g_\theta|$ term")
    a1.set_yscale("log")
    a1.set_xlabel("validated certify() evaluation (in run order)")
    a1.set_ylabel(r"$\eta_g$")
    a1.set_title("(a) gradient certificate per call", loc="left")
    a1.legend(loc="upper right", fontsize=6.5)
    for (name, col, mk, ls) in [("grid (this machine)", ps.BLUE, "o", "-"),
                                ("validated (this machine)", ps.ORANGE, "s", "-"),
                                ("campaign (GPU, logged)", ps.GREY, "^", ":")]:
        rr = [r for r in it_rows if r["run"] == name]
        a2.plot([r["k"] for r in rr], [r["bound"] / common.TOL for r in rr], color=col, marker=mk,
                markersize=4, ls=ls, lw=1.2, label=name)
    a2.axhline(1.0, color=ps.INK2, lw=0.9, ls="--")
    a2.set_yscale("log")
    from matplotlib.ticker import MaxNLocator
    a2.xaxis.set_major_locator(MaxNLocator(integer=True))
    a2.set_xlabel("iteration $k$")
    a2.set_ylabel(r"$(\chi_\theta+\eta_g)/\mathrm{tol}$ at the center")
    a2.set_title("(b) terminal quantity per iteration", loc="left")
    a2.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout(w_pad=1.0)
    ps.save(fig, os.path.join(common.FIGURES, "e1_validated_c3.pdf"))


if __name__ == "__main__":
    main()
