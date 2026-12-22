#!/usr/bin/env python3
"""E7: steps taken after the refinement budget of the gradient gate ran out.

The gradient gate of SA-CPITR / CPITR asks for eta_g <= tau_k at the
center.  If refinement cannot reach the demand within the budget (the log
flag `stall`), the run continues: it computes the step, and the step is
accepted or rejected by the certified ratio test.  The descent theorem of
the paper (accepted steps decrease the true objective by at least
eta_1 * pred_k) needs valid endpoint certificates only, not the gates, so it
applies to these steps as well; what is lost without the gates is the
progress guarantee of the convergence theorem.

This script lists, for every logged SA-CPITR and CPITR run of C1-C6, the
centers at which the gate stalled (a row of log.csv is a step only if a
trial step was computed there, pred_k > 0; the last row of a run and the
terminal-refinement rows carry no step) and joins them with the ground-truth
audit of the supplement (data/derived/checks/theory_audit.json): whether
the step taken from a stalled center was accepted, its certified ratio,
its true ratio and whether the true decrease met eta_1 * pred_k.

No solver or network is evaluated here; the inputs are the logs and the
audit file.  The frozen-surrogate arm has no gates and is not listed.

Outputs (new files only):
  results/e7_stalled_steps.csv    one row per center (case, arm, k)
  results/e7_summary.csv          one row per case and arm
  results/e7_summary.json         the totals quoted in App. F.5
"""
from __future__ import annotations

import argparse
import json
import os

import common
from common import CASES, LABEL

ETA1 = 0.1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--supp", default=None, help="root of the supplementary code")
    A = ap.parse_args(argv)
    root = common.supp_root(A.supp)
    audit = json.load(open(os.path.join(root, "data", "derived", "checks", "theory_audit.json")))
    aud = {(e["case"], e["arm"]): e for e in audit}

    per_center, per_run = [], []
    for key in CASES:
        for arm, aarm in [("sa_cpitr", "sa"), ("cpitr", "cpitr")]:
            log = common.log_csv(root, arm, key)
            S = common.summary(root, arm, key)
            e = aud[(key, aarm)]
            steps = {int(s["k"]): s for s in e["steps"]}
            gates = {int(g["k"]): g for g in e["gates"]}
            n_stall = n_steps = n_acc = n_step_stall = n_acc_stall = n_acc_stall_desc = 0
            min_rho_true_stall = None
            for row in log:
                k = int(row["k"])
                stall = int(float(row["stall"])) == 1
                # a row is a step only if a trial step was computed (pred > 0); the last
                # row of a run and terminal-refinement rows carry pred = 0 and no step
                is_step = float(row["pred"]) > 0
                acc = is_step and int(float(row["accepted"])) == 1
                st = steps.get(k)
                g = gates.get(k, {})
                rec = dict(case=LABEL[key], arm=arm, k=k, stall=stall, gate_rounds=int(float(row["gate_rounds"])),
                           eta_g=float(row["eta_g"]), gate_demand=g.get("demand"),
                           gate_transfer_necessary_condition=g.get("transfer_pass"),
                           step_computed=is_step, accepted=acc, pred=float(row["pred"]), rho_certified=float(row["rho"]),
                           rho_true=None if st is None else st["rho_true"],
                           true_descent_ge_eta1_pred=None if st is None else st["descent_ok"],
                           sa_event=row.get("sa_event", ""))
                per_center.append(rec)
                n_stall += stall
                n_steps += is_step
                n_acc += acc
                n_step_stall += is_step and stall
                if acc and stall:
                    n_acc_stall += 1
                    if st is not None:
                        n_acc_stall_desc += bool(st["descent_ok"])
                        r = st["rho_true"]
                        min_rho_true_stall = r if min_rho_true_stall is None else min(min_rho_true_stall, r)
            per_run.append(dict(case=LABEL[key], arm=arm, status=S["status"], centers=len(log),
                                gate_stalls=n_stall, steps_computed=n_steps, accepted_steps=n_acc,
                                steps_from_stalled_center=n_step_stall,
                                accepted_from_stalled_center=n_acc_stall,
                                of_which_true_descent_ok=n_acc_stall_desc,
                                min_rho_true_from_stalled=min_rho_true_stall,
                                all_accepted_true_descent_ok=e["C_descent_all"],
                                returned_point_truly_critical=e["F_true_critical"],
                                certified=S["status"].startswith("certified")))
    tot = dict(runs=len(per_run),
               runs_with_a_stall=sum(r["gate_stalls"] > 0 for r in per_run),
               centers=sum(r["centers"] for r in per_run),
               stalled_centers=sum(r["gate_stalls"] for r in per_run),
               steps_computed=sum(r["steps_computed"] for r in per_run),
               accepted_steps=sum(r["accepted_steps"] for r in per_run),
               steps_from_stalled_center=sum(r["steps_from_stalled_center"] for r in per_run),
               accepted_from_stalled_center=sum(r["accepted_from_stalled_center"] for r in per_run),
               of_which_true_descent_ok=sum(r["of_which_true_descent_ok"] for r in per_run),
               min_rho_true_from_stalled=min(r["min_rho_true_from_stalled"] for r in per_run
                                             if r["min_rho_true_from_stalled"] is not None),
               certified_runs_with_a_stall=sum(r["gate_stalls"] > 0 and r["certified"] for r in per_run),
               eta1=ETA1)
    for arm in ["sa_cpitr", "cpitr"]:
        sel = [r for r in per_run if r["arm"] == arm]
        tot[arm] = dict(stalled_centers=sum(r["gate_stalls"] for r in sel),
                        centers=sum(r["centers"] for r in sel),
                        accepted_steps=sum(r["accepted_steps"] for r in sel),
                        accepted_from_stalled_center=sum(r["accepted_from_stalled_center"] for r in sel),
                        of_which_true_descent_ok=sum(r["of_which_true_descent_ok"] for r in sel))
    for r in per_run:
        print(r)
    print(json.dumps(tot, indent=1))
    common.write_csv(os.path.join(common.RESULTS, "e7_stalled_steps.csv"), per_center)
    common.write_csv(os.path.join(common.RESULTS, "e7_summary.csv"), per_run)
    common.write_json(os.path.join(common.RESULTS, "e7_summary.json"), tot)


if __name__ == "__main__":
    main()
