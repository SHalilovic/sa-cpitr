#!/usr/bin/env python3
"""Analysis of the Mode A stress runs (CPU; numpy, scipy, matplotlib).

For every fixture of <runs> (written by run_stress_gpu.sh):

  1. provenance: the runner's manifest.json is validated with
     tools/validate_manifest.py (status, exit code, declared results, input
     hashes unchanged); the driver's run_manifest.json gives versions, GPU,
     determinism flags and code hashes; the code hashes of the two arms must
     agree;
  2. fork check (arms on and off): the first fork records agree in all keys
     (iteration, radius, centre, gradients, eta_g^h, network hash, log hash,
     solves, anchors, solver level, RNG states), the log rows before the fork
     are identical (wall clock excluded), and the first differing row;
  3. regime realized (the computational contract of the README):
       A  largest relative change of the projected-gradient step,
          ||s(g_a) - s(g_theta)|| / ||s(g_a)|| with s(g) = P(c - g) - c on the
          run's feasible set, over the Mode A entries of arm on >= 0.2 (over
          all Mode A entries of the first fork it was at most 0.101, at the
          first entries at most 0.095); with no active constraint this is
          ||g_a - g_theta|| / ||g_a||;
       B  at the first entry chi_a + eta_g^h <= tol (anchored test passes) and
          chi_theta > tol/2 (the event layer chose R2, not R3);
       C  the first entry came through the lost race E1;
       D  the first entry came through the stalled collapse E3;
       F  the arm on replays the first fork's arms up to its Mode A entry;
  4. per arm: status, certified (stationarity test chi + eta_g <= tol), gap
     certified (C2: certified distance to the optimizer <= --gap_target, the
     campaign's stop for C2), iterations, accepted steps (all, from the
     fork), accepted Mode A steps, Mode A entries and their triggers, solve
     events by role, PDE solves, returned bound, and, post hoc and not used by
     any run, the exact anchored terminal test at the returned control
     (reference solver, exact integrals; C2 on the OOD design box when the run
     is out of distribution, C5 on the run's feasible set), objective and
     distance to the reference optimum;
  5. effect of Mode A: same certification (both certificates), same returned
     control, accepted
     steps of arm on taken in Mode A against arm off at the same iteration,
     and the rejected steps of arm on after the fork split into
     certificate-limited ones (raw decrease fine, certified ratio fails:
     noise_reject = 1) and model-limited ones (raw ratio below eta_1);
  6. audit of the corrected Mode A: at every row of arm on certified at a Mode A
     centre with the solver bound in force, the logged chi + eta_g against
     chi(g_a) + eta_g^h recomputed from the fork record (they must agree to
     rounding after the fix), and against the exact test at that centre;
  7. family F: the corrected arm on against the first fork's arms on (as
     submitted) and off (--first_fork).

Outputs (new files only) in --out: stress_runs.csv, stress_fixtures.csv,
stress_modeA_steps.csv, stress_centre_audit.csv, stress_family_F.csv,
stress_summary.json, stress_trajectories.pdf, stress_outcomes.pdf.

    python analyze_stress.py --runs ../runs_modeA_stress --supp $SACPITR_SUPP \\
        --first_fork ../../modeA_fork/runs_modeA_fork --out ../results_modeA_stress
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stress_common as sc  # noqa: E402

FAMILY = {"A": "biased surrogate gradient", "B": "criticality close to tol", "C": "entry through E1",
          "D": "entry through E3", "F": "first-fork fixture, corrected Mode A"}
F_MAP = {"F_std_c5_s1": "std_c5_s1", "F_std_c5_s3": "std_c5_s3", "F_bad_c4_s2": "bad_c4_s2"}
BIAS_THRESHOLD = 0.2
TOL_DEFAULT = 1e-4


def validate_runner_manifest(arm_dir, root):
    p = os.path.join(arm_dir, "manifest.json")
    if not os.path.exists(p):
        return dict(runner_manifest=False)
    M = json.load(open(p))
    out = dict(runner_manifest=True, runner_status=M.get("run", {}).get("status"),
               runner_exit=M.get("run", {}).get("exit_status"),
               runner_runtime_s=M.get("run", {}).get("runtime_seconds"),
               runner_checks_passed=all(c.get("passed") for c in M.get("checks", [])))
    v = os.path.join(HERE, "..", "tools", "validate_manifest.py")
    if root and os.path.exists(v):
        r = subprocess.run([sys.executable, v, p, "--root", root], capture_output=True, text=True)
        out["runner_manifest_valid"] = (r.returncode == 0)
        out["runner_manifest_validator"] = (r.stdout.strip() or r.stderr.strip())[:300]
    return out


def first_divergence(ra, rb):
    for i in range(max(len(ra), len(rb))):
        if i >= len(ra) or i >= len(rb):
            return i, ["(one arm stopped)"]
        a = {k: v for k, v in ra[i].items() if k != "t"}
        b = {k: v for k, v in rb[i].items() if k != "t"}
        if a != b:
            return i, sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    return None, []


def fork_check(on, off):
    Fa, Fb = on["F"], off["F"]
    if not Fa and not Fb:
        return dict(fork="no Mode A entry in either arm", k_fork=None)
    if not Fa or not Fb:
        return dict(fork="entry in one arm only", k_fork=(Fa or Fb)[0]["k"])
    bad = [k for k in sc.FORK_KEYS if Fa[0].get(k) != Fb[0].get(k)]
    kf = Fa[0]["k"]
    pre = all({k: v for k, v in x.items() if k != "t"} == {k: v for k, v in y.items() if k != "t"}
              for x, y in zip(on["rows"][:kf], off["rows"][:kf]))
    i_div, cols = first_divergence(on["rows"], off["rows"])
    return dict(fork="clean" if (not bad and pre) else "replay differs: " + ",".join(bad + ([] if pre else ["rows"])),
                k_fork=kf, first_divergent_row=i_div, divergent_columns=";".join(cols[:12]))


def arm_stats(d, k_fork, T, tol):
    S, rows, F = d["S"], d["rows"], d["F"]
    sa = S.get("sa", {})
    acc = [r for r in rows if sc.accepted_step(r)]
    key = sc.case_key(d["case"])
    og = S.get("optimality_gap") or {}
    gap_cert = S["status"] == "gap_target_reached"
    rec = dict(status=S["status"], certified=bool(S.get("terminal_certificate")),
               # C2 (convex, constant Hessian) can also stop by the certified distance to the
               # optimizer (--gap_target of the campaign); counted as a second certificate
               gap_certified=gap_cert,
               certified_distance=og.get("dist_to_optimizer") if gap_cert else None,
               iters=S.get("iters"),
               accepted=len(acc), accepted_from_fork=sum(1 for r in acc if k_fork is not None and int(r["k"]) >= k_fork),
               modeA_steps_accepted=sum(1 for r in acc if r.get("sa_mode") == "modeA"),
               modeA_entries=len([e for e in F if e.get("applied")]), entries_recorded=len(F),
               entry_triggers=";".join(f"k{e['k']}:{sc.trigger_of(e)}" for e in F),
               solve_events=sa.get("solves_spent"), R1=sa.get("solves_by_role", {}).get("R1"),
               R2=sa.get("solves_by_role", {}).get("R2"), R3=sa.get("solves_by_role", {}).get("R3"),
               pde_solves=(sa.get("n_state_solves") or 0) + (sa.get("n_tangent_solves") or 0),
               returned_bound=S.get("returned_bound"), returned_bound_over_tol=(S.get("returned_bound") or float("nan")) / tol,
               delta_recomputations=len(d.get("REC", [])),
               delta_recomputations_changed=sum(1 for x in d.get("REC", []) if float(x.get("shift", 0.0)) > 0.0),
               max_delta_shift=max([float(x.get("shift", 0.0)) for x in d.get("REC", [])], default=float("nan")))
    tr = sc.truth_at(T, key, S["c_final"], S)
    rec.update(exact_bound=tr["exact_bound"], exact_bound_over_tol=tr["exact_bound"] / tol,
               truly_tol_critical=bool(tr["exact_bound"] <= tol), J_solver=tr["J_solver"],
               J_rel_to_ref=(tr["J_solver"] / tr["J_ref"] - 1.0) if tr["J_ref"] > 1e-12 else float("nan"),
               dist_to_ref=tr["dist_to_ref"], returned_bound_minus_exact=(S.get("returned_bound") or float("nan")) - tr["exact_bound"])
    return rec


def centre_audit(fx, d, T, tol):
    out = []
    rows, p, key = d["rows"], d["p"], sc.case_key(d["case"])
    case = sc.make_case(T, key, d["S"])
    for e in d["F"]:
        if not e.get("applied"):
            continue
        ca, ga, eh = np.asarray(e["c_k"]), np.asarray(e["g_a"]), float(e["eta_g_h"])
        fresh = sc.chi_with(T, key, case, ca, ga) + eh
        exact = sc.truth_at(T, key, ca, d["S"])["exact_bound"]
        for i, r in enumerate(rows):
            if int(r["k"]) < e["k"]:
                continue
            cen = sc.centre_of_row(rows, i, p)
            if cen is None or not np.allclose(cen, ca, rtol=0, atol=1e-12):
                continue
            if abs(sc.f(r["eta_g"]) - eh) > 1e-12 * eh:
                continue
            lg = sc.bound(r)
            out.append(dict(fixture=fx, episode=e["index"], k_entry=e["k"], k=int(r["k"]),
                            after_refinement=int(r["k"]) > e["k"], bound_logged=lg, bound_fresh=fresh,
                            bound_exact=exact, logged_rel_to_fresh=lg / fresh - 1.0,
                            logged_rel_to_exact=lg / exact - 1.0, decided_terminal_test=bool(lg <= tol)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--supp", default=os.environ.get("SACPITR_SUPP"))
    ap.add_argument("--first_fork", default=None, help="runs_modeA_fork of the first fork (family F)")
    ap.add_argument("--root", default=None, help="project root of the runner manifests (default: two levels above --runs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_figures", action="store_true")
    A = ap.parse_args(argv)
    if os.path.exists(A.out) and os.listdir(A.out):
        sys.exit(f"{A.out} exists and is not empty; choose another --out")
    os.makedirs(A.out, exist_ok=True)
    root = A.root or os.path.abspath(os.path.join(A.runs, "..", ".."))
    T = sc.truth_tools(os.path.abspath(A.supp))
    sys.path.insert(0, HERE)
    from stress_driver import FIXTURES

    runs_out, fx_out, steps_out, audit_out, f_out, summary = [], [], [], [], [], {}
    for fx in sorted(os.listdir(A.runs)):
        fdir = os.path.join(A.runs, fx)
        if not os.path.isdir(fdir) or fx not in FIXTURES:
            continue
        fam = FIXTURES[fx]["family"]
        arms = {}
        for arm in ("on", "off", "stale"):
            ad = os.path.join(fdir, arm)
            if os.path.isdir(ad):
                d = sc.load_arm(ad)
                if d is not None and d["S"] is not None:
                    d["runner"] = validate_runner_manifest(ad, root)
                    arms[arm] = d
        if "on" not in arms:
            continue
        on = arms["on"]
        tol = float(on["S"].get("constants", {}).get("tol", TOL_DEFAULT))
        fk = fork_check(on, arms["off"]) if "off" in arms else dict(fork="arm off missing", k_fork=(on["F"][0]["k"] if on["F"] else None))
        kf = fk.get("k_fork")
        hashes = [a.get("manifests", {}).get("run/run_manifest.json", {}).get("code_sha256") for a in arms.values()]
        same_code = all(h == hashes[0] for h in hashes) if hashes and hashes[0] is not None else None

        # regime realized
        rel_corr = [float(np.linalg.norm(np.subtract(e["g_a"], e["g_theta"])) / max(np.linalg.norm(e["g_a"]), 1e-300))
                    for e in on["F"] if e.get("applied")]
        cos = [float(np.dot(e["g_a"], e["g_theta"]) / max(np.linalg.norm(e["g_a"]) * np.linalg.norm(e["g_theta"]), 1e-300))
               for e in on["F"] if e.get("applied")]
        first = on["F"][0] if on["F"] else None
        key = sc.case_key(on["case"])
        case = sc.make_case(T, key, on["S"])
        rel_step = []
        for e in on["F"]:
            if e.get("applied"):
                sa_ = sc.projected_step(T, key, case, e["c_k"], e["g_a"])
                st_ = sc.projected_step(T, key, case, e["c_k"], e["g_theta"])
                rel_step.append(float(np.linalg.norm(sa_ - st_) / max(np.linalg.norm(sa_), 1e-300)))
        chi_a = eta_h = None
        if first is not None:
            chi_a = sc.chi_with(T, key, case, first["c_k"], first["g_a"])
            eta_h = float(first["eta_g_h"])
        if fam == "A":
            realized = bool(rel_step) and max(rel_step) >= BIAS_THRESHOLD
        elif fam == "B":
            realized = first is not None and chi_a + eta_h <= tol and float(first.get("chi_center", float("nan"))) > 0.5 * tol
        elif fam == "C":
            realized = first is not None and sc.trigger_of(first).startswith("E1")
        elif fam == "D":
            realized = first is not None and sc.trigger_of(first).startswith("E3")
        else:
            realized = None
        rec_fx = dict(fixture=fx, family=fam, regime=FAMILY[fam], tol=tol, regime_realized=realized,
                      first_entry_k=first["k"] if first else None,
                      first_entry_trigger=sc.trigger_of(first) if first else None,
                      all_entry_triggers=";".join(sc.trigger_of(e) for e in on["F"]),
                      max_rel_correction=max(rel_corr) if rel_corr else None,
                      max_rel_projected_step_change=max(rel_step) if rel_step else None,
                      min_cos_g_a_g_theta=min(cos) if cos else None,
                      chi_theta_at_first_entry=first.get("chi_center") if first else None,
                      chi_a_at_first_entry=chi_a, eta_g_h_at_first_entry=eta_h,
                      anchored_bound_at_first_entry=(chi_a + eta_h) if first else None,
                      same_code_hashes_across_arms=same_code, **fk)

        stats = {}
        for arm, d in arms.items():
            st = arm_stats(d, kf, T, tol)
            st.update(fixture=fx, family=fam, arm=arm, **d["runner"])
            rm = d.get("manifests", {}).get("run/run_manifest.json", {})
            st.update(gpu=rm.get("gpu"), torch=rm.get("torch"), wall_seconds=rm.get("wall_seconds"))
            stats[arm] = st
            runs_out.append(st)
        if "off" in stats:
            con = np.asarray(on["S"]["c_final"])
            coff = np.asarray(arms["off"]["S"]["c_final"])
            rec_fx.update(same_certification=(stats["on"]["certified"], stats["on"]["gap_certified"])
                          == (stats["off"]["certified"], stats["off"]["gap_certified"]),
                          certified_on=stats["on"]["certified"], certified_off=stats["off"]["certified"],
                          gap_certified_on=stats["on"]["gap_certified"], gap_certified_off=stats["off"]["gap_certified"],
                          dist_to_ref_on=stats["on"]["dist_to_ref"], dist_to_ref_off=stats["off"]["dist_to_ref"],
                          same_returned_control=bool(np.max(np.abs(con - coff)) == 0),
                          control_distance=float(np.linalg.norm(con - coff)),
                          exact_bound_on=stats["on"]["exact_bound"], exact_bound_off=stats["off"]["exact_bound"],
                          J_on_over_off=stats["on"]["J_solver"] / stats["off"]["J_solver"] if stats["off"]["J_solver"] else float("nan"),
                          pde_on=stats["on"]["pde_solves"], pde_off=stats["off"]["pde_solves"],
                          R2_on=stats["on"]["R2"], R2_off=stats["off"]["R2"],
                          status_on=stats["on"]["status"], status_off=stats["off"]["status"])
            rej = [r for r in on["rows"] if kf is not None and int(r["k"]) >= kf and sc.f(r["pred"]) > 0
                   and int(sc.f(r["accepted"])) == 0]
            rec_fx.update(on_rejected_after_fork=len(rej),
                          on_rejected_certificate_limited=sum(1 for r in rej if str(r.get("noise_reject")) in ("1", "True")),
                          on_rejected_model_limited=sum(1 for r in rej if sc.f(r.get("rho_raw")) < 0.1))
            off_by_k = {int(r["k"]): r for r in arms["off"]["rows"]}
            for r in on["rows"]:
                if sc.accepted_step(r) and r.get("sa_mode") == "modeA":
                    o = off_by_k.get(int(r["k"]))
                    steps_out.append(dict(fixture=fx, k=int(r["k"]), rho_on=sc.f(r["rho"]),
                                          off_accepted=bool(o is not None and sc.accepted_step(o)),
                                          rho_off=sc.f(o["rho"]) if o else float("nan")))
        fx_out.append(rec_fx)
        audit = centre_audit(fx, on, T, tol)
        audit_out += audit
        rec_fx["centre_rows"] = len(audit)
        rec_fx["centre_max_abs_rel_dev"] = max((abs(a["logged_rel_to_fresh"]) for a in audit), default=None)

        if fam == "F" and A.first_fork and fx in F_MAP:
            for old_arm in ("on", "off"):
                od = os.path.join(A.first_fork, F_MAP[fx], old_arm)
                if os.path.isdir(od):
                    o = sc.load_arm(od)
                    i_div, cols = first_divergence(on["rows"], o["rows"])
                    tro = sc.truth_at(T, sc.case_key(o["case"]), o["S"]["c_final"], o["S"])
                    f_out.append(dict(fixture=fx, first_fork_fixture=F_MAP[fx], first_fork_arm=old_arm,
                                      first_differing_row=i_div, differing_columns=";".join(cols[:10]),
                                      status_new_on=on["S"]["status"], status_old=o["S"]["status"],
                                      returned_bound_new_on=on["S"]["returned_bound"], returned_bound_old=o["S"]["returned_bound"],
                                      exact_new_on=stats["on"]["exact_bound"], exact_old=tro["exact_bound"],
                                      same_returned_control=bool(np.max(np.abs(np.asarray(on["S"]["c_final"]) - np.asarray(o["S"]["c_final"]))) == 0)))
        if fam == "F":
            olds = [r for r in f_out if r["fixture"] == fx]
            # realized: the corrected arm replays the first fork's arm off up to its first Mode A entry
            off_rows = [r for r in olds if r["first_fork_arm"] == "off"]
            k_new = on["F"][0]["k"] if on["F"] else None
            realized = (bool(off_rows) and k_new is not None and off_rows[0]["first_differing_row"] is not None
                        and int(off_rows[0]["first_differing_row"]) >= int(k_new))
            rec_fx["regime_realized"] = realized
        summary[fx] = rec_fx
        print(f"{fx:22s} {fam} realized={realized} fork={fk.get('fork')} first={rec_fx['first_entry_trigger']} "
              f"cert on/off={rec_fx.get('certified_on')}/{rec_fx.get('certified_off')} "
              f"pde {rec_fx.get('pde_on')}/{rec_fx.get('pde_off')}", flush=True)

    sc.write_csv(os.path.join(A.out, "stress_runs.csv"), runs_out)
    sc.write_csv(os.path.join(A.out, "stress_fixtures.csv"), fx_out)
    sc.write_csv(os.path.join(A.out, "stress_modeA_steps.csv"), steps_out)
    sc.write_csv(os.path.join(A.out, "stress_centre_audit.csv"), audit_out)
    sc.write_csv(os.path.join(A.out, "stress_family_F.csv"), f_out)
    fams = {}
    for r in fx_out:
        g = fams.setdefault(r["family"], dict(fixtures=0, realized=0, certification_differs=0, control_differs=0))
        g["fixtures"] += 1
        g["realized"] += int(bool(r["regime_realized"]))
        g["certification_differs"] += int(r.get("same_certification") is False)
        g["control_differs"] += int(r.get("same_returned_control") is False)
    sc.write_json(os.path.join(A.out, "stress_summary.json"),
                  dict(by_family=fams, fixtures=summary,
                       centre_audit_max_abs_rel_dev=max((abs(a["logged_rel_to_fresh"]) for a in audit_out), default=None),
                       bias_threshold=BIAS_THRESHOLD))
    print(json.dumps(fams, indent=1))
    if not A.no_figures:
        import stress_figures
        stress_figures.make(A.runs, fx_out, runs_out, A.out)


if __name__ == "__main__":
    main()
