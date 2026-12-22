#!/usr/bin/env python3
"""Analysis of the futility-count fix reruns (CPU; numpy, scipy, matplotlib).

For every rerun (one fixture and arm of an earlier fork, run with the fix):

  1. provenance: runner manifest validated (tools/validate_manifest.py --root), runner
     status, e1fix_manifest.json (the loop came from the patched file, hashes), and the
     supplement code hashes equal to those of the earlier run;
  2. replay: the rerun against the earlier run of the same arm, log rows without the wall
     clock and fork records in the keys of stress_common.FORK_KEYS.  An arm predicted to
     change (predict_affected.py) must agree up to the iteration of the first Mode A entry
     after which the futility test fired, and the record of that entry must agree; a
     control must agree everywhere (labels 'mode' and 'sa_mode' excepted at E1 rows when
     so predicted; there the rows_hash of later records changes with the labels and is
     not compared);
  3. outcome, earlier and rerun: status, iterations, Mode A entries and triggers, Mode A
     steps tried and accepted, accepted steps, solve events by role, PDE solves, returned
     bound, and post hoc the exact terminal test at the returned control (reference
     solver, exact integrals), J / J* - 1 and the distance to the reference optimum;
  4. fork comparison of each affected fixture with the fix: arm on and arm off, each the
     rerun if the arm was rerun and the earlier run otherwise (an arm that was not rerun is
     unchanged by the fix, predict_affected.py), against the same comparison before the
     fix.  Rule of the biased-gradient analysis: C2 by the distance to the optimum, C4 and
     C5 by J / J* - 1, better or worse when the relative difference exceeds 5% and the
     exact test does not move the other way by more than 5%.

Outputs (new files) in --out: e1fix_validation.csv, e1fix_replay.csv, e1fix_outcomes.csv,
e1fix_fixtures.csv, e1fix_summary.json, e1fix_table.md and, unless --no_figures, the
figures of e1fix_figures.py.

    python analyze_e1fix.py --new ../runs_modeA_e1fix --regimeA_runs <runs_modeA_regimeA> \\
        --stress_runs <runs_modeA_stress> --fork_runs <runs_modeA_fork> --supp $SACPITR_SUPP --out ../results_modeA_e1fix
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import predict_affected as PA  # noqa: E402
import stress_common as sc  # noqa: E402

LABELS = ("mode", "sa_mode")
FORK1 = {"fork1_bad_c5_s1": "bad_c5_s1"}


def strip(r, drop=("t",)):
    return {k: v for k, v in r.items() if k not in drop}


def first_diff(ra, rb, drop=("t",)):
    for i in range(max(len(ra), len(rb))):
        if i >= len(ra) or i >= len(rb):
            return i, ["(one run stopped)"]
        a, b = strip(ra[i], drop), strip(rb[i], drop)
        if a != b:
            return i, sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    return None, []


def same_record(a, b, skip=()):
    keys = [k for k in sc.FORK_KEYS if k in a and k in b and k not in skip]
    bad = [k for k in keys if a.get(k) != b.get(k)]
    return not bad, keys, bad


def validate_runner(arm_dir, root):
    p = os.path.join(arm_dir, "manifest.json")
    if not os.path.exists(p):
        return dict(runner_manifest=False)
    M = json.load(open(p))
    out = dict(runner_manifest=True, runner_status=M.get("run", {}).get("status"),
               runner_exit=M.get("run", {}).get("exit_status"),
               runner_runtime_h=(M.get("run", {}).get("runtime_seconds") or 0) / 3600,
               runner_checks_passed=all(c.get("passed") for c in M.get("checks", [])))
    v = os.path.join(HERE, "..", "tools", "validate_manifest.py")
    r = subprocess.run([sys.executable, v, p, "--root", root], capture_output=True, text=True)
    out["runner_manifest_valid"] = r.returncode == 0
    out["runner_manifest_validator"] = (r.stdout.strip() or r.stderr.strip())[:300]
    return out


def step_attempted(r):
    return sc.f(r["pred"]) > 0


def modeA_step_flags(d):
    """Per row: was the step computed with the Mode A model?  Same rule as the
    biased-gradient analysis (stress_load.modeA_step_flags): Mode A is active from the
    entry iteration (futility, E1, E3) or the next one (value dead zone) until and
    including the next accepted step; the row labels are not used."""
    start = {}
    for e in d["F"]:
        if not e.get("applied", True):
            continue
        k0 = int(e["k"]) + (1 if "dead zone" in sc.trigger_of(e) else 0)
        start[k0] = True
    flags, active = [], False
    for r in d["rows"]:
        k = int(r["k"])
        if start.get(k):
            active = True
        flags.append(active and step_attempted(r))
        if active and sc.accepted_step(r):
            active = False
    return flags


def outcome(d, T, tol):
    S, rows = d["S"], d["rows"]
    sa = S.get("sa", {}) or {}
    fl = modeA_step_flags(d)
    acc = [r for r in rows if sc.accepted_step(r)]
    key = sc.case_key(d["case"])
    tr = sc.truth_at(T, key, S["c_final"], S)
    J_rel = (tr["J_solver"] / tr["J_ref"] - 1.0) if tr["J_ref"] > 1e-12 else float("nan")
    return dict(status=S["status"], iters=S.get("iters"), rows=len(rows), accepted=len(acc),
                modeA_entries=sum(1 for e in d["F"] if e.get("applied", True)),
                entries=";".join(f"k{e['k']}:{sc.trigger_of(e)}{'' if e.get('applied', True) else ' (suppressed)'}"
                                 for e in d["F"]),
                modeA_steps_tried=sum(fl), modeA_steps_accepted=sum(1 for f_, r in zip(fl, rows) if f_ and sc.accepted_step(r)),
                solve_events=sa.get("solves_spent"), R1=sa.get("solves_by_role", {}).get("R1"),
                R2=sa.get("solves_by_role", {}).get("R2"), R3=sa.get("solves_by_role", {}).get("R3"),
                pde_solves=(sa.get("n_state_solves") or 0) + (sa.get("n_tangent_solves") or 0),
                certified=bool(S.get("terminal_certificate")), returned_bound=S.get("returned_bound"),
                returned_bound_over_tol=(S.get("returned_bound") or float("nan")) / tol,
                exact_bound=tr["exact_bound"], exact_bound_over_tol=tr["exact_bound"] / tol,
                truly_tol_critical=bool(tr["exact_bound"] <= tol), J_solver=tr["J_solver"], J_rel_to_ref=J_rel,
                dist_to_ref=tr["dist_to_ref"], c_final=list(map(float, S["c_final"])))


def compare(case_key, on, off):
    if np.max(np.abs(np.subtract(on["c_final"], off["c_final"]))) == 0:
        return "same control"
    key = "dist_to_ref" if case_key == "case2" else "J_rel_to_ref"
    a, b = on[key], off[key]
    ea, eb = on["exact_bound"], off["exact_bound"]
    rel = (a - b) / max(abs(b), 1e-300)
    erel = (ea - eb) / max(abs(eb), 1e-300)
    if rel < -0.05 and erel < 0.05:
        return "on better"
    if rel > 0.05 and erel > -0.05:
        return "on worse"
    return "mixed"


def old_dir(base, fx, arm, A):
    if fx in FORK1:
        return os.path.join(A.fork_runs, FORK1[fx], arm)
    return os.path.join(A.regimeA_runs if base == "regimeA" else A.stress_runs, fx, arm)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", required=True, help="runs_modeA_e1fix")
    ap.add_argument("--regimeA_runs", required=True)
    ap.add_argument("--stress_runs", required=True)
    ap.add_argument("--fork_runs", required=True)
    ap.add_argument("--supp", default=os.environ.get("SACPITR_SUPP"))
    ap.add_argument("--root", default=None, help="project root of the runner manifests (default: two levels above --new)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_figures", action="store_true")
    A = ap.parse_args(argv)
    if os.path.exists(A.out) and os.listdir(A.out):
        sys.exit(f"{A.out} exists and is not empty; choose another --out")
    os.makedirs(A.out, exist_ok=True)
    root = os.path.abspath(A.root or os.path.join(A.new, "..", ".."))
    T = sc.truth_tools(os.path.abspath(A.supp))

    val, rep, outc, cache = [], [], [], {}
    for fx in sorted(os.listdir(A.new)):
        for arm in ("on", "off"):
            nd = os.path.join(A.new, fx, arm)
            if not os.path.isdir(nd):
                continue
            dn = sc.load_arm(nd)
            em_p = os.path.join(nd, "run", "e1fix_manifest.json")
            if dn is None or dn["S"] is None or not os.path.exists(em_p):
                val.append(dict(fixture=fx, arm=arm, complete=False))
                continue
            em = json.load(open(em_p))
            base = em["base_driver"]
            do = sc.load_arm(old_dir(base, fx, arm, A))
            tol = float(dn["S"].get("constants", {}).get("tol", 1e-4))
            # 1. provenance
            v = dict(fixture=fx, arm=arm, base=base, complete=True, **validate_runner(nd, root),
                     loop_from_patched_file=em.get("loaded_ok"), patched_sha256=em.get("patched_sha256"),
                     original_sha256=em.get("original_sha256"))
            hn = dn.get("manifests", {}).get("run/run_manifest.json", {}).get("code_sha256", {})
            ho = (do.get("manifests", {}).get("run/run_manifest.json", {}) or {}).get("code_sha256", {})
            sup = sorted(k for k in hn if k.startswith("supplement/"))
            v["supplement_hashes_equal_earlier"] = (all(hn.get(k) == ho.get(k) for k in sup) if ho else None)
            rm = dn.get("manifests", {}).get("run/run_manifest.json", {})
            v.update(gpu=rm.get("gpu"), torch=rm.get("torch"), threads=rm.get("threads"))
            val.append(v)
            # 2. replay
            E, Fk, eff, hit, pred = PA.predict(do)
            i_all, c_all = first_diff(do["rows"], dn["rows"])
            i_lab, c_lab = first_diff(do["rows"], dn["rows"], drop=("t",) + LABELS)
            rec = dict(fixture=fx, arm=arm, base=base, prediction=pred, rows_earlier=len(do["rows"]),
                       rows_rerun=len(dn["rows"]), first_differing_row=i_all, differing_columns=";".join(c_all[:12]),
                       first_differing_row_without_labels=i_lab, differing_columns_without_labels=";".join(c_lab[:12]),
                       entries_earlier=";".join(f"k{e['k']}:{e['branch']}" for e in E),
                       entries_rerun=";".join(f"k{e['k']}:{sc.trigger_of(e)}" for e in dn["F"]))
            if pred == "may change":
                k_eff = min(e["k"] for e, _ in hit)
                prev = [(a, b) for a, b in zip(do["F"], dn["F"]) if int(a["k"]) <= k_eff]
                n_prev_old = sum(1 for e in do["F"] if int(e["k"]) < k_eff) + 1   # up to the effective entry
                okrec = len(prev) >= n_prev_old and all(same_record(a, b)[0] for a, b in prev[:n_prev_old])
                okrows = i_all is None or i_all >= k_eff
                rec.update(k_first_changed_entry=k_eff, records_up_to_it_identical=okrec, rows_before_it_identical=okrows,
                           replay_ok=bool(okrec and okrows))
            elif pred == "identical":
                okrec = len(do["F"]) == len(dn["F"]) and all(same_record(a, b)[0] for a, b in zip(do["F"], dn["F"]))
                rec.update(records_identical=okrec, replay_ok=bool(okrec and i_all is None))
            else:
                k_e1 = {int(e["k"]) for e in E if e["branch"] == "E1"}
                lab_rows = [i for i, (a, b) in enumerate(zip(do["rows"], dn["rows"]))
                            if strip(a) != strip(b)]
                lab_ok = all(int(do["rows"][i]["k"]) in k_e1 and dn["rows"][i]["sa_mode"] == "modeA" for i in lab_rows)
                okrec = len(do["F"]) == len(dn["F"]) and all(same_record(a, b, skip=("rows_hash",))[0]
                                                             for a, b in zip(do["F"], dn["F"]))
                rec.update(label_rows=";".join(str(i) for i in lab_rows), labels_only_at_E1_rows=lab_ok,
                           records_identical_except_rows_hash=okrec, replay_ok=bool(i_lab is None and lab_ok and okrec))
            rep.append(rec)
            # 3. outcomes
            on_ = outcome(dn, T, tol)
            oo_ = outcome(do, T, tol)
            cache[(fx, arm)] = dict(new=on_, old=oo_, base=base, case=sc.case_key(dn["case"]), tol=tol, pred=pred,
                                    dn=dn, do=do)
            row = dict(fixture=fx, arm=arm, prediction=pred)
            for k_, v_ in oo_.items():
                if k_ != "c_final":
                    row[f"{k_}_earlier"] = v_
            for k_, v_ in on_.items():
                if k_ != "c_final":
                    row[f"{k_}_rerun"] = v_
            row["control_distance_rerun_earlier"] = float(np.linalg.norm(np.subtract(on_["c_final"], oo_["c_final"])))
            outc.append(row)
            print(f"{fx:22s} {arm:4s} {pred:12.12s} replay_ok={rec.get('replay_ok')} "
                  f"{oo_['status']} -> {on_['status']}  iters {oo_['iters']} -> {on_['iters']}  "
                  f"exact/tol {oo_['exact_bound_over_tol']:.3g} -> {on_['exact_bound_over_tol']:.3g}", flush=True)

    # 4. fork comparison of the affected fixtures
    fxs = []
    for fx in sorted({k[0] for k, c in cache.items() if c["pred"] == "may change"}):
        arms_new, arms_old = {}, {}
        for arm in ("on", "off"):
            c = cache.get((fx, arm))
            if c is not None:
                arms_new[arm], arms_old[arm] = c["new"], c["old"]
                base, key, tol = c["base"], c["case"], c["tol"]
        for arm in ("on", "off"):
            if arm not in arms_new:
                d = sc.load_arm(old_dir(base, fx, arm, A))
                if d is None:
                    continue
                o = outcome(d, T, tol)
                arms_new[arm] = arms_old[arm] = o
        if "on" not in arms_new or "off" not in arms_new:
            continue
        rec = dict(fixture=fx, case=key, rerun_arms=";".join(a for a in ("on", "off") if (fx, a) in cache))
        for tag, arms in (("before", arms_old), ("with_fix", arms_new)):
            on, off = arms["on"], arms["off"]
            rec.update({f"outcome_{tag}": compare(key, on, off),
                        f"status_on_{tag}": on["status"], f"status_off_{tag}": off["status"],
                        f"iters_on_{tag}": on["iters"], f"iters_off_{tag}": off["iters"],
                        f"modeA_steps_on_{tag}": f"{on['modeA_steps_tried']}/{on['modeA_steps_accepted']}",
                        f"J_rel_on_{tag}": on["J_rel_to_ref"], f"J_rel_off_{tag}": off["J_rel_to_ref"],
                        f"dist_on_{tag}": on["dist_to_ref"], f"dist_off_{tag}": off["dist_to_ref"],
                        f"exact_over_tol_on_{tag}": on["exact_bound_over_tol"],
                        f"exact_over_tol_off_{tag}": off["exact_bound_over_tol"],
                        f"certified_on_{tag}": on["certified"], f"certified_off_{tag}": off["certified"],
                        f"pde_on_{tag}": on["pde_solves"], f"pde_off_{tag}": off["pde_solves"],
                        f"R2_on_{tag}": on["R2"], f"R2_off_{tag}": off["R2"]})
        fxs.append(rec)

    sc.write_csv(os.path.join(A.out, "e1fix_validation.csv"), val)
    sc.write_csv(os.path.join(A.out, "e1fix_replay.csv"), rep)
    sc.write_csv(os.path.join(A.out, "e1fix_outcomes.csv"), outc)
    sc.write_csv(os.path.join(A.out, "e1fix_fixtures.csv"), fxs)
    summary = dict(
        reruns=len(rep), complete=sum(1 for v in val if v.get("complete")),
        manifests_valid=sum(1 for v in val if v.get("runner_manifest_valid")),
        loop_from_patched_file=sum(1 for v in val if v.get("loop_from_patched_file")),
        replay_ok=sum(1 for r in rep if r.get("replay_ok")),
        by_prediction={p: sum(1 for r in rep if r["prediction"] == p) for p in sorted({r["prediction"] for r in rep})},
        changed_status=[(r["fixture"], r["arm"], r["status_earlier"], r["status_rerun"]) for r in outc
                        if r["status_earlier"] != r["status_rerun"]],
        fixtures={r["fixture"]: dict(before=r["outcome_before"], with_fix=r["outcome_with_fix"]) for r in fxs})
    sc.write_json(os.path.join(A.out, "e1fix_summary.json"), summary)
    lines = ["| fixture | arm | earlier: stop, iterations | rerun: stop, iterations | Mode A steps tried / accepted, earlier / rerun "
             "| PDE solves, earlier / rerun | exact bound / tol, earlier / rerun | J/J*−1 or distance, earlier / rerun |",
             "|---|---|---|---|---|---|---|---|"]
    for r in outc:
        if r["prediction"] != "may change":
            continue
        q = "dist_to_ref" if cache[(r["fixture"], r["arm"])]["case"] == "case2" else "J_rel_to_ref"
        lines.append(f"| {r['fixture']} | {r['arm']} | {r['status_earlier']}, {r['iters_earlier']} | "
                     f"{r['status_rerun']}, {r['iters_rerun']} | {r['modeA_steps_tried_earlier']}/{r['modeA_steps_accepted_earlier']}"
                     f" / {r['modeA_steps_tried_rerun']}/{r['modeA_steps_accepted_rerun']} | {r['pde_solves_earlier']} / "
                     f"{r['pde_solves_rerun']} | {r['exact_bound_over_tol_earlier']:.3g} / {r['exact_bound_over_tol_rerun']:.3g} | "
                     f"{r[q + '_earlier']:.3g} / {r[q + '_rerun']:.3g} |")
    lines += ["", "| fixture | case | rerun arms | on vs off before the fix | on vs off with the fix |", "|---|---|---|---|---|"]
    for r in fxs:
        lines.append(f"| {r['fixture']} | {r['case']} | {r['rerun_arms']} | {r['outcome_before']} | {r['outcome_with_fix']} |")
    sc.write_text(os.path.join(A.out, "e1fix_table.md"), "\n".join(lines) + "\n")
    print(json.dumps(summary, indent=1, default=str))
    if not A.no_figures:
        import e1fix_figures
        e1fix_figures.make(cache, fxs, A.out)


if __name__ == "__main__":
    main()
