#!/usr/bin/env python3
"""Which runs of the earlier Mode A forks can the futility-count fix change?

The fix (e1fix.py) sets the futility count `streak` to 0 after a Mode A entry by E1, by E3
or by the value-dead-zone budget-first, and relabels the E1 iteration's log row.  `streak`
is read only by the futility test, and its update rule (0, or +1) is monotone in its
previous value, so with the same trajectory the fixed count is never larger than the
original one.  Hence a run can change only if the futility test fired (a budget-first
solve with reason 'futility', or the stop 'certification_futile') after such an entry:

  E1 at iteration k          a firing at k or later (E1 precedes the futility test of k)
  E3 at k                    a firing after k (the E3 iteration skips the futility test)
  dead-zone entry at k       a firing after k, unless the futility rule's own budget-first
                             fired earlier in iteration k (the count is then 0 already and
                             is not updated before the entry)

Every other run is unchanged; a run with an E1 entry in which Mode A was applied differs
only in the 'mode' and 'sa_mode' labels of the E1 rows.  Inputs are the run folders of the
three forks; the output is one row per arm with the entries, the firings after them and
the prediction, and the check that every arm predicted to change is scheduled in
run_e1fix_gpu.sh.

    python predict_affected.py --regimeA_runs <runs_modeA_regimeA> --stress_runs <runs_modeA_stress> \\
        --fork_runs <runs_modeA_fork> --sessions run_e1fix_gpu.sh --out ../results/affected_runs.csv
"""
from __future__ import annotations

import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stress_common as sc  # noqa: E402

FORK_NAMES = {"bad_c5_s1": "fork1_bad_c5_s1"}     # first-fork fixture -> name of its rerun


def entries_of(d):
    """Mode A entries (applied or suppressed) with iteration, branch and reason."""
    bfe = (d["S"].get("sa", {}) or {}).get("budget_first_events") or d["S"].get("budget_first_events") or []
    bf_r2 = {}
    for b in bfe:
        if b.get("role") == "R2":
            bf_r2.setdefault(int(b["k"]), []).append(b.get("reason"))
    out = []
    for e in d["F"]:
        t = sc.trigger_of(e)
        k = int(e["k"])
        if t.startswith("E1"):
            branch = "E1"
        elif t.startswith("E3"):
            branch = "E3"
        elif t.startswith("budget-first"):
            reason = t.replace("budget-first", "").strip(" ()") or (bf_r2.get(k, [None]).pop(0) if bf_r2.get(k) else None)
            branch = "dead zone" if reason == "value dead zone" else ("futility" if reason == "futility" else f"budget-first ({reason})")
        else:
            branch = t
        out.append(dict(k=k, branch=branch, applied=bool(e.get("applied", True))))
    return out


def firings_of(d):
    """Iterations at which the futility test fired."""
    bfe = (d["S"].get("sa", {}) or {}).get("budget_first_events") or d["S"].get("budget_first_events") or []
    ks = sorted(int(b["k"]) for b in bfe if b.get("reason") == "futility")
    if d["S"]["status"] == "certification_futile":
        ks.append(len(d["rows"]))           # the futile stop breaks before the row of its iteration
    return ks


def predict(d):
    E, Fk = entries_of(d), firings_of(d)
    fut_k = {e["k"] for e in E if e["branch"] == "futility"}
    eff = []
    for e in E:
        if e["branch"] == "E1":
            eff.append((e, [f for f in Fk if f >= e["k"]]))
        elif e["branch"] == "E3":
            eff.append((e, [f for f in Fk if f > e["k"]]))
        elif e["branch"] == "dead zone" and e["k"] not in fut_k:
            eff.append((e, [f for f in Fk if f > e["k"]]))
    hit = [(e, fs) for e, fs in eff if fs]
    if hit:
        pred = "may change"
    elif any(e["branch"] == "E1" and e["applied"] for e in E):
        pred = "identical except the mode labels of the E1 rows"
    else:
        pred = "identical"
    return E, Fk, eff, hit, pred


def scheduled(sessions_file):
    txt = open(sessions_file).read()
    out = set()
    for m in re.finditer(r'^S\d="([^"]*)"', txt, flags=re.M):
        for item in m.group(1).split():
            base, fx, arm = item.split(":")
            out.add((fx, arm))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regimeA_runs", required=True)
    ap.add_argument("--stress_runs", required=True)
    ap.add_argument("--fork_runs", required=True)
    ap.add_argument("--sessions", default=os.path.join(HERE, "run_e1fix_gpu.sh"))
    ap.add_argument("--out", required=True)
    A = ap.parse_args(argv)
    sched = scheduled(A.sessions)
    rows = []
    for fork, root in (("regimeA", A.regimeA_runs), ("stress", A.stress_runs), ("fork1", A.fork_runs)):
        for fx in sorted(os.listdir(root)):
            for arm in ("on", "off", "stale"):
                ad = os.path.join(root, fx, arm)
                if not os.path.isdir(ad):
                    continue
                d = sc.load_arm(ad)
                if d is None or d["S"] is None:
                    continue
                E, Fk, eff, hit, pred = predict(d)
                name = FORK_NAMES.get(fx, fx) if fork == "fork1" else fx
                is_sched = (name, arm) in sched
                rows.append(dict(
                    fork=fork, fixture=fx, rerun_name=name, arm=arm, status=d["S"]["status"], rows=len(d["rows"]),
                    entries=";".join(f"k{e['k']}:{e['branch']}{'' if e['applied'] else ' (suppressed)'}" for e in E),
                    futility_firings=";".join(str(k) for k in Fk),
                    entries_without_count_reset=";".join(f"k{e['k']}:{e['branch']}" for e, _ in eff),
                    firings_after_them=";".join(f"k{e['k']}:{','.join(map(str, fs))}" for e, fs in hit),
                    prediction=pred, scheduled=is_sched,
                    role=("affected" if pred == "may change" else "control") if is_sched else ""))
    sc.write_csv(A.out, rows)
    missing = [r for r in rows if r["prediction"] == "may change" and not r["scheduled"]]
    for r in rows:
        if r["prediction"] != "identical" or r["scheduled"]:
            print(f"{r['fork']:8s} {r['fixture']:22s} {r['arm']:5s} {r['prediction']:48s} "
                  f"sched={r['scheduled']}  {r['entries']}  firings {r['futility_firings']}")
    n = {p: sum(1 for r in rows if r["prediction"] == p) for p in sorted({r["prediction"] for r in rows})}
    print(f"{len(rows)} arms: {n}")
    if missing:
        print("NOT SCHEDULED although they may change:", [(r["rerun_name"], r["arm"]) for r in missing])
        return 1
    print("every arm that may change is scheduled")
    return 0


if __name__ == "__main__":
    sys.exit(main())
