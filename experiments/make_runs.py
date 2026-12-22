#!/usr/bin/env python3
"""Write the run scripts of the paper's studies.

Every study is a list of independent runs; each run is one command line of
`src/run_campaign.py` (in-distribution runs) or `src/run_ood.py`
(out-of-distribution runs) with its own output folder below runs/.  This
script only writes shell scripts, it runs nothing.  Execute them from any
directory; they change into the root of the supplement first.

    python experiments/make_runs.py campaign            # main results, seed 0     ~7 GPU-h
    python experiments/make_runs.py ablation --parts 2  # 240-run ablation       ~130 GPU-h
    python experiments/make_runs.py policy   --parts 2  # 61-run policy study     ~75 GPU-h
    python experiments/make_runs.py ood      --parts 2  # 36 out-of-distribution runs  ~40 GPU-h
    python experiments/make_runs.py ood_long            # C5 out of distribution, 8-h pair  ~13 GPU-h
    bash runs/ablation/run_ablation_part1.sh            # and part2 in a second shell

The GPU hours are the sums of the logged wall-clock times (one GPU shared by
two sessions).  `--parts N` splits a study into N scripts of roughly equal
cost, e.g. for N parallel sessions.  A crashed run costs only its own
folder; re-running a command overwrites only that folder.  Collect the
results with experiments/collect_runs.py.

Event-layer rules.  The main campaign and the ablation use the original
event layer (`--abstain_policy legacy --ej_policy legacy`): an abstention
rule may stop a run before the budget is spent, and the state anchor fires
on a streak of certificate-width rejections.  The policy study and the
out-of-distribution study use the defaults of src/sa_cpitr/run_hybrid.py,
the two modified rules of the paper: (R1) budget before abstention
(`budget_first`) and (R2) the demand-aware state anchor (`demand`).
"""
from __future__ import annotations

import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMPAIGN_RULES = "--abstain_policy legacy --ej_policy legacy"

CASES = ["case1", "case2", "case3", "case4", "case5", "case6"]
DECISIVE = ["case2", "case4", "case5"]          # the cases on which gradient anchors fired
EVENT_CASES = ["case2", "case4", "case5", "case6"]  # cases on which the event rules act
WIDTHS = [16, 32, 64, 128]
OFFLINE_SCALES = [0.25, 0.5, 1.0, 2.0]
SEEDS = [0, 1, 2, 3, 4]
# rough relative cost of one run per case (for splitting a study into parts)
WEIGHT = {"case1": 1, "case2": 4, "case3": 2, "case4": 2, "case5": 12, "case6": 17}


def campaign_runs():
    """Main results (seed 0): SA-CPITR, CPITR, the C4 CPITR re-run at cap 20
    and the frozen-surrogate baseline."""
    out = "runs/campaign"
    rules = CAMPAIGN_RULES
    return [
        (60, f"python src/run_campaign.py --outdir {out}/sa_cpitr --solve_budget 5 --seed 0 {rules}"),
        (70, f"python src/run_campaign.py --outdir {out}/cpitr --solve_budget 0 --seed 0 {rules}"),
        (10, f"python src/run_campaign.py --cases case4 --outdir {out}/cpitr_c4_cap20 "
             f"--solve_budget 0 --max_iters 20 --seed 0 {rules}"),
        (5, f"python src/run_campaign.py --outdir {out}/frozen --frozen_surrogate --seed 0 {rules}"),
    ]


def ablation_runs():
    """The 240-run ablation: S1 seeds, S2 width, S3 training budget, S4 frozen
    surrogate, S5 bad surrogate, S6 regime guards of the gradient event."""
    runs = []

    def add(study, case, tag, extra, w=1.0):
        outdir = f"runs/ablation/{study}/{tag}_{case}"
        runs.append((WEIGHT[case] * w, f"python src/run_campaign.py --cases {case} "
                     f"--outdir {outdir} {extra} {CAMPAIGN_RULES}"))

    for s in SEEDS:                                               # S1
        for case in CASES:
            add("seeds", case, f"sa_s{s}", f"--solve_budget 5 --seed {s}")
            add("seeds", case, f"base_s{s}", f"--solve_budget 0 --seed {s}")
    for w in WIDTHS:                                              # S2
        for case in CASES:
            for b in (5, 0):
                add("width", case, f"w{w}_b{b}", f"--solve_budget {b} --seed 0 --width {w}")
    for sc in OFFLINE_SCALES:                                     # S3
        for case in CASES:
            for b in (5, 0):
                add("offline", case, f"off{sc}_b{b}",
                    f"--solve_budget {b} --seed 0 --offline_scale {sc}")
    for s in SEEDS:                                               # S4
        for case in CASES:
            add("frozen", case, f"frozen_s{s}", f"--frozen_surrogate --seed {s}", w=0.3)
            add("frozen", case, f"frozen_w16_s{s}",
                f"--frozen_surrogate --seed {s} --width 16", w=0.25)
    for s in SEEDS[:3]:                                           # S5
        for case in DECISIVE:
            add("rescue", case, f"bad_sa_s{s}",
                f"--solve_budget 5 --seed {s} --width 16 --offline_scale 0.25", w=0.6)
            add("rescue", case, f"bad_base_s{s}",
                f"--solve_budget 0 --seed {s} --width 16 --offline_scale 0.25", w=0.6)
    for case in DECISIVE:                                         # S6
        for g in ("race", "legacy"):
            add("guard", case, g, f"--solve_budget 5 --seed 0 --e1_guard {g}")
    return runs


def policy_runs():
    """The policy study under the rules (R1) and (R2): the paired seed study on
    the cases the event rules act on, the bad-surrogate pairs, and three
    control runs with the campaign rules."""
    runs = []

    def add(study, case, tag, extra, w=1.0):
        outdir = f"runs/policy_study/{study}/{tag}_{case}"
        runs.append((WEIGHT[case] * w, f"python src/run_campaign.py --cases {case} "
                     f"--outdir {outdir} {extra}"))

    for s in SEEDS:
        for case in EVENT_CASES:
            add("policy", case, f"sa_s{s}", f"--solve_budget 5 --seed {s}")
            add("policy", case, f"base_s{s}", f"--solve_budget 0 --seed {s}")
    for s in SEEDS[:3]:
        for case in DECISIVE:
            add("rescue", case, f"bad_sa_s{s}",
                f"--solve_budget 5 --seed {s} --width 16 --offline_scale 0.25", w=0.6)
            add("rescue", case, f"bad_base_s{s}",
                f"--solve_budget 0 --seed {s} --width 16 --offline_scale 0.25", w=0.6)
    for case in ("case2", "case5", "case6"):
        add("regress", case, "legacy_s0", f"--solve_budget 5 --seed 0 {CAMPAIGN_RULES}")
    return runs


OOD_LEVELS = {
    "case2ood": {"moderate": "--ood_train_hi 3 3", "hard": "--ood_train_hi 2 1"},
    "case5ood": {"moderate": "--train_rad 0.10", "hard": "--train_rad 0.03"},
}
OOD_ARMS = {"frozen": "--frozen_surrogate", "base": "--solve_budget 0", "sa": "--solve_budget 5"}
OOD_WEIGHT = {("case2ood", "frozen"): 2, ("case2ood", "base"): 25, ("case2ood", "sa"): 15,
              ("case5ood", "frozen"): 5, ("case5ood", "base"): 120, ("case5ood", "sa"): 60}


def ood_runs():
    """Out-of-distribution study: C2 and C5 with a training box that excludes
    the optimum, two levels, three arms (frozen surrogate, CPITR, SA-CPITR),
    three seeds.  Cap 20 iterations; C5 runs are limited to 3 hours."""
    runs = []
    for case, levels in OOD_LEVELS.items():
        extra = "--max_iters 20" + (" --max_hours 3" if case == "case5ood" else "")
        for level, box in levels.items():
            for arm, flag in OOD_ARMS.items():
                for s in (0, 1, 2):
                    outdir = f"runs/ood/{level}/ood_{level}_{arm}_s{s}_{case}"
                    runs.append((OOD_WEIGHT[(case, arm)],
                                 f"python src/run_ood.py --cases {case} --outdir {outdir} "
                                 f"{flag} --seed {s} {box} {extra}"))
    return runs


def ood_long_runs():
    """C5 out of distribution (moderate level, seed 0) with an 8-hour budget
    and cap 40, CPITR and SA-CPITR."""
    runs = []
    for arm, budget in (("base", 0), ("sa", 5)):
        outdir = f"runs/ood_long/moderate/oodL_moderate_{arm}_s0_case5ood"
        runs.append((1, f"python src/run_ood.py --cases case5ood --outdir {outdir} "
                        f"--solve_budget {budget} --seed 0 --train_rad 0.10 "
                        f"--max_iters 40 --max_hours 8"))
    return runs


STUDIES = {"campaign": campaign_runs, "ablation": ablation_runs, "policy": policy_runs,
           "ood": ood_runs, "ood_long": ood_long_runs}
FOLDER = {"campaign": "campaign", "ablation": "ablation", "policy": "policy_study",
          "ood": "ood", "ood_long": "ood_long"}

HEADER = """#!/bin/bash
# {title}
# Generated by experiments/make_runs.py; one run per line, executed in order.
set -uo pipefail
cd "$(dirname "$0")/../.."
"""


def split(runs, parts):
    """Greedy split into `parts` lists of roughly equal total weight."""
    buckets = [[0.0, []] for _ in range(parts)]
    for w, cmd in sorted(runs, key=lambda r: -r[0]):
        b = min(buckets, key=lambda x: x[0])
        b[0] += w
        b[1].append(cmd)
    return [sorted(b[1]) for b in buckets]


def main():
    ap = argparse.ArgumentParser(description="Write the run scripts of a study.")
    ap.add_argument("study", choices=list(STUDIES))
    ap.add_argument("--parts", type=int, default=1, help="number of scripts to split the study into")
    ap.add_argument("--python", default="python", help="python executable used in the scripts")
    A = ap.parse_args()

    runs = STUDIES[A.study]()
    folder = os.path.join(ROOT, "runs", FOLDER[A.study])
    os.makedirs(folder, exist_ok=True)
    parts = split(runs, max(1, A.parts)) if A.parts > 1 else [[c for _, c in runs]]
    for i, cmds in enumerate(parts, 1):
        name = f"run_{A.study}.sh" if len(parts) == 1 else f"run_{A.study}_part{i}.sh"
        path = os.path.join(folder, name)
        with open(path, "w") as fh:
            fh.write(HEADER.format(title=f"{A.study}: {len(cmds)} runs"))
            for c in cmds:
                fh.write(c.replace("python ", A.python + " ", 1) + "\n")
        print(f"wrote {os.path.relpath(path, ROOT)}  ({len(cmds)} runs)")
    print(f"{A.study}: {len(runs)} runs in total")


if __name__ == "__main__":
    main()
