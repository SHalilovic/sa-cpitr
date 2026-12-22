#!/usr/bin/env python3
"""Checks of the futility-count fix before any run (CPU, a few seconds).

  1. the supplement's run_hybrid.py is the submitted file (sha256), the patched file is
     the reviewed one, and the patched file is the original plus exactly the eight
     inserted lines of supplement_patch/run_hybrid.diff (no line removed or changed);
  2. all inserted lines lie inside run_sa_cpitr, in the E1 branch, the E3 branch and the
     value-dead-zone branch;
  3. `streak` is read only by the futility test and by its own increment, and `mode` only
     as a log label (row and console output), so the fix cannot act on anything else;
  4. the import hook serves the patched file for sa_cpitr.run_hybrid and the run_campaign
     import path receives it; no module is created from the original file;
  5. the base-driver copies equal SHA256SUMS.json (and, with --earlier, the files of the
     earlier packages).

    python test_e1fix.py --supp $SACPITR_SUPP [--earlier <experiments_gpu folder>]
"""
from __future__ import annotations

import argparse
import ast
import difflib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e1fix  # noqa: E402
import e1fix_driver  # noqa: E402

EXPECTED_INSERTED = [
    "                # the anchor replaced the gradient certificate whose deficit",
    "                # the futility count tracks: restart the count (as after a",
    "                # budget-first solve) and log this iteration in its new mode",
    "                streak = 0",
    '                mode = "tr" if case.mode_A is None else "modeA"',
    "                    streak = 0          # new gradient certificate: restart the futility count",
    '                if bf["role"] == "R2":      # mode A entry: restart the futility count',
    "                    streak = 0",
]


def fail(msg):
    print("FAIL:", msg)
    sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--supp", default=os.environ.get("SACPITR_SUPP"), required=os.environ.get("SACPITR_SUPP") is None)
    ap.add_argument("--earlier", default=None, help="experiments_gpu folder holding modeA_regimeA/ and modeA_stress/")
    A = ap.parse_args(argv)
    orig_p = os.path.join(os.path.abspath(A.supp), "src", "sa_cpitr", "run_hybrid.py")

    # 1. hashes and the diff
    if e1fix.sha_file(orig_p) != e1fix.ORIGINAL_SHA256:
        fail("supplement run_hybrid.py is not the submitted file")
    if e1fix.sha_file(e1fix.PATCHED) != e1fix.PATCHED_SHA256:
        fail("patched file differs from the reviewed one")
    o = open(orig_p).read().splitlines()
    p = open(e1fix.PATCHED).read().splitlines()
    sm = difflib.SequenceMatcher(a=o, b=p, autojunk=False)
    inserted, other = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "insert":
            inserted += [(j, p[j]) for j in range(j1, j2)]
        elif tag != "equal":
            other.append((tag, i1, i2, j1, j2))
    if other:
        fail(f"lines removed or replaced: {other}")
    if [s for _, s in inserted] != EXPECTED_INSERTED:
        fail(f"inserted lines differ from the expected ones: {inserted}")
    diff_txt = open(e1fix.DIFF).read().splitlines()
    plus = [ln[1:] for ln in diff_txt if ln.startswith("+") and not ln.startswith("+++")]
    minus = [ln for ln in diff_txt if ln.startswith("-") and not ln.startswith("---")]
    if plus != EXPECTED_INSERTED or minus:
        fail("run_hybrid.diff does not hold exactly the inserted lines")
    print(f"1. hashes ok; patched = original + {len(inserted)} inserted lines (diff file agrees)")

    # 2. location of the inserted lines
    tree = ast.parse("\n".join(p))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_sa_cpitr")
    lines = [j + 1 for j, _ in inserted]
    if not all(fn.lineno <= ln <= fn.end_lineno for ln in lines):
        fail("an inserted line lies outside run_sa_cpitr")

    def nearest_above(ln, needles):
        for j in range(ln - 1, max(ln - 40, 0), -1):
            for nd in needles:
                if nd in p[j - 1]:
                    return nd
        return None
    where = [nearest_above(ln, ('note="E1 lost race"', 'note="E3 stalled collapse"', 'budget_first("value dead zone"'))
             for ln in lines]
    expect = ['note="E1 lost race"'] * 5 + ['note="E3 stalled collapse"'] + ['budget_first("value dead zone"'] * 2
    if where != expect:
        fail(f"inserted lines are not in the E1, E3 and dead-zone branches: {where}")
    print("2. inserted lines: 5 in the E1 branch, 1 in the E3 branch, 2 in the value-dead-zone branch")

    # 3. readers of streak and mode inside run_sa_cpitr
    reads = {"streak": [], "mode": []}
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and n.id in reads and isinstance(n.ctx, ast.Load):
            reads[n.id].append(n.lineno)
    for n in ast.walk(fn):
        if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == "streak":
            reads["streak"].append(n.lineno)
    bad_s = [ln for ln in reads["streak"] if not ("streak >= args.stall_patience" in p[ln - 1] or "streak += 1" in p[ln - 1])]
    if bad_s:
        fail(f"streak is read elsewhere: lines {bad_s}")
    label = ("sa_mode=mode", "mode=mode", "mode={mode}")
    bad_m = []
    for ln in reads["mode"]:
        if not any(t in p[ln - 1] for t in label):
            bad_m.append(ln)
    if bad_m:
        fail(f"mode is read outside log labels: {[(ln, p[ln - 1].strip()) for ln in bad_m]}")
    print(f"3. streak read at {len(set(reads['streak']))} places (futility test, increment); "
          f"mode read at {len(set(reads['mode']))} places, all log labels")

    # 4. the import hook, in a fresh interpreter
    code = ("import sys, json; sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
            "import e1fix; e1fix.install(%r, verbose=False)\n"
            "from sa_cpitr.run_hybrid import hybrid_parser, run_sa_cpitr\n"
            "import sa_cpitr\n"
            "v = e1fix.verify_loaded(%r); v['fn_file'] = run_sa_cpitr.__code__.co_filename\n"
            "v['attr_is_module'] = sa_cpitr.run_hybrid is sys.modules['sa_cpitr.run_hybrid']\n"
            "print(json.dumps(v))\n") % (os.path.join(os.path.abspath(A.supp), "src"), HERE,
                                          os.path.abspath(A.supp), os.path.abspath(A.supp))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if r.returncode != 0:
        fail(f"import hook: {r.stderr[-800:]}")
    v = json.loads(r.stdout.strip().splitlines()[-1])
    if not (v["module_file_is_patched"] and not v["modules_from_original_file"] and v["attr_is_module"]
            and os.path.realpath(v["fn_file"]) == os.path.realpath(e1fix.PATCHED)):
        fail(f"import hook: {v}")
    print("4. import hook serves the patched file; run_sa_cpitr comes from it; nothing loaded from the original")

    # 5. base-driver copies
    copies = e1fix_driver.check_copies()
    if A.earlier:
        sums = json.load(open(os.path.join(HERE, "base_drivers", "SHA256SUMS.json")))["files"]
        for rel_, rec in sums.items():
            src_ = os.path.join(os.path.abspath(A.earlier), rec["copy_of"])
            if e1fix.sha_file(src_) != rec["sha256"]:
                fail(f"{rel_} differs from {rec['copy_of']}")
    print(f"5. {len(copies)} base-driver copies match SHA256SUMS.json"
          + (" and the earlier packages" if A.earlier else ""))
    print("OK")


if __name__ == "__main__":
    main()
