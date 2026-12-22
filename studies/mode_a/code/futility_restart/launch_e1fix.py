#!/usr/bin/env python3
"""Launch one rerun of the futility-count fix under the provenance runner.

Writes the runner contract and calls tools/run_experiment.py (standard library only),
which executes e1fix_driver.py with bounded logs and writes
<outroot>/<fixture>/<arm>/manifest.json: exact argv, sha256 of every pinned input before
and after the run (the patched loop, the fix, the wrapper, the base-driver copies and,
when it lies inside --root, the supplement's src/), the declared result files and their
sha256, start time, runtime, exit status and run status.  The driver writes
<outroot>/<fixture>/<arm>/run/ (run folder, run_manifest.json, e1fix_manifest.json).
An existing run folder is skipped.

    python launch_e1fix.py --base regimeA --fixture S_c4w_w0_s2 --arm on --root <project root> \\
        --outroot <project root>/modeA_e1fix/runs_modeA_e1fix --supp $SACPITR_SUPP
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASE_DIR = {"case2": "case2_heat1d_twoparam", "case2ood": "case2_heat1d_ood",
            "case5ood": "case5_burgers_budget_gap_ood",
            "case4": "case4_wave_spline", "case5": "case5_burgers_budget_gap"}
EARLIER = {"regimeA": "modeA_regimeA/runs_modeA_regimeA", "stress": "modeA_stress/runs_modeA_stress"}


def rel(path, root):
    r = os.path.relpath(os.path.abspath(path), root)
    return None if r.startswith("..") else r.replace(os.sep, "/")


def software_versions():
    out = [dict(name="python", version=platform.python_version())]
    for mod in ("torch", "numpy", "scipy", "matplotlib"):
        try:
            m = __import__(mod)
            out.append(dict(name=mod, version=str(m.__version__)))
        except Exception:                                        # noqa: BLE001
            out.append(dict(name=mod, version="not importable in the launcher"))
    try:
        import torch
        out.append(dict(name="cuda", version=str(torch.version.cuda)))
        if torch.cuda.is_available():
            out.append(dict(name="gpu", version=torch.cuda.get_device_name(0)))
    except Exception:                                            # noqa: BLE001
        pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, choices=("regimeA", "stress"))
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--arm", required=True, choices=("on", "off"))
    ap.add_argument("--root", required=True, help="project root (must contain this package)")
    ap.add_argument("--outroot", required=True)
    ap.add_argument("--supp", default=os.environ.get("SACPITR_SUPP"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout_h", type=float, default=48.0)
    ap.add_argument("--smoke", action="store_true")
    A = ap.parse_args(argv)
    sys.path.insert(0, HERE)
    import e1fix_driver
    FIXTURES = e1fix_driver.load_base(A.base).FIXTURES
    if A.fixture not in FIXTURES:
        sys.exit(f"unknown fixture {A.fixture} for base {A.base}")
    root = os.path.abspath(A.root)
    supp = os.path.abspath(A.supp)
    fx = FIXTURES[A.fixture]
    out_abs = os.path.join(os.path.abspath(A.outroot), A.fixture, A.arm)
    out_rel = rel(out_abs, root)
    if out_rel is None:
        sys.exit("--outroot must lie inside --root")
    if os.path.exists(out_abs):
        print(f"skip {A.fixture} {A.arm} (exists)", flush=True)
        return 0
    driver_rel = rel(os.path.join(HERE, "e1fix_driver.py"), root)
    if driver_rel is None:
        sys.exit("this package must lie inside --root")

    own = ["e1fix_driver.py", "e1fix.py", "supplement_patch/run_hybrid.py", "supplement_patch/run_hybrid.diff",
           "base_drivers/SHA256SUMS.json"]
    own += [os.path.relpath(p, HERE) for p in sorted(glob.glob(os.path.join(HERE, "base_drivers", "*", "*.py")))]
    inputs = [rel(os.path.join(HERE, n), root) for n in own]
    src = os.path.join(supp, "src")
    supp_inside = rel(src, root) is not None
    if supp_inside:
        for pat in ("*.py", "sa_cpitr/*.py", "solvers/*.py", "solvers/*.json"):
            inputs += [rel(p, root) for p in sorted(glob.glob(os.path.join(src, pat)))]
    cases_key = fx["args"][fx["args"].index("--cases") + 1]
    case_dir = f"{out_rel}/run/{CASE_DIR[cases_key]}"
    results = [f"{out_rel}/run/run_manifest.json", f"{out_rel}/run/e1fix_manifest.json",
               f"{case_dir}/summary.json", f"{case_dir}/log.csv", f"{case_dir}/fork_events.json"]
    seed = int(fx["args"][fx["args"].index("--seed") + 1])
    earlier = ("modeA_fork/runs_modeA_fork/bad_c5_s1" if A.fixture == "fork1_bad_c5_s1"
               else f"{EARLIER[A.base]}/{A.fixture}") + f"/{A.arm}"
    contract = dict(
        claim_id=f"modeA_e1fix/{A.fixture}/{A.arm}",
        mathematics=dict(
            assertion_tested=("Rerun of one arm of an earlier Mode A fork with the futility count restarted after "
                              "the Mode A entries of E1, E3 and the value-dead-zone budget-first; the rerun replays "
                              f"the earlier run {earlier} up to the first futility test that the fix changes, and is "
                              "compared with it and with the other arm of the fixture"),
            coefficient_domain="IEEE double precision on CPU and GPU; PDE reference solvers of the supplement",
            conventions="certificates and tests of the supplement (src/); event-layer flags as in the fixture",
            inputs=[f"fixture {A.fixture} (base driver {A.base}): {' '.join(fx['args'])}",
                    f"arm {A.arm}", f"intent: {fx['intent']}"],
            bounds=dict(max_iters=int(fx["args"][fx["args"].index("--max_iters") + 1]) if "--max_iters" in fx["args"] else 10,
                        solve_budget=int(fx["args"][fx["args"].index("--solve_budget") + 1]),
                        seed=seed, threads=A.threads),
            non_claims=["One seed and one configuration per fixture; no statement about other surrogates, problems or tolerances.",
                        "Certificates in the loop use the supplement's quadrature; the exact tests are applied post hoc by the analysis.",
                        "The replay of the earlier run holds only on the machine, software and thread count of that run."]),
        execution_artifacts=inputs,
        software=software_versions(),
        randomness=dict(used=True, generator="torch and numpy generators seeded by the supplement from --seed; "
                                             "deterministic kernels enforced by the base driver", seed=seed))
    os.makedirs(os.path.join(os.path.abspath(A.outroot), "contracts"), exist_ok=True)
    cpath = os.path.join(os.path.abspath(A.outroot), "contracts", f"{A.fixture}__{A.arm}.json")
    with open(cpath, "w") as fh:
        json.dump(contract, fh, indent=1)
    runner = os.path.join(HERE, "..", "tools", "run_experiment.py")
    cmd = [sys.executable, runner, "--root", root, "--contract", cpath, "--output", out_rel]
    for i in inputs:
        cmd += ["--input", i]
    for r in results:
        cmd += ["--result", r]
    cmd += ["--timeout", str(A.timeout_h * 3600), "--max-output-bytes", str(512 * 1024 * 1024),
            "--max-threads", str(A.threads), "--",
            sys.executable, driver_rel, "--base", A.base, "--fixture", A.fixture, "--arm", A.arm, "--supp", supp,
            "--rundir", f"{out_rel}/run", "--threads", str(A.threads)] + (["--smoke"] if A.smoke else [])
    print(f"start {A.fixture} {A.arm} -> {out_rel} (supplement pinned as input: {supp_inside})", flush=True)
    r = subprocess.run(cmd, cwd=root)
    print(f"done  {A.fixture} {A.arm}: runner exit {r.returncode}", flush=True)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
