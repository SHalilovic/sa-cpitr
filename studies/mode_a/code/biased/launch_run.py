#!/usr/bin/env python3
"""Launch one fixture and arm of the biased-gradient (sensitivity-poor) fork under the provenance runner.

Writes the runner contract for the run and calls tools/run_experiment.py
(standard library only), which executes regimeA_driver.py with bounded logs and
writes <outroot>/<fixture>/<arm>/manifest.json: exact argv, sha256 of every
pinned input before and after the run, the declared result files and their
sha256, start time, runtime, exit status and run status.  The driver itself
writes <outroot>/<fixture>/<arm>/run/ (the run folder) and
run/run_manifest.json (versions, GPU, determinism flags, sha256 of the code it
used).  An existing run folder is skipped.

    python launch_run.py --fixture S_c2w_w0_s0 --arm on --root <project root> \\
        --outroot <project root>/modeA_regimeA/runs_modeA_regimeA --supp $SACPITR_SUPP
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
    from regimeA_driver import FIXTURES
    if A.fixture not in FIXTURES:
        sys.exit(f"unknown fixture {A.fixture}")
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
    driver_rel = rel(os.path.join(HERE, "regimeA_driver.py"), root)
    if driver_rel is None:
        sys.exit("this package must lie inside --root")

    inputs = [rel(os.path.join(HERE, n), root) for n in ("regimeA_driver.py", "modeA_fix.py", "sens_weight.py")]
    src = os.path.join(supp, "src")
    supp_inside = rel(src, root) is not None
    if supp_inside:
        for pat in ("*.py", "sa_cpitr/*.py", "solvers/*.py", "solvers/*.json"):
            inputs += [rel(p, root) for p in sorted(glob.glob(os.path.join(src, pat)))]
    cases_key = fx["args"][fx["args"].index("--cases") + 1]
    case_dir = f"{out_rel}/run/{CASE_DIR[cases_key]}"
    results = [f"{out_rel}/run/run_manifest.json", f"{case_dir}/summary.json", f"{case_dir}/log.csv",
               f"{case_dir}/fork_events.json"]
    seed = int(fx["args"][fx["args"].index("--seed") + 1])
    contract = dict(
        claim_id=f"modeA_regimeA/{A.fixture}/{A.arm}",
        mathematics=dict(
            assertion_tested=(f"Run of SA-CPITR on one fixture (sensitivity weight w = {fx['sens_weight']:g}) with Mode A "
                              + {"on": "applied (corrected implementation)", "off": "not applied"}[A.arm]
                              + "; the comparison with the other arm of the fixture (deterministic replay) "
                                "isolates the effect of the Mode A correction"),
            coefficient_domain="IEEE double precision on CPU and GPU; PDE reference solvers of the supplement",
            conventions="certificates and tests of the supplement (src/); tol and event-layer flags as in the fixture",
            inputs=[f"fixture {A.fixture}: {' '.join(fx['args'])}", f"sensitivity weight w = {fx['sens_weight']:g}",
                    f"intent: {fx['intent']}"],
            bounds=dict(max_iters=int(fx["args"][fx["args"].index("--max_iters") + 1]) if "--max_iters" in fx["args"] else 10,
                        solve_budget=int(fx["args"][fx["args"].index("--solve_budget") + 1]),
                        seed=seed, threads=A.threads),
            non_claims=["One seed and one configuration per fixture; no statement about other surrogates, problems or tolerances.",
                        "Certificates in the loop use the supplement's quadrature; the exact tests are applied post hoc by the analysis.",
                        "The run does not by itself establish an effect of Mode A; only the comparison with the other arm does."]),
        execution_artifacts=inputs,
        software=software_versions(),
        randomness=dict(used=True, generator="torch and numpy generators seeded by the supplement from --seed; "
                                             "deterministic kernels enforced by the driver", seed=seed))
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
            sys.executable, driver_rel, "--fixture", A.fixture, "--arm", A.arm, "--supp", supp,
            "--rundir", f"{out_rel}/run", "--threads", str(A.threads)] + (["--smoke"] if A.smoke else [])
    print(f"start {A.fixture} {A.arm} -> {out_rel} (supplement pinned as input: {supp_inside})", flush=True)
    r = subprocess.run(cmd, cwd=root)
    print(f"done  {A.fixture} {A.arm}: runner exit {r.returncode}", flush=True)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
