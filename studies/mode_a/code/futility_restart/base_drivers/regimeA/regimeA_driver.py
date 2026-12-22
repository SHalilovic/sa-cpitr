#!/usr/bin/env python3
"""Mode A in the biased-gradient regime: one fixture, one arm, sensitivity-poor surrogate.

The stress fork (experiments_gpu/modeA_stress) did not reach the biased-gradient regime
on the GPU: the loop refines the network until the gradient certificate eta_g drops, and
eta_g overestimates the actual gradient error 24-425 times, so the actual bias at a Mode A
entry stayed at 0-19%.  This driver trains and refines the parametric PINN with the
sensitivity terms of the loss weighted by w (sens_weight.py; w = 0: state equation only,
as in a plain parametric PINN).  The state, hence the objective and its certificate
eta_J, is fitted as before, while the c-derivatives of the network, hence the surrogate
gradient g_theta, are not trained.  The certificates stay valid (a posteriori bounds for
any network).  The same w is used in both arms, so the arms still compute identically up
to the first Mode A entry.

Families:
  S  sensitivity-poor surrogate, w as listed; C2 weak with the gap target off (with it
     the certified distance to the optimizer stops both arms at the first certificate
     after the entry, as in the stress fork), C4 weak
  R  reference: the same configurations with w = 1 (the supplement's loss)

Arms (one switch, everything else identical):
  on     Mode A applied, correction recomputed for the current surrogate (modeA_fix.py,
         revision 2, as in the stress fork)
  off    HybridCase.enter_mode_A does nothing: the anchor is solved, paid for and stored
         and still sharpens the certificates, but the model keeps the surrogate gradient

At every Mode A entry the driver writes a fork record (iteration, trigger, centre, radius,
anchored and surrogate gradients, eta_g^h, network-weight hash, hash of all log rows
without the wall clock, anchors, solves spent, RNG states).

Outputs in --rundir (a new folder): the supplement driver's run folder
<case>/{log.csv, summary.json, model_*.pt, plots}, <case>/fork_events.json and
run_manifest.json (fixture, w, configuration, versions, GPU, determinism flags, sha256
of every code file used, wall time).

    python regimeA_driver.py --list
    python regimeA_driver.py --fixture S_c2w_w0_s0 --arm on --supp <supplementary_code> --rundir runs/S_c2w_w0_s0/on/run
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import sys
import time

# deterministic cuBLAS: must be set before CUDA is initialised
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
NOREFINE = ["--refine_epochs", "0", "--lbfgs_steps", "0", "--max_refine_rounds", "0"]
WEAK = ["--width", "16", "--offline_scale", "0.25"]

# name -> dict(family, driver, args, intent, sens_weight)
FIXTURES = {}
NOGAP = ["--gap_target", "0"]
for w, fam, seeds in ((0.0, "S", (0, 1, 2, 3, 4)), (1.0, "R", (0, 1, 2))):
    wt = f"{w:g}"
    for s in seeds:
        FIXTURES[f"{fam}_c2w_w{wt}_s{s}"] = dict(
            family=fam, driver="campaign", sens_weight=w,
            args=["--cases", "case2", "--solve_budget", "5", "--seed", str(s), "--max_iters", "20"] + WEAK + NOGAP,
            intent=f"C2 weak, sensitivity weight w = {wt}, gap target off, cap 20")
        FIXTURES[f"{fam}_c4w_w{wt}_s{s}"] = dict(
            family=fam, driver="campaign", sens_weight=w,
            args=["--cases", "case4", "--solve_budget", "5", "--seed", str(s), "--max_iters", "20"] + WEAK,
            intent=f"C4 weak, sensitivity weight w = {wt}, cap 20")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes(supp_root):
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "*.py"))):
        out[f"regimeA/{os.path.basename(p)}"] = sha_file(p)
    src = os.path.join(supp_root, "src")
    pats = ["*.py", "sa_cpitr/*.py", "solvers/*.py", "solvers/*.json"]
    for pat in pats:
        for p in sorted(glob.glob(os.path.join(src, pat))):
            out[f"supplement/src/{os.path.relpath(p, src)}"] = sha_file(p)
    return out


def net_hash(net):
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng_hashes():
    import numpy as np
    import torch
    out = dict(torch_cpu=sha(torch.get_rng_state().numpy().tobytes()))
    st = np.random.get_state()
    out["numpy"] = sha(st[1].tobytes() + str(st[2:]).encode())
    if torch.cuda.is_available():
        out["torch_cuda"] = sha(b"".join(s.numpy().tobytes() for s in torch.cuda.get_rng_state_all()))
    return out


def loop_frame(start=2):
    """The frame of sa_cpitr.run_hybrid.run_sa_cpitr (the trust-region loop)."""
    fr = sys._getframe(start)
    while fr is not None and fr.f_code.co_name != "run_sa_cpitr":
        fr = fr.f_back
    return fr


def trigger_name(note, caller):
    note = note or ""
    if note.startswith("budget-first"):
        return note.replace("budget-first", "budget-first").strip()
    if "E1" in note:
        return "E1 lost race"
    if "E3" in note:
        return "E3 stalled collapse"
    if "mode-A gate escalation" in note:
        return "mode-A gate escalation (re-entry)"
    return f"unknown ({caller})"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fixture", choices=sorted(FIXTURES))
    ap.add_argument("--arm", choices=("on", "off", "stale"))
    ap.add_argument("--supp", default=os.environ.get("SACPITR_SUPP"), help="root of the supplementary code")
    ap.add_argument("--rundir", help="new folder for this run")
    ap.add_argument("--threads", type=int, default=4,
                    help="CPU threads of torch and BLAS; both arms of a fixture must use the same value")
    ap.add_argument("--smoke", action="store_true", help="tiny budgets, pipeline check only")
    ap.add_argument("--list", action="store_true", help="print the fixtures and exit")
    A, extra = ap.parse_known_args(argv)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(A.threads)
    if A.list:
        for k, f in FIXTURES.items():
            print(f"{k:18s} {f['family']}  w={f['sens_weight']:<4g} {f['driver']:8s} {' '.join(f['args'])}")
        return
    if not (A.fixture and A.arm and A.supp and A.rundir):
        ap.error("--fixture, --arm, --supp (or SACPITR_SUPP) and --rundir are required")
    supp = os.path.abspath(A.supp)
    src = os.path.join(supp, "src")
    if not os.path.isfile(os.path.join(src, "sa_cpitr", "run_hybrid.py")):
        sys.exit(f"no supplementary code under {A.supp!r}")
    rundir = os.path.abspath(A.rundir)
    if os.path.exists(rundir):
        sys.exit(f"{A.rundir} exists; every run needs a new folder")
    sys.path.insert(0, src)
    sys.path.insert(0, HERE)

    import numpy as np
    import torch
    torch.set_num_threads(A.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    fx = FIXTURES[A.fixture]
    import sens_weight
    sens_weight.install(fx["sens_weight"])

    import sa_cpitr.hybrid_cert as hc
    recomputations = []
    if A.arm == "on":
        import modeA_fix

        def _ctx():
            fr = loop_frame(3)
            return dict(k=int(fr.f_locals.get("k", -1))) if fr is not None else {}
        modeA_fix.install(hc, verbose=True, log=recomputations, context=_ctx)
    original_enter = hc.HybridCase.enter_mode_A
    events = []
    case_dirs = []

    def write_events(outdir):
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "fork_events.json"), "w") as fh:
            json.dump(dict(fixture=A.fixture, arm=A.arm, events=events,
                           delta_recomputations=recomputations), fh, indent=1, default=float)

    def enter_mode_A(self, c_k, g_a, eta_g_h, g_theta):
        fr = loop_frame()
        L = fr.f_locals if fr is not None else {}
        caller = sys._getframe(1)
        rows = L.get("rows", [])
        cert = L.get("c", {}) or {}
        store, ledger = L.get("store"), L.get("ledger")
        note = ledger.events[-1].get("note") if ledger is not None and getattr(ledger, "events", None) else None
        rec = dict(
            index=len(events), applied=(A.arm != "off"),
            caller=f"{caller.f_code.co_name}:{caller.f_lineno}", anchor_note=note,
            trigger=trigger_name(note, f"{caller.f_code.co_name}:{caller.f_lineno}"),
            k=int(L.get("k", -1)), Delta=float(L.get("Delta", float("nan"))),
            c_k=[float(v) for v in np.asarray(c_k, float)],
            g_a=[float(v) for v in np.asarray(g_a, float)],
            g_theta=[float(v) for v in np.asarray(g_theta, float)],
            eta_g_h=float(eta_g_h),
            eta_g_center=float(cert.get("eta_g", float("nan"))) if isinstance(cert, dict) else None,
            chi_center=float(L.get("chi", float("nan"))),
            tol=float(getattr(L.get("args"), "tol", float("nan"))),
            net_hash=net_hash(L["net"]) if "net" in L else None,
            rows_before=len(rows),
            rows_hash=sha(json.dumps([{kk: vv for kk, vv in r.items() if kk != "t"} for r in rows],
                                     default=str, sort_keys=True).encode()),
            solves_spent=int(getattr(ledger, "spent", -1)) if ledger is not None else None,
            anchors=[dict(role=a.role, c_a=[float(v) for v in np.asarray(a.c_a, float)], valid=bool(a.valid))
                     for a in getattr(store, "anchors", [])],
            solver_level=int(getattr(store, "level", -1)) if store is not None else None,
            rng=rng_hashes(), wall=time.time())
        events.append(rec)
        args = L.get("args")
        if args is not None:
            write_events(args.outdir)
            if args.outdir not in case_dirs:
                case_dirs.append(args.outdir)
        print(f"      [fork] enter_mode_A #{rec['index']} at k={rec['k']} via {rec['trigger']}: "
              f"{'APPLIED' if rec['applied'] else 'SUPPRESSED (arm off)'}; net {str(rec['net_hash'])[:12]}",
              flush=True)
        if A.arm != "off":
            return original_enter(self, c_k, g_a, eta_g_h, g_theta)
        return None

    hc.HybridCase.enter_mode_A = enter_mode_A

    argv_run = fx["args"] + ["--outdir", rundir] + (["--smoke"] if A.smoke else []) + extra
    manifest = dict(fixture=A.fixture, family=fx["family"], intent=fx["intent"], arm=A.arm,
                    sens_weight=fx["sens_weight"],
                    modeA_implementation={"on": "corrected (delta recomputed for the current surrogate)",
                                          "off": "not applied", "stale": "as submitted"}[A.arm],
                    driver=fx["driver"], argv=fx["args"] + (["--smoke"] if A.smoke else []) + extra,
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                    cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    deterministic=dict(CUBLAS_WORKSPACE_CONFIG=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                                       cudnn_deterministic=True, cudnn_benchmark=False,
                                       use_deterministic_algorithms=True),
                    threads=A.threads, code_sha256=code_hashes(supp),
                    start=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        import scipy
        manifest["scipy"] = scipy.__version__
    except Exception:                                            # noqa: BLE001
        pass
    os.makedirs(rundir)
    t0 = time.time()
    if fx["driver"] == "campaign":
        import run_campaign
        results = run_campaign.main(argv_run)
    else:
        import run_ood
        results = run_ood.main(argv_run)
    manifest.update(wall_seconds=time.time() - t0, end=time.strftime("%Y-%m-%d %H:%M:%S"),
                    n_fork_events=len(events), n_delta_recomputations=len(recomputations),
                    status={k: v.get("status") for k, v in (results or {}).items()})
    # final write of the fork record file (also when no Mode A entry happened)
    for k, v in (results or {}).items():
        name = v.get("case")
        if name:
            write_events(os.path.join(rundir, name))
    with open(os.path.join(rundir, "run_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1, default=str)
    print(f"[fork] {A.fixture} arm {A.arm}: {manifest['status']}  entries={len(events)}  "
          f"recomputations={len(recomputations)}  wall={manifest['wall_seconds']:.0f}s", flush=True)
    bad = [v for v in manifest["status"].values() if str(v).startswith("error")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
