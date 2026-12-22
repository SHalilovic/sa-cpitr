#!/usr/bin/env python3
"""Mode A stress fork: one fixture, one arm, with the corrected Mode A.

The first Mode A fork (experiments_gpu/modeA_fork) ran fixtures in which Mode A
executes in the submission's studies.  There the correction changed the solver
cost and the stopping pattern but no certification outcome.  This driver runs
fixtures built for the regimes in which the correction could matter more:

  A  biased surrogate gradient: a weak C2 network with tol = 2e-5, so that
     Mode A is entered near criticality, where the surrogate's gradient error
     is of the size of the gradient; and two out-of-distribution variants
     (training box excludes the optimum), with online refinement on (weak
     network) or off (--refine_epochs 0 --lbfgs_steps 0 --max_refine_rounds 0)
  B  criticality close to tol: tol placed between the anchored bound
     chi_a + eta_g^h and the anchor-sharpened surrogate bound measured at the
     certifying centre of the first fork (C5 standard, seeds 1 and 3)
  C  entry through the lost race E1 (weak C4; E3 off, futility delayed)
  D  entry through the stalled collapse E3, which also restarts the radius
     (weak C4; E1 off, futility delayed, larger radius floor)
  F  the first fork's priority fixtures rerun with the corrected Mode A

Arms (one switch, everything else identical):
  on     Mode A applied, with the correction recomputed for the current
         surrogate: at the first certificate after entry and whenever the
         network's parameters change (modeA_fix.py, revision 2; the model m^A
         of the paper).  This is the corrected implementation.
  off    HybridCase.enter_mode_A does nothing: the anchor is solved, paid for
         and stored and still sharpens the certificates, but the model keeps
         the surrogate gradient.
  stale  Mode A as submitted (correction fixed at entry); not scheduled by
         default, available for comparison with the first fork.

Both arms of a fixture are a fork by deterministic replay (same machine, seed,
configuration, thread count, deterministic kernels).  At every Mode A entry
the driver writes a fork record (iteration, trigger, centre, radius, anchored
and surrogate gradients, eta_g^h, network-weight hash, hash of all log rows
without the wall clock, anchors, solves spent, RNG states).

Outputs in --rundir (a new folder): the supplement driver's run folder
<case>/{log.csv, summary.json, model_*.pt, plots}, <case>/fork_events.json
(fork records and, arm on, every recomputation of the correction) and
run_manifest.json (fixture, configuration, versions, GPU, determinism flags,
sha256 of every code file used, wall time).

    python stress_driver.py --list
    python stress_driver.py --fixture C_e1_c4w_s0 --arm on --supp <supplementary_code> --rundir runs/C_e1_c4w_s0/on/run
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

# name -> dict(family, driver, args, intent)
FIXTURES = {}
for s in (0, 1, 2):
    FIXTURES[f"A_c2ood_norefine_s{s}"] = dict(
        family="A", driver="ood",
        args=["--cases", "case2ood", "--solve_budget", "5", "--seed", str(s), "--ood_train_hi", "2", "1",
              "--max_iters", "20", "--max_hours", "0"] + NOREFINE,
        intent="C2, training box [-1,2]x[-1,1] excludes the optimum (5,2); refinement off: the gradient "
               "bias of the extrapolating surrogate persists, only an anchor can correct it")
for s in (1, 2):
    FIXTURES[f"A_c5ood_norefine_s{s}"] = dict(
        family="A", driver="ood",
        args=["--cases", "case5ood", "--solve_budget", "5", "--seed", str(s), "--train_rad", "0.03",
              "--max_iters", "20", "--max_hours", "0"] + NOREFINE,
        intent="C5, training box [-0.03,0.03]^16 excludes the optimum; refinement off")
for s in (0, 1, 2):
    FIXTURES[f"A_c2w_tol2e-5_s{s}"] = dict(
        family="A", driver="campaign",
        args=["--cases", "case2", "--solve_budget", "5", "--seed", str(s), "--max_iters", "20", "--tol", "2e-5"] + WEAK,
        intent="C2 weak (width 16, a quarter of the training), in distribution, tol 2e-5: the runs of the "
               "policy study reach chi ~ 1.0-1.5e-5 > tol/2, so a gradient anchor enters Mode A at a "
               "near-critical centre, where the surrogate's gradient error is large relative to chi")
for s in (0, 1, 2):
    FIXTURES[f"A_c2ood_weak_s{s}"] = dict(
        family="A", driver="ood",
        args=["--cases", "case2ood", "--solve_budget", "5", "--seed", str(s), "--ood_train_hi", "2", "1",
              "--max_iters", "20", "--max_hours", "0"] + WEAK,
        intent="C2 out of distribution (hard box) with a weak network, refinement on: the natural variant")
FIXTURES["B_c5_s1_tol6.5e-5"] = dict(
    family="B", driver="campaign",
    args=["--cases", "case5", "--solve_budget", "5", "--seed", "1", "--tol", "6.5e-5"],
    intent="first fork, C5 seed 1, certifying centre: chi_a + eta_g^h = 6.36e-5 (on), anchor-sharpened "
           "surrogate bound 6.75e-5 (off); tol inside this window")
FIXTURES["B_c5_s3_tol5.65e-5"] = dict(
    family="B", driver="campaign",
    args=["--cases", "case5", "--solve_budget", "5", "--seed", "3", "--tol", "5.65e-5"],
    intent="first fork, C5 seed 3: window 5.53e-5 (on) to 5.83e-5 (off); tol inside it")
for s in (0, 1, 2):
    FIXTURES[f"C_e1_c4w_s{s}"] = dict(
        family="C", driver="campaign",
        args=["--cases", "case4", "--solve_budget", "5", "--seed", str(s), "--max_iters", "20"] + WEAK +
             ["--triggers", "E1,E2,E4", "--race_patience", "1", "--stall_patience", "6"],
        intent="weak C4; gradient anchors only through the lost race E1 (E3 off, futility after 6 "
               "stalled iterations instead of 2, race patience 1)")
    FIXTURES[f"D_e3_c4w_s{s}"] = dict(
        family="D", driver="campaign",
        args=["--cases", "case4", "--solve_budget", "5", "--seed", str(s), "--max_iters", "20"] + WEAK +
             ["--triggers", "E2,E3,E4", "--stall_patience", "8", "--delta_min", "0.2"],
        intent="weak C4; gradient anchors only through the stalled collapse E3 (E1 off, futility after 8 "
               "stalled iterations, radius floor 0.2, so that the collapse occurs within the cap)")
FIXTURES["F_std_c5_s1"] = dict(family="F", driver="campaign",
                               args=["--cases", "case5", "--solve_budget", "5", "--seed", "1"],
                               intent="first-fork fixture std_c5_s1 with the corrected Mode A")
FIXTURES["F_std_c5_s3"] = dict(family="F", driver="campaign",
                               args=["--cases", "case5", "--solve_budget", "5", "--seed", "3"],
                               intent="first-fork fixture std_c5_s3 with the corrected Mode A")
FIXTURES["F_bad_c4_s2"] = dict(family="F", driver="campaign",
                               args=["--cases", "case4", "--solve_budget", "5", "--seed", "2", "--max_iters", "20"] + WEAK,
                               intent="first-fork fixture bad_c4_s2 with the corrected Mode A")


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
        out[f"stress/{os.path.basename(p)}"] = sha_file(p)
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
            print(f"{k:22s} {f['family']}  {f['driver']:8s} {' '.join(f['args'])}")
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

    fx = FIXTURES[A.fixture]
    argv_run = fx["args"] + ["--outdir", rundir] + (["--smoke"] if A.smoke else []) + extra
    manifest = dict(fixture=A.fixture, family=fx["family"], intent=fx["intent"], arm=A.arm,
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
