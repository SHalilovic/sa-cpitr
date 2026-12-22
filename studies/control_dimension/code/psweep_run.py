#!/usr/bin/env python3
"""Run one job of the p-sweep (psweep_jobs.py) with the revised supplement.

The revised supplement is the folder written by modeA_revised_reruns/code/assemble_revised_supplement.py
(the submitted supplement with fix revision 2 of src/sa_cpitr/hybrid_cert.py and the final
src/sa_cpitr/run_hybrid.py); its files are used unchanged and checked against REVISED_FILES.json.
The p-mode case and its reference solver are the files of the September sweep (psweep_src/),
checked against their sha256.

The per-case loop is that of the supplement's src/run_ood.py, for the case module
case2_heat1d_pmodes with the campaign arguments of its parent case C2 (gap target 1e-2, four probe
rounds), the command line of the job last.  Options the parser does not know stop the run.

Registration of the p-mode case in the solver-assisted layer (at run time; no file changes):

  * the reference solver solvers_pmodes.C2Heat1DP under the key 'c2p', its mesh ladder
    (nq = 120, 180, as case 2), the constants it must share with the surrogate (D, p), and the
    space-time probe of case 2;
  * the evaluation of an anchor on the solver's grid.  hybrid_cert._eval_anchor_on_grid chooses the
    grid by the solver's name; the name 'c2p_heat1d' matches no branch for the space-time cases,
    falls through to the 1D branch and reads sol.x, which C2Heat1DP does not have.  The resulting
    AttributeError is caught in HybridCase.certify and the surrogate certificate is kept, so the
    September sweep never applied an anchored certificate.  Here the p-mode solver gets the
    branch of case 2 (state and tangents on sol.X, sol.Tt), the same grid on which M_S, M_V and
    the quadrature weights sol._w of C2Heat1DP are defined.

The tangent majorant of the p-mode solver is memoized per tangent field (cached_solver_class);
it depends only on the field and the mode, and the plain solver recomputes it for every anchor
tangent at every anchored request (about 15 s per request at p = 16 on one CPU core).

A monitor counts, for every certificate requested at a registered control while a valid anchor
exists, whether the anchored certificate was evaluated (HybridCase.last_diag replaced) or skipped.
The first such request failing stops the run (a failure there is systematic); later failures are
counted and reported in run_manifest.json.

    python psweep_run.py --list
    python psweep_run.py --job fix_p08_sa_s0 --revised <supplementary_code_revised> --outdir <new folder>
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

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
PSWEEP_SRC = os.path.join(PKG, "psweep_src")
# the September files, unchanged
PSWEEP_SRC_SHA = {
    "case2_heat1d_pmodes.py": "55555c10edc16b627517213b9e7d3525adcf2a28153b189f0e6b740fd09dcaea",
    "solvers_pmodes.py": "9fa32c705815c58fdc1fd1a53eb9e37a5f802b8b6503a3e643663fd1e21e0a30",
}
MON = dict(attempts=0, skips=0, anchored=0, first_skip=None, last_skip=None)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes(src):
    out = {}
    for pat in ("*.py", "sa_cpitr/*.py", "solvers/*.py", "solvers/*.json"):
        for p in sorted(glob.glob(os.path.join(src, pat))):
            out[os.path.relpath(p, src).replace(os.sep, "/")] = sha_file(p)
    return out


def check_inputs(revised):
    recp = os.path.join(revised, "REVISED_FILES.json")
    if not os.path.exists(recp):
        sys.exit(f"{revised} has no REVISED_FILES.json; assemble it with assemble_revised_supplement.py")
    rec = json.load(open(recp))
    for rel, r in rec["files"].items():
        if sha_file(os.path.join(revised, rel)) != r["revised_sha256"]:
            sys.exit(f"{rel} of the revised supplement differs from the revised file")
    for name, h in PSWEEP_SRC_SHA.items():
        if sha_file(os.path.join(PSWEEP_SRC, name)) != h:
            sys.exit(f"psweep_src/{name} differs from the file of the September sweep")
    return rec


def eval_on_space_time_grid(sol, a):
    """Anchor values on the space-time grid of the solver (the case 2 branch)."""
    out = dict(u=a.state.u(sol.X, sol.Tt))
    if a.tangents is not None:
        out["W"] = [t.u(sol.X, sol.Tt) for t in a.tangents]
    return out


def cached_solver_class():
    """C2Heat1DP with its tangent majorant memoized per tangent field.

    C2Heat1DP.M_V(tfield, c, field, mu, j) is the residual norm of tfield for the load
    sin(j pi x); it does not depend on c, field or mu.  The anchored certificate re-evaluates it for
    every anchor tangent at every request (about 15 s per request at p = 16 on one CPU core); the
    value is computed once per tangent field and j and reused, bit for bit the same number.  The
    cache holds the fields weakly, so the anchors dropped by a mesh escalation leave it."""
    import weakref
    from solvers_pmodes import C2Heat1DP

    class C2Heat1DPCached(C2Heat1DP):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._mv_cache = weakref.WeakKeyDictionary()

        def M_V(self, tfield, c, field=None, mu=0.0, j=0):
            d = self._mv_cache.setdefault(tfield, {})
            if j not in d:
                d[j] = C2Heat1DP.M_V(self, tfield, c, field, mu, j)
            return d[j]
    return C2Heat1DPCached


def register(first_fatal=True):
    """Register the p-mode case in the solver-assisted layer (see the module docstring)."""
    from solvers.cases import ALL_CASES
    from sa_cpitr import hybrid_cert as hc
    from sa_cpitr import probes as pb

    ALL_CASES["c2p"] = cached_solver_class()
    hc.CASE_KEY["c2p"] = "c2p"
    hc.RESOLUTION_LADDER["c2p"] = [dict(nq=120), dict(nq=180)]
    hc.SOLVER_ARG_MAP["c2p"] = {"diff": "D", "p": "p"}
    pb.PROBES["c2p"] = pb.probe_heat

    orig_eval = hc._eval_anchor_on_grid

    def _eval_anchor_on_grid(sol, a):
        if sol.name.startswith("c2p"):
            return eval_on_space_time_grid(sol, a)
        return orig_eval(sol, a)
    hc._eval_anchor_on_grid = _eval_anchor_on_grid

    orig_certify = hc.HybridCase.certify

    def certify(self, net, c, args):
        want = (self.store.has_usable_anchor() and not self.anchors_disabled and self._is_registered(c))
        before = self.last_diag
        out = orig_certify(self, net, c, args)
        if want:
            MON["attempts"] += 1
            if self.last_diag is before:
                MON["skips"] += 1
                MON["last_skip"] = MON["attempts"]
                if MON["first_skip"] is None:
                    MON["first_skip"] = MON["attempts"]
                print(f"[psweep] ANCHORED CERTIFICATE NOT EVALUATED (request {MON['attempts']}, "
                      f"{MON['skips']} so far)", flush=True)
                if first_fatal and MON["attempts"] == 1:
                    raise RuntimeError("the first anchored certificate of the run failed; stopping")
            elif out.get("anchored"):
                MON["anchored"] += 1
        return out
    hc.HybridCase.certify = certify


def build(job_argv, outdir, smoke=False, extra=()):
    """(case, args) exactly as src/run_ood.py builds them, for the p-mode module."""
    import importlib
    import run_campaign as campaign
    from cpitr_core import apply_smoke
    from sa_cpitr.case_config import read_case_config
    from sa_cpitr.run_hybrid import hybrid_parser

    mod_name = "case2_heat1d_pmodes"
    cfg = read_case_config(mod_name, PSWEEP_SRC)
    pr = hybrid_parser("c2p", outdir)
    cfg.apply(pr)
    argv_case = list(campaign.CAMPAIGN_ARGS["case2"]) + list(job_argv) + list(extra) + (["--smoke"] if smoke else [])
    args, unknown = pr.parse_known_args(argv_case)
    if unknown:
        raise SystemExit(f"options not defined for this case: {' '.join(unknown)}")
    args = apply_smoke(args, argv=argv_case)
    mod = importlib.import_module(mod_name)
    cls = campaign._find_case_class(mod)
    case = cfg.build(cls, args)
    args.outdir = os.path.join(outdir, case.name)
    return case, args, argv_case, cfg


def main(argv=None):
    sys.path.insert(0, HERE)
    import psweep_jobs as PJ
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job")
    ap.add_argument("--revised", default=os.environ.get("SACPITR_REVISED"))
    ap.add_argument("--outdir")
    ap.add_argument("--selection", default=os.path.join(PKG, "results", "capacity_selection.json"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="tiny budgets, pipeline check only")
    ap.add_argument("--list", action="store_true")
    A, extra = ap.parse_known_args(argv)
    jobs = PJ.all_jobs(PJ.load_selection(A.selection))
    if A.list:
        for j in jobs.values():
            print(f"{j['id']:34s} {j['stage']:4s} mem {j['mem_gb']:5.1f} GB  {' '.join(j['argv'])}")
        return 0
    if not (A.job and A.revised and A.outdir):
        ap.error("--job, --revised (or SACPITR_REVISED) and --outdir are required")
    if A.job not in jobs:
        sys.exit(f"unknown job {A.job}" + ("" if A.job.startswith(("fix", "cal")) else
                                            " (capacity jobs need results/capacity_selection.json)"))
    job = jobs[A.job]
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(A.threads)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    revised = os.path.abspath(A.revised)
    rec = check_inputs(revised)
    src = os.path.join(revised, "src")
    outdir = os.path.abspath(A.outdir)
    if os.path.exists(outdir):
        sys.exit(f"{A.outdir} exists; every run needs a new folder")
    sys.path.insert(0, PSWEEP_SRC)
    sys.path.insert(0, src)

    import numpy as np
    import torch
    torch.set_num_threads(A.threads)

    register(first_fatal=True)
    case, args, argv_case, cfg = build(job["argv"], outdir, smoke=A.smoke, extra=extra)
    from sa_cpitr.run_hybrid import run_sa_cpitr

    manifest = dict(job=job, argv_case=argv_case, extra=list(extra), smoke=A.smoke,
                    case_config=cfg.describe(), revised_files=rec["files"],
                    psweep_src_sha256=PSWEEP_SRC_SHA, package_code_sha256={
                        os.path.basename(p): sha_file(p) for p in sorted(glob.glob(os.path.join(HERE, "*.py")))},
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                    cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    threads=A.threads, PYTORCH_CUDA_ALLOC_CONF=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                    deterministic_flags="torch defaults, as in the September sweep",
                    code_sha256=code_hashes(src), start=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(outdir)
    print("\n" + "=" * 78)
    print(f"  job {job['id']}  ({job['stage']})  {case.name}  p={case.p}  budget={args.solve_budget}  "
          f"seed={args.seed}  width={args.width}  n_col={args.n_col}  offline_epochs={args.offline_epochs}  "
          f"max_iters={args.max_iters}")
    print(f"  source: {cfg.describe()}")
    print("=" * 78, flush=True)
    t0 = time.time()
    try:
        result = run_sa_cpitr(case, args)
    except SystemExit as exc:
        print(f"[psweep] ABORTED: {exc}", flush=True)
        result = dict(case=case.name, status="error:consistency")
    except Exception as exc:                                             # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[psweep] FAILED: {type(exc).__name__}: {exc}", flush=True)
        result = dict(case=case.name, status=f"error:{type(exc).__name__}")
    peak = None
    if torch.cuda.is_available():
        peak = dict(max_allocated_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                    max_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30)
    loaded = {m: getattr(sys.modules.get(m), "__file__", None)
              for m in ("sa_cpitr.run_hybrid", "sa_cpitr.hybrid_cert", "case2_heat1d_pmodes", "solvers_pmodes")}
    from_revised = all(loaded[m] and os.path.realpath(loaded[m]).startswith(os.path.realpath(src) + os.sep)
                       for m in ("sa_cpitr.run_hybrid", "sa_cpitr.hybrid_cert"))
    from_psweep = all(loaded[m] and os.path.realpath(loaded[m]).startswith(os.path.realpath(PSWEEP_SRC) + os.sep)
                      for m in ("case2_heat1d_pmodes", "solvers_pmodes"))
    status = result.get("status")
    manifest.update(wall_seconds=time.time() - t0, end=time.strftime("%Y-%m-%d %H:%M:%S"),
                    status=status, anchor_monitor=dict(MON), gpu_memory_peak=peak, modules_loaded=loaded,
                    loop_from_revised_src=from_revised, case_from_psweep_src=from_psweep,
                    resolved_args={k: v for k, v in vars(args).items()})
    with open(os.path.join(outdir, "run_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1, default=str)
    print(f"[psweep] {job['id']}: status={status}  anchored certificates: {MON['anchored']} of "
          f"{MON['attempts']} requests, {MON['skips']} not evaluated  loop from the revised src: {from_revised}  "
          f"wall={manifest['wall_seconds']:.0f}s", flush=True)
    return 1 if (str(status).startswith("error") or not from_revised or not from_psweep) else 0


if __name__ == "__main__":
    sys.exit(main())
