#!/usr/bin/env python3
"""Work queue for the p-sweep jobs: run it in as many tmux sessions as wanted; every session takes
the next job that is not yet claimed and fits the GPU memory budget, runs it under the provenance
runner, and goes on until no job is left.

Claims and the memory ledger live in <outroot>/_queue/:
  claimed/<job>/      created with mkdir (atomic): a job is started by exactly one session;
  running/<job>.json  pid, host, memory estimate and start time of a running job;
  lock/               short lock around "check the budget, claim, register".
A job starts only if the memory estimates of the running jobs (psweep_jobs.mem_gb) plus its own
stay within --gpu_budget_gb and, when nvidia-smi is available, the free GPU memory exceeds its
estimate by --gpu_margin_gb.  Entries of processes that no longer exist are ignored, so a killed
session does not block the budget.  A job whose claim exists is never started again: to repeat a
failed job, remove both <outroot>/<job>/ and <outroot>/_queue/claimed/<job>/.

Each job: tools/run_experiment.py (manifest.json with argv, sha256 of every pinned input before and
after, declared results, runtime, exit status) running psweep_run.py, which writes
<outroot>/<job>/run/ (run_manifest.json and the case folder c2p_heat1d_pmodes/).  The runner's own
console output goes to <outroot>/_queue/runner_logs/<job>.txt.

Stopping: Ctrl-C in a session, or closing it, stops the job that session runs (the runner kills
the job's processes and the session exits); the job is then 'interrupted' in psweep_status.py and
can be offered again with psweep_requeue.py.  Detach from tmux (Ctrl-b d) to leave it running.

    python psweep_queue.py --stage night1 --root <project root> --revised $SACPITR_REVISED
    python psweep_queue.py --stage night2 --root <project root> --revised $SACPITR_REVISED
    python psweep_queue.py --stage night1 ... --dry_run      # print the plan, start nothing
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shlex
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import psweep_jobs as PJ                                                   # noqa: E402

STOP = dict(signal=None)


def rel(path, root):
    r = os.path.relpath(os.path.abspath(path), root)
    return None if r.startswith("..") else r.replace(os.sep, "/")


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def gpu_free_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        if out.returncode != 0:
            return None
        tot, used = [float(v) for v in out.stdout.strip().splitlines()[0].split(",")]
        return (tot - used) / 1024.0
    except (OSError, ValueError, subprocess.SubprocessError, IndexError):
        return None


class Lock:
    def __init__(self, qdir):
        self.path = os.path.join(qdir, "lock")

    def __enter__(self):
        while True:
            try:
                os.mkdir(self.path)
                with open(os.path.join(self.path, "pid"), "w") as fh:
                    fh.write(str(os.getpid()))
                return self
            except FileExistsError:
                try:
                    pid = open(os.path.join(self.path, "pid")).read().strip()
                except OSError:
                    pid = ""
                try:
                    age = time.time() - os.stat(self.path).st_mtime
                except OSError:
                    continue
                # holder gone, or a holder that died between mkdir and writing its pid
                if (pid and not alive(pid)) or (not pid and age > 60):
                    try:
                        if pid:
                            os.remove(os.path.join(self.path, "pid"))
                        os.rmdir(self.path)
                    except OSError:
                        pass
                    continue
                time.sleep(0.5)

    def __exit__(self, *exc):
        try:
            os.remove(os.path.join(self.path, "pid"))
        except OSError:
            pass
        os.rmdir(self.path)


def running_mem(qdir):
    tot, live = 0.0, []
    for f in glob.glob(os.path.join(qdir, "running", "*.json")):
        try:
            r = json.load(open(f))
        except (OSError, ValueError):
            continue
        if alive(r["pid"]) and r.get("host") == socket.gethostname():
            tot += float(r["mem_gb"])
            live.append(r["job"])
    return tot, live


def contract_for(job, A, root, inputs):
    return dict(
        claim_id=f"psweep_v2/{job['id']}",
        mathematics=dict(
            assertion_tested=(f"p-sweep job {job['id']} ({job['stage']}): C2 with p = {job['p']} sine modes, "
                              f"solve budget {job['solve_budget']}, seed {job['seed']}, width {job['width']}, "
                              f"n_col {job['n_col']}, {job['offline_epochs']} offline epochs, revised supplement, "
                              "anchored certificates on the space-time grid of the p-mode solver"),
            coefficient_domain="IEEE double precision on CPU and GPU; modal reference solver of the p-mode case",
            conventions="certificates and tests of the revised supplement; campaign arguments of C2; "
                        "event layer at the defaults (rules R1 and R2), as in the September sweep",
            inputs=[f"job argv: {' '.join(job['argv'])}", f"stage: {job['stage']}"],
            bounds=dict(p=job["p"], seed=job["seed"], solve_budget=job["solve_budget"], threads=A.threads,
                        max_iters="0 (calibration)" if job["stage"] == "cal" else "10 (default)"),
            non_claims=["One seed and one configuration per run.",
                        "Certificates in the loop use the supplement's quadrature; exact tests are applied post hoc.",
                        "Torch default (non-enforced) determinism, as in the September sweep."]),
        execution_artifacts=inputs,
        software=[dict(name="python", version=platform.python_version())],
        randomness=dict(used=True, generator="torch and numpy generators seeded by the supplement from --seed",
                        seed=job["seed"]))


def launch(job, A, root, outroot):
    """Run one job under the provenance runner; returns the runner's exit code."""
    out_abs = os.path.join(outroot, job["id"])
    out_rel = rel(out_abs, root)
    if out_rel is None:
        sys.exit("--outroot must lie inside --root")
    driver_rel = rel(os.path.join(HERE, "psweep_run.py"), root)
    if driver_rel is None:
        sys.exit("this package must lie inside --root")
    inputs = [rel(p, root) for p in sorted(glob.glob(os.path.join(HERE, "*.py")))]
    inputs += [rel(p, root) for p in sorted(glob.glob(os.path.join(PKG, "psweep_src", "*.py")))]
    if job["stage"] == "cap":
        inputs.append(rel(A.selection, root))
    revised = os.path.abspath(A.revised)
    src = os.path.join(revised, "src")
    if rel(src, root) is not None:
        inputs.append(rel(os.path.join(revised, "REVISED_FILES.json"), root))
        for pat in ("*.py", "sa_cpitr/*.py", "solvers/*.py", "solvers/*.json"):
            inputs += [rel(p, root) for p in sorted(glob.glob(os.path.join(src, pat)))]
    if any(i is None for i in inputs):
        sys.exit("an input lies outside --root")
    run_rel = f"{out_rel}/run"
    results = [f"{run_rel}/run_manifest.json"] + [f"{run_rel}/{PJ.CASE_DIR}/{r}" for r in job["results"]]
    cdir = os.path.join(outroot, "_queue", "contracts")
    os.makedirs(cdir, exist_ok=True)
    cpath = os.path.join(cdir, f"{job['id']}.json")
    with open(cpath, "w") as fh:
        json.dump(contract_for(job, A, root, inputs), fh, indent=1)
    cmd = [sys.executable, os.path.join(PKG, "tools", "run_experiment.py"), "--root", root, "--contract", cpath,
           "--output", out_rel]
    for i in inputs:
        cmd += ["--input", i]
    for r in results:
        cmd += ["--result", r]
    cmd += ["--timeout", str(A.timeout_h * 3600), "--max-output-bytes", str(512 * 1024 * 1024),
            "--max-threads", str(A.threads), "--",
            sys.executable, driver_rel, "--job", job["id"], "--revised", revised, "--outdir", run_rel,
            "--threads", str(A.threads), "--selection", os.path.abspath(A.selection)]
    if A.smoke:
        cmd += ["--smoke"] + shlex.split(A.smoke_args)
    # The runner gets its own session, so a closed terminal (SIGHUP) or Ctrl-C reaches only this
    # process; it forwards SIGINT to the runner, which then kills the job's process group and exits.
    # Without this, a hang-up would kill the runner at once and leave the job running unrecorded.
    logdir = os.path.join(outroot, "_queue", "runner_logs")
    os.makedirs(logdir, exist_ok=True)
    with open(os.path.join(logdir, f"{job['id']}.txt"), "ab") as log:
        proc = subprocess.Popen(cmd, cwd=root, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)

        def forward(signum, frame):
            STOP["signal"] = signum
            try:
                proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
        old = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            return proc.wait()
        finally:
            for s, h in old.items():
                signal.signal(s, h)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=("night1", "night2", "list"))
    ap.add_argument("--root", required=True, help="project root (contains this package)")
    ap.add_argument("--outroot", default=None, help="default: <package>/runs")
    ap.add_argument("--revised", default=os.environ.get("SACPITR_REVISED"))
    ap.add_argument("--selection", default=os.path.join(PKG, "results", "capacity_selection.json"))
    ap.add_argument("--gpu_budget_gb", type=float, default=44.0)
    ap.add_argument("--gpu_margin_gb", type=float, default=1.0)
    ap.add_argument("--mem_scale", type=float, default=1.0,
                    help="factor on the memory estimates (psweep_jobs.mem_gb), e.g. from the peaks that "
                         "psweep_status.py shows for finished jobs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout_h", type=float, default=72.0)
    ap.add_argument("--poll_s", type=float, default=60.0)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these job ids")
    ap.add_argument("--smoke", action="store_true", help="pipeline check: tiny budgets")
    ap.add_argument("--smoke_args", default="", help="extra options for psweep_run.py in smoke mode, one string")
    ap.add_argument("--dry_run", action="store_true")
    A = ap.parse_args(argv)
    if not A.revised:
        ap.error("--revised (or SACPITR_REVISED) is required")
    root = os.path.abspath(A.root)
    outroot = os.path.abspath(A.outroot or os.path.join(PKG, "runs"))
    qdir = os.path.join(outroot, "_queue")
    for d in ("claimed", "running"):
        os.makedirs(os.path.join(qdir, d), exist_ok=True)
    sel = PJ.load_selection(A.selection)
    jobs = PJ.all_jobs(sel)
    if A.stage == "night1":
        order = PJ.night1_order()
    else:
        if sel is None:
            sys.exit(f"{A.selection} not found: run psweep_select.py after the calibration first")
        order = PJ.night2_order(sel)
    if A.only:
        bad = [j for j in A.only if j not in order]
        if bad:
            sys.exit(f"not in this stage: {bad}")
        order = [j for j in order if j in A.only]
    if A.dry_run or A.stage == "list":
        free = gpu_free_gb()
        used, live = running_mem(qdir)
        print(f"budget {A.gpu_budget_gb} GB, running estimate {used:.1f} GB ({live}), "
              f"free on the GPU: {'n/a' if free is None else f'{free:.1f} GB'}")
        for jid in order:
            j = jobs[jid]
            st = "claimed" if os.path.isdir(os.path.join(qdir, "claimed", jid)) else "open"
            print(f"  {jid:34s} {st:8s} mem {j['mem_gb'] * A.mem_scale:5.1f} GB  {' '.join(j['argv'])}")
        return 0

    session = f"{socket.gethostname()}:{os.getpid()}"
    print(f"[queue {session}] stage {A.stage}: {len(order)} jobs, budget {A.gpu_budget_gb} GB", flush=True)
    while True:
        start = None
        with Lock(qdir):
            open_jobs = [j for j in order if not os.path.isdir(os.path.join(qdir, "claimed", j))]
            if not open_jobs:
                break
            used, live = running_mem(qdir)
            free = gpu_free_gb()
            for jid in open_jobs:
                need = round(jobs[jid]["mem_gb"] * A.mem_scale, 2)
                if used + need > A.gpu_budget_gb:
                    continue
                if free is not None and free < need + A.gpu_margin_gb:
                    continue
                os.mkdir(os.path.join(qdir, "claimed", jid))
                with open(os.path.join(qdir, "running", f"{jid}.json"), "w") as fh:
                    json.dump(dict(job=jid, pid=os.getpid(), host=socket.gethostname(), mem_gb=need,
                                   start=time.strftime("%Y-%m-%d %H:%M:%S"), session=session), fh)
                start = jid
                break
        if start is None:
            print(f"[queue {session}] {time.strftime('%H:%M:%S')} {len(open_jobs)} open, none fits "
                  f"(running estimate {used:.1f} GB, free {'n/a' if free is None else f'{free:.1f}'} GB); "
                  f"waiting {A.poll_s:.0f} s", flush=True)
            time.sleep(A.poll_s)
            continue
        print(f"[queue {session}] {time.strftime('%Y-%m-%d %H:%M:%S')} start {start} "
              f"(estimate {round(jobs[start]['mem_gb'] * A.mem_scale, 2)} GB)", flush=True)
        try:
            rc = launch(jobs[start], A, root, outroot)
        finally:
            try:
                os.remove(os.path.join(qdir, "running", f"{start}.json"))
            except OSError:
                pass
        try:
            print(f"[queue {session}] {time.strftime('%Y-%m-%d %H:%M:%S')} done  {start}: runner exit {rc}",
                  flush=True)
        except OSError:
            pass
        if STOP["signal"] is not None:
            try:
                print(f"[queue {session}] stopped by signal {STOP['signal']}: {start} was interrupted "
                      f"(python psweep_requeue.py --job {start} to offer it again)", flush=True)
            except OSError:
                pass
            return 130
        time.sleep(5)          # let the GPU memory of the finished job be released before the next check
    print(f"[queue {session}] no open job left in stage {A.stage}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
