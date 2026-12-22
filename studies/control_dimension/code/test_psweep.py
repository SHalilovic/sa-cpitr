#!/usr/bin/env python3
"""Checks of the p-sweep package before any GPU time is spent.

  --unit    inputs and hashes; resolved arguments against all 21 September runs at p <= 16; job
            table, memory estimates and the selection rule; registration of the p-mode case; the
            September defect and its fix; anchored certificates of a known network (exact solution
            plus a perturbation that satisfies the boundary and initial conditions) checked against
            the closed form of the problem for p = 4, 8, 16, with state anchors (R1) and gradient
            anchors (R2), at the anchor and at a nearby control; the monitor; cost of one anchored
            certificate.
  --pilot   short runs of the driver: a calibration job, an SA job that spends solves, a
            capacity job with a synthetic selection file (tiny budgets; CPU is enough).
  --queue   the work queue with the provenance runner: two sessions in parallel, claims,
            manifests (tools/validate_manifest.py), restart, memory gating.
  --tools   psweep_select.py on synthetic calibration folders, psweep_status.py, psweep_requeue.py.

    python test_psweep.py --revised $SACPITR_REVISED --unit --pilot --queue --root <project root> \\
        --work <new folder inside the project root> [--device cuda] --report <new file>
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import psweep_jobs as PJ                                                   # noqa: E402

LINES, FAILS = [], []
SMALL = ["--width", "32", "--n_col", "256", "--offline_epochs", "200", "--refine_epochs", "30"]


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def check(name, ok, detail=""):
    say(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)
    return ok


# ------------------------------------------------------------- closed form
D = 0.1


def a_star(p):
    import numpy as np
    return 5.0 / np.arange(1, p + 1, dtype=float)


def G_diag(p):
    import numpy as np
    k = np.arange(1, p + 1, dtype=float)
    lk = D * (k * np.pi) ** 2
    integ = 1.0 - 2.0 * (1.0 - np.exp(-lk)) / lk + (1.0 - np.exp(-2.0 * lk)) / (2.0 * lk)
    return 0.5 * integ / lk ** 2


def J_exact(c):
    import numpy as np
    c = np.asarray(c, float)
    return float(np.sum(G_diag(c.size) * (c - a_star(c.size)) ** 2))


def g_exact(c):
    import numpy as np
    c = np.asarray(c, float)
    return 2.0 * G_diag(c.size) * (c - a_star(c.size))


# --------------------------------------------------------------- unit tests
def unit(A):
    import numpy as np
    import torch
    import psweep_run as R

    say("== inputs")
    rec = R.check_inputs(A.revised)
    check("revised supplement matches REVISED_FILES.json; psweep_src equals the September files", True,
          ", ".join(sorted(rec["files"])))
    src = os.path.join(A.revised, "src")
    sys.path.insert(0, R.PSWEEP_SRC)
    sys.path.insert(0, src)
    from sa_cpitr import hybrid_cert as hc
    orig_eval = hc._eval_anchor_on_grid
    R.register(first_fatal=True)

    say("== resolved arguments against the September runs")
    sept = json.load(open(os.path.join(PKG, "results", "september_runs.json")))
    nd = 0
    for k, v in sorted(sept.items()):
        argv = ["--p", str(v["p"]), "--width", "64", "--n_col", "1024", "--offline_epochs", "6000",
                "--solve_budget", str(v["args"]["solve_budget"]), "--seed", str(v["seed"])]
        with contextlib.redirect_stdout(io.StringIO()):
            case, args, _, _ = R.build(argv, os.path.join(A.work_tmp, "args_" + k))
        new = vars(args)
        diff = {kk for kk in set(v["args"]) | set(new) if kk != "outdir" and v["args"].get(kk) != new.get(kk)}
        nd += bool(diff)
        if diff:
            say(f"   {k}: {sorted(diff)}")
    check("resolved arguments equal those of all 21 September runs at p <= 16 (outdir excepted)", nd == 0,
          f"{len(sept)} runs, {nd} differ")
    fj = {j["id"]: j for j in PJ.fix_jobs()}
    ok = True
    for jid, j in fj.items():
        s = sept.get(f"p{j['p']:02d}_base_s{j['seed']}")
        with contextlib.redirect_stdout(io.StringIO()):
            _, args, _, _ = R.build(j["argv"], os.path.join(A.work_tmp, "fix_" + jid))
        d = {kk for kk in s["args"] if kk not in ("outdir", "solve_budget") and s["args"][kk] != vars(args).get(kk)}
        ok &= (not d) and args.solve_budget == 5
    check("every step-2 job resolves to the September configuration with solve budget 5", ok)

    say("== job table, memory, selection rule")
    J = PJ.all_jobs()
    check("28 jobs (9 fix, 19 calibration); night-1 order lists each once",
          len(J) == 28 and len(PJ.night1_order()) == 28)
    check("largest memory estimate of night 1 below 11 GB", max(j["mem_gb"] for j in J.values()) < 11,
          f"{max(j['mem_gb'] for j in J.values())} GB")
    # synthetic calibration: reference eta_g = 1, eta_J = 1 (median of 0.9, 1.0, 1.3)
    base = {f"cal_p04_{PJ.cfg_tag(PJ.SEPT)}_s{s}": dict(eta_g_final=v, eta_J_final=v, offline_seconds=60.0)
            for s, v in zip(PJ.SEEDS, (0.9, 1.0, 1.3))}

    def synth(vals):
        d = dict(base)
        for p in PJ.CAL_P:
            for c, (g, j) in zip(PJ.CAL_GRID, vals[p]):
                d[f"cal_p{p:02d}_{PJ.cfg_tag(c)}_s0"] = dict(eta_g_final=g, eta_J_final=j, offline_seconds=100.0)
        return d
    vals = {8: [(5, 5), (2, 0.5), (0.9, 0.95), (0.5, 0.5), (3, 3), (3, 3), (3, 3), (0.1, 0.1)],
            16: [(9, 9), (8, 8), (7, 7), (6, 6), (5, 5), (4, 2), (2, 4), (5, 5)]}
    sel = PJ.select_capacity(synth(vals))
    ok = (sel["reference"]["eta_g"] == 1.0 and sel["chosen"]["8"]["job"] == "cal_p08_w64_n4096_e6000_s0"
          and sel["chosen"]["8"]["target_reached"] and sel["chosen"]["16"]["job"] == "cal_p16_w128_n1024_e24000_s0"
          and not sel["chosen"]["16"]["target_reached"])
    check("selection rule: first configuration in cost order with r <= 1, else the smallest r (earlier on ties)", ok,
          f"p8 -> {sel['chosen']['8']['job']}, p16 -> {sel['chosen']['16']['job']}")
    cj = PJ.cap_jobs(sel)
    check("capacity jobs from a selection: 12 jobs, both arms, three seeds",
          len(cj) == 12 and sorted({j["solve_budget"] for j in cj}) == [0, 5])

    say("== registration of the p-mode case")
    from sa_cpitr.hybrid_cert import (AnchorStore, HybridCase, case_key_of, solver_kwargs_from_args)
    from sa_cpitr.ledger import SolveLedger, GainDiscipline
    from sa_cpitr.probes import get_probe, probe_heat
    from solvers_pmodes import C2Heat1DP
    with contextlib.redirect_stdout(io.StringIO()):
        case, args, _, _ = R.build(["--p", "8", "--solve_budget", "5"], os.path.join(A.work_tmp, "reg"))
    key = case_key_of(case.name)
    kw = solver_kwargs_from_args(key, args)
    st = AnchorStore(key, SolveLedger(budget=5), GainDiscipline(theta=0.5), case_kwargs=kw, verbose=False)
    check("case key c2p, solver C2Heat1DP with p = 8 and D = 0.1, probe of case 2",
          key == "c2p" and isinstance(st.sol, C2Heat1DP) and st.sol.p == 8 and st.sol.D == 0.1
          and get_probe(key) is probe_heat, f"kwargs {kw}")

    say("== the September defect and the fix")
    from solvers.anchors import make_anchor
    sol = C2Heat1DP(p=4, nq=120)
    a = make_anchor(sol, np.full(4, 2.0), role="R2")
    try:
        orig_eval(sol, a)
        check("unpatched evaluation fails for C2Heat1DP (the September defect)", False)
    except AttributeError as exc:
        check("unpatched evaluation fails for C2Heat1DP (the September defect)", True, str(exc))
    v = hc._eval_anchor_on_grid(sol, a)
    ok = (v["u"].shape == sol.X.shape and len(v["W"]) == 4
          and np.array_equal(v["u"], a.state.u(sol.X, sol.Tt))
          and all(np.array_equal(v["W"][j], a.tangents[j].u(sol.X, sol.Tt)) for j in range(4)))
    check("patched evaluation: state and tangents on the solver's space-time grid", ok)

    say("== anchored certificates against the closed form")
    dev = torch.device(A.device)

    class Perturbed(torch.nn.Module):
        """exact state + eps * x(1-x) t cos(3 pi t) (1 + sum_k a_k A_k): zero on x = 0, 1 and at t = 0."""

        def __init__(self, p, eps):
            super().__init__()
            self.p, self.eps = p, eps
            self.scale = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
            self.register_buffer("a", 0.02 * torch.cos(torch.arange(1, p + 1, dtype=torch.float64)))

        def forward(self, xt, A):
            import case2_heat1d_pmodes as cm
            x, t = xt[:, 0:1], xt[:, 1:2]
            pert = x * (1 - x) * t * torch.cos(3 * math.pi * t) * (1 + A @ self.a.view(-1, 1))
            return cm.s_exact(xt, A, D) + self.scale * self.eps * pert

    def run_case(p, eps, anchor_role, anchor_offset):
        with contextlib.redirect_stdout(io.StringIO()):
            case, args, _, _ = R.build(["--p", str(p), "--solve_budget", "5"], os.path.join(A.work_tmp, f"ac{p}"))
            case.build_net(args, dev)
        net = Perturbed(p, eps).to(dev)
        st = AnchorStore("c2p", SolveLedger(budget=5), GainDiscipline(theta=0.5),
                         case_kwargs=solver_kwargs_from_args("c2p", args), verbose=False)
        hcase = HybridCase(case, st, probe_heat, verbose=False)
        c = np.linspace(1.0, 3.0, p)
        cq = c + anchor_offset
        hcase.register(cq)
        s0 = hcase.certify(net, cq, args)                       # no anchor yet: surrogate certificate
        st.add(c, anchor_role, 0)
        t0 = time.time()
        s1 = hcase.certify(net, cq, args)
        dt = time.time() - t0
        return s0, s1, J_exact(cq), g_exact(cq), dt, hcase

    R.MON.update(attempts=0, skips=0, anchored=0, first_skip=None, last_skip=None)
    cases = (("R2", 0.0, True), ("R2", 1e-6, True), ("R2", 1e-2, False), ("R1", 0.0, True))
    for p in (4, 8, 16):
        for role, off, must_sharpen in cases:
            s0, s1, Jx, gx, dt, hcase = run_case(p, 1e-3, role, off)
            eJ = abs(s1["J_theta"] - Jx)
            eg = float(np.linalg.norm(np.asarray(s1["g"]) - gx))
            valid = eJ <= s1["eta_J"] and eg <= s1["eta_g"]
            valid0 = abs(s0["J_theta"] - Jx) <= s0["eta_J"] and float(np.linalg.norm(np.asarray(s0["g"]) - gx)) <= s0["eta_g"]
            dominance = s1["eta_J"] <= s0["eta_J"] and s1["eta_g"] <= s0["eta_g"]
            if not must_sharpen:
                sharp = True
            elif role == "R2":
                sharp = s1["anchored"] and s1["eta_J"] < s0["eta_J"] and s1["eta_g"] < s0["eta_g"]
            else:
                sharp = (s1["anchored"] and s1["eta_J"] <= 0.5 * s0["eta_J"] and s1["eta_g"] == s0["eta_g"])
            what = ("valid and sharpened" + (" (eta_J by >= 2x, eta_g unchanged: R1 gain discipline passes)"
                                             if role == "R1" else "")) if must_sharpen else \
                "valid, never looser (an anchor 1e-2 away pays the load difference in M_S)"
            check(f"p={p:2d} {role} anchor, query offset {off:g}: {what}", valid and valid0 and dominance and sharp,
                  f"eta_J {s0['eta_J']:.2e} -> {s1['eta_J']:.2e} (true {eJ:.2e}); eta_g {s0['eta_g']:.2e} -> "
                  f"{s1['eta_g']:.2e} (true {eg:.2e}); anchored {s1['anchored']}; {dt:.1f} s")
    check("monitor: every anchored request evaluated, none skipped",
          R.MON["skips"] == 0 and R.MON["attempts"] == 12 and R.MON["anchored"] >= 9, json.dumps(R.MON))

    say("== memoized tangent majorant")
    from solvers_pmodes import C2Heat1DP as Plain
    from solvers.cases import ALL_CASES
    Cached = ALL_CASES["c2p"]
    for p in (4, 16):
        cpt = np.linspace(1.0, 3.0, p)
        sp, sc_ = Plain(p=p, nq=120), Cached(p=p, nq=120)
        ap_, ac_ = make_anchor(sp, cpt, "R2"), make_anchor(sc_, cpt, "R2")
        same_anchor = ap_.delta_a == ac_.delta_a and np.array_equal(ap_.delta_a_j, ac_.delta_a_j)
        q = cpt + 0.01
        mvp = [sp.M_V(ap_.tangents[j], q, ap_.state, 0.3, j) for j in range(p)]
        mvc = [sc_.M_V(ac_.tangents[j], q, ac_.state, 0.3, j) for j in range(p)]
        mvc2 = [sc_.M_V(ac_.tangents[j], cpt, None, 0.0, j) for j in range(p)]
        check(f"p={p}: memoized M_V equals the plain M_V bit for bit (anchor creation and later requests)",
              same_anchor and mvp == mvc == mvc2 and len(sc_._mv_cache) == p)

    say("== the monitor detects the defect")
    hc._eval_anchor_on_grid, patched = orig_eval, hc._eval_anchor_on_grid
    try:
        R.MON.update(attempts=5, skips=0, anchored=0, first_skip=None, last_skip=None)
        with contextlib.redirect_stdout(io.StringIO()):
            s0, s1, *_ = run_case(4, 1e-3, "R2", 0.0)
        later = R.MON["skips"] == 1 and not s1["anchored"]
        R.MON.update(attempts=0, skips=0, anchored=0, first_skip=None, last_skip=None)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                run_case(4, 1e-3, "R2", 0.0)
            first = False
        except RuntimeError:
            first = True
        check("with the unpatched evaluation: a later failure is counted, the first one stops the run",
              later and first)
    finally:
        hc._eval_anchor_on_grid = patched
        R.MON.update(attempts=0, skips=0, anchored=0, first_skip=None, last_skip=None)


# --------------------------------------------------------------- pilot runs
def run_driver(A, job, out, extra=(), selection=None):
    cmd = [sys.executable, os.path.join(HERE, "psweep_run.py"), "--job", job, "--revised", A.revised,
           "--outdir", out, "--threads", "2", "--smoke"] + list(extra)
    if selection:
        cmd += ["--selection", selection]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=A.cuda_visible))
    log = out + ".log"
    with open(log, "w") as fh:
        fh.write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    return r.returncode, time.time() - t0, log


def pilot(A):
    say("== pilot runs (smoke budgets)")
    w = A.work_pilot
    small = ["--width", "32", "--n_col", "256", "--offline_epochs", "300"]
    rc, dt, log = run_driver(A, "cal_p04_w64_n1024_e6000_s0", os.path.join(w, "cal_p04"), small)
    S = json.load(open(os.path.join(w, "cal_p04", PJ.CASE_DIR, "summary.json"))) if rc == 0 else {}
    ok = (rc == 0 and S.get("iters") == 0 and math.isfinite(S.get("eta_g_final", float("nan")))
          and math.isfinite(S.get("eta_J_final", float("nan"))) and S.get("eta_g_probe") is not None
          and "true_state_L2Q" in (S.get("validation") or {}))
    check("calibration job: trains, certifies at c0, probe value and validation present, no iteration", ok,
          f"{dt:.0f} s, eta_g {S.get('eta_g_final')}, eta_J {S.get('eta_J_final')}, probe {S.get('eta_g_probe')}")

    for p, extra in ((4, ["--max_iters", "6"] + small), (8, ["--max_iters", "6"] + small)):
        out = os.path.join(w, f"sa_p{p:02d}")
        rc, dt, log = run_driver(A, f"fix_p{p:02d}_sa_s0", out, extra)
        txt = open(log).read()
        rm = json.load(open(os.path.join(out, "run_manifest.json"))) if os.path.exists(os.path.join(out, "run_manifest.json")) else {}
        S = json.load(open(os.path.join(out, PJ.CASE_DIR, "summary.json"))) if os.path.exists(os.path.join(out, PJ.CASE_DIR, "summary.json")) else {}
        mon = rm.get("anchor_monitor", {})
        sa = S.get("sa") or {}
        check(f"SA job p={p} (smoke, 6 iterations): completes, loop from the revised src, no anchored "
              "certificate skipped", rc == 0 and rm.get("loop_from_revised_src") and mon.get("skips") == 0
              and "anchored certificate skipped" not in txt,
              f"{dt:.0f} s, status {S.get('status')}, solves {sa.get('solves_by_role')}, anchored "
              f"{mon.get('anchored')}/{mon.get('attempts')}, R1 gain failures {txt.count('R1 gain discipline FAILED')}, "
              f"R1 sharpened {txt.count('R1 sharpened')}")
    sel = {"chosen": {"8": {"config": dict(width=128, n_col=1024, offline_epochs=6000)},
                      "16": {"config": dict(width=64, n_col=4096, offline_epochs=6000)}}}
    sp = os.path.join(w, "selection_synthetic.json")
    json.dump(sel, open(sp, "w"))
    out = os.path.join(w, "cap_p08_base")
    rc, dt, log = run_driver(A, "cap_p08_base_s0", out, ["--max_iters", "2", "--offline_epochs", "200"], selection=sp)
    S = json.load(open(os.path.join(out, PJ.CASE_DIR, "summary.json"))) if rc == 0 else {}
    check("capacity job from a selection file: width and n_col taken from it", rc == 0 and S["args"]["width"] == 128
          and S["args"]["n_col"] == 1024 and S["args"]["solve_budget"] == 0, f"{dt:.0f} s")


# --------------------------------------------------------------- the queue
def queue(A):
    say("== work queue with the provenance runner")
    root = os.path.abspath(A.root)
    outroot = A.work_queue
    only = ["cal_p04_w64_n1024_e6000_s0", "cal_p04_w64_n1024_e6000_s1", "fix_p04_sa_s0"]
    base = [sys.executable, os.path.join(HERE, "psweep_queue.py"), "--stage", "night1", "--root", root,
            "--outroot", outroot, "--revised", A.revised, "--threads", "1", "--poll_s", "5", "--smoke",
            "--only"] + only + ["--smoke_args", " ".join(SMALL)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=A.cuda_visible)
    t0 = time.time()
    procs = [subprocess.Popen(base, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
             for _ in range(2)]
    outs = [p.communicate()[0] for p in procs]
    with open(os.path.join(outroot, "queue_sessions.log"), "w") as fh:
        fh.write("\n=====\n".join(outs))
    starts = [l for o in outs for l in o.splitlines() if "] " in l and " start " in l]
    started = sorted(l.split(" start ")[1].split()[0] for l in starts)
    check("two sessions: every job started exactly once", started == sorted(only), f"{started}, {time.time() - t0:.0f} s")
    val = os.path.join(PKG, "tools", "validate_manifest.py")
    ok = True
    for j in only:
        m = os.path.join(outroot, j, "manifest.json")
        r = subprocess.run([sys.executable, val, m, "--root", root], capture_output=True, text=True)
        mj = json.load(open(m)) if os.path.exists(m) else {}
        good = r.returncode == 0 and mj.get("run", {}).get("exit_status") == 0 and not mj.get("run", {}).get("missing_results")
        ok &= good
        if not good:
            say(f"   {j}: {r.stdout.strip()} {r.stderr.strip()[:300]}")
    check("manifests valid, runner exit 0, declared results present", ok)
    r = subprocess.run(base, capture_output=True, text=True, env=env)
    check("restart: claimed jobs are not started again", " start " not in r.stdout and "no open job left" in r.stdout)
    # memory gating: budget 2.5 GB, two jobs of 1.97 GB -> they must not overlap
    outroot2 = outroot + "_gate"
    gate = [sys.executable, os.path.join(HERE, "psweep_queue.py"), "--stage", "night1", "--root", root,
            "--outroot", outroot2, "--revised", A.revised, "--threads", "1", "--poll_s", "3", "--smoke",
            "--gpu_budget_gb", "2.5", "--only", "cal_p04_w64_n1024_e6000_s0", "cal_p04_w64_n1024_e6000_s2",
            "--smoke_args", " ".join(SMALL)]
    procs = [subprocess.Popen(gate, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
             for _ in range(2)]
    outs = [p.communicate()[0] for p in procs]
    with open(os.path.join(outroot2, "queue_sessions.log"), "w") as fh:
        fh.write("\n=====\n".join(outs))
    spans = []
    for j in ("cal_p04_w64_n1024_e6000_s0", "cal_p04_w64_n1024_e6000_s2"):
        m = json.load(open(os.path.join(outroot2, j, "manifest.json")))
        from datetime import datetime
        st = datetime.fromisoformat(m["run"]["started_at"]).timestamp()
        spans.append((st, st + m["run"]["runtime_seconds"]))
    spans.sort()
    check("memory budget: two jobs that do not fit together run one after the other",
          spans[0][1] <= spans[1][0] + 1.0 and any("none fits" in o for o in outs))

    # a closed session (SIGHUP) stops its job completely; the job can be offered again
    import signal
    outroot3 = outroot + "_signal"
    jid = "cal_p04_w64_n1024_e6000_s0"

    def qcmd(epochs):
        return [sys.executable, os.path.join(HERE, "psweep_queue.py"), "--stage", "night1", "--root", root,
                "--outroot", outroot3, "--revised", A.revised, "--threads", "1", "--poll_s", "3", "--smoke",
                "--only", jid, "--smoke_args", f"--width 32 --n_col 256 --offline_epochs {epochs}"]

    def drivers():
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()
        return [l for l in ps if "psweep_run.py" in l and os.path.basename(outroot3) in l]
    pq = subprocess.Popen(qcmd(40000), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for _ in range(300):
        time.sleep(1)
        if drivers():
            break
    time.sleep(8)
    had_driver = bool(drivers())
    pq.send_signal(signal.SIGHUP)
    out = pq.communicate(timeout=300)[0]
    time.sleep(3)
    left = drivers()
    rs = subprocess.run([sys.executable, os.path.join(HERE, "psweep_status.py"), "--outroot", outroot3],
                        capture_output=True, text=True)
    interrupted = any(l.split()[0] == jid and "interrupted" in l for l in rs.stdout.splitlines() if l.strip())
    check("a closed session stops its job: no process left, no manifest, status 'interrupted'",
          had_driver and pq.returncode == 130 and not left and interrupted
          and not os.path.exists(os.path.join(outroot3, jid, "manifest.json")),
          f"queue exit {pq.returncode}, processes left {len(left)}")
    rq = subprocess.run([sys.executable, os.path.join(HERE, "psweep_requeue.py"), "--job", jid, "--outroot", outroot3],
                        capture_output=True, text=True)
    r = subprocess.run(qcmd(300), capture_output=True, text=True, env=env)
    m = os.path.join(outroot3, jid, "manifest.json")
    ok = rq.returncode == 0 and os.path.exists(m) and json.load(open(m))["run"]["exit_status"] == 0
    check("after psweep_requeue.py the job runs again to completion", ok)
    with open(os.path.join(outroot3, "queue_sessions.log"), "w") as fh:
        fh.write(out + "\n=====\n" + rq.stdout + rq.stderr + "\n=====\n" + r.stdout + r.stderr)


def tools(A):
    """psweep_select.py on a synthetic set of calibration folders; psweep_status.py and
    psweep_requeue.py on them."""
    say("== selection, status and re-queue scripts")
    src = glob.glob(os.path.join(A.work_pilot, "cal_p04", PJ.CASE_DIR, "summary.json"))
    if not src:
        rc, _, _ = run_driver(A, "cal_p04_w64_n1024_e6000_s0", os.path.join(A.work_pilot, "cal_p04"),
                              ["--width", "32", "--n_col", "256", "--offline_epochs", "300"])
        src = glob.glob(os.path.join(A.work_pilot, "cal_p04", PJ.CASE_DIR, "summary.json"))
    S0 = json.load(open(src[0]))
    out = os.path.join(A.work, "tools_runs")
    vals = {}
    for j in PJ.cal_jobs():
        f = 1.0 if j["p"] == 4 else (0.8 if PJ.cfg_tag(j) == "w64_n4096_e6000" and j["p"] == 8 else 3.0 + j["width"] / 128)
        S = json.loads(json.dumps(S0))
        S["eta_g_final"] = 0.01 * f * (1.1 if j["seed"] == 2 else 1.0)
        S["eta_J_final"] = 0.002 * f
        S["iters"] = 0
        S["args"].update(width=j["width"], n_col=j["n_col"], offline_epochs=j["offline_epochs"], seed=j["seed"],
                         p=j["p"], solve_budget=0)
        d = os.path.join(out, j["id"], "run", PJ.CASE_DIR)
        os.makedirs(d)
        json.dump(S, open(os.path.join(d, "summary.json"), "w"))
        json.dump({"run": {"exit_status": 0, "runtime_seconds": 60.0}}, open(os.path.join(out, j["id"], "manifest.json"), "w"))
        vals[j["id"]] = f
    sel_path = os.path.join(A.work, "selection_from_tools.json")
    r = subprocess.run([sys.executable, os.path.join(HERE, "psweep_select.py"), "--outroot", out, "--out", sel_path],
                       capture_output=True, text=True)
    sel = json.load(open(sel_path)) if os.path.exists(sel_path) else {}
    ok = (r.returncode == 0 and sel.get("chosen", {}).get("8", {}).get("job") == "cal_p08_w64_n4096_e6000_s0"
          and sel["chosen"]["8"]["target_reached"] and sel["chosen"]["16"]["job"] == "cal_p16_w64_n1024_e6000_s0"
          and not sel["chosen"]["16"]["target_reached"] and "cap_p16_sa_s0" in r.stdout)
    check("psweep_select.py: reads the calibration folders, applies the rule, lists night 2", ok,
          (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "")
    r2 = subprocess.run([sys.executable, os.path.join(HERE, "psweep_select.py"), "--outroot", out, "--out", sel_path],
                        capture_output=True, text=True)
    check("psweep_select.py refuses to overwrite its output", r2.returncode != 0 and "exists" in (r2.stdout + r2.stderr))
    r = subprocess.run([sys.executable, os.path.join(HERE, "psweep_status.py"), "--outroot", out, "--selection", sel_path],
                       capture_output=True, text=True)
    check("psweep_status.py runs on finished and open jobs", r.returncode == 0 and "'done': 19" in r.stdout
          and "'open': 21" in r.stdout, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:])
    q = os.path.join(out, "_queue", "claimed", "cal_p04_w64_n1024_e6000_s1")
    os.makedirs(q)
    json.dump({"run": {"exit_status": 1}}, open(os.path.join(out, "cal_p04_w64_n1024_e6000_s1", "manifest.json"), "w"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "psweep_requeue.py"), "--job", "cal_p04_w64_n1024_e6000_s1",
                        "--outroot", out], capture_output=True, text=True)
    moved = glob.glob(os.path.join(out, "_failed", "cal_p04_w64_n1024_e6000_s1_*"))
    check("psweep_requeue.py: moves a failed job aside and releases its claim", r.returncode == 0 and moved
          and not os.path.exists(q) and not os.path.exists(os.path.join(out, "cal_p04_w64_n1024_e6000_s1")))
    r = subprocess.run([sys.executable, os.path.join(HERE, "psweep_requeue.py"), "--job", "cal_p04_w64_n1024_e6000_s0",
                        "--outroot", out], capture_output=True, text=True)
    check("psweep_requeue.py refuses a job that finished with exit 0", r.returncode != 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--revised", default=os.environ.get("SACPITR_REVISED"), required=False)
    ap.add_argument("--root", help="project root (for --queue)")
    ap.add_argument("--work", required=True, help="new folder (inside --root for --queue)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--unit", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--queue", action="store_true")
    ap.add_argument("--tools", action="store_true")
    ap.add_argument("--report", required=True)
    A = ap.parse_args()
    if os.path.exists(A.report) or os.path.exists(A.work):
        sys.exit("--report and --work must be new")
    A.revised = os.path.abspath(A.revised)
    os.makedirs(A.work)
    A.work = os.path.abspath(A.work)
    A.work_tmp = os.path.join(A.work, "tmp")
    A.work_pilot = os.path.join(A.work, "pilot")
    A.work_queue = os.path.join(A.work, "queue")
    for d in (A.work_tmp, A.work_pilot):
        os.makedirs(d)
    A.cuda_visible = "" if A.device == "cpu" else os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    if A.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.time()
    try:
        if A.unit:
            unit(A)
        if A.pilot:
            pilot(A)
        if A.queue:
            if not A.root:
                sys.exit("--queue needs --root")
            queue(A)
        if A.tools:
            tools(A)
    except Exception:                                                      # noqa: BLE001
        say(traceback.format_exc())
        FAILS.append("exception")
    say(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}  ({time.time() - t0:.0f} s)")
    with open(A.report, "w") as fh:
        fh.write("\n".join(LINES) + "\n")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
