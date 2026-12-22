#!/usr/bin/env python3
"""SA-CPITR campaign driver: run the six test problems C1-C6 with the
solver-assisted trust-region loop and tabulate the results.

Each case is built from its module in this folder (`caseN_*.py`, on top of
the surrogate and certificate machinery in `cpitr_core.py`), with the
classical reference solvers in `solvers/` and the solver-assisted layer in
`sa_cpitr/`.

    python src/run_campaign.py --solve_budget 5                  # all six cases
    python src/run_campaign.py --solve_budget 0                  # solver-free baseline
    python src/run_campaign.py --cases case2 --solve_budget 5
    python src/run_campaign.py --cases case4 case5 --outdir runs/c45

PER-CASE CONFIGURATION.  Two layers:

  * each case module's own `__main__` block -- extra flags (--nu, --p, ...),
    `set_defaults` (width / n_cert / alpha / delta0) and the constructor
    argument -- read out of the source by `sa_cpitr/case_config.py`;
  * CAMPAIGN_ARGS below: the per-case campaign settings -- the gap target,
    the number of probe rounds and, for C4, a shorter training schedule
    (3000 offline epochs, 300 refinement epochs, at most 5 refinement rounds,
    60 L-BFGS steps).  --no_campaign_args drops this layer.

Options given on the command line are applied last and always win.  The
trust-region cap is 10 iterations for every case (the default of
`cpitr_core.py`); it can be overridden with --max_iters.  Each case writes
to <outdir>/<case name>/, and a summary of all cases goes to
<outdir>/report.json.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# case key -> module name (paper numbering C1..C6; C6 is the pointwise
# state-constrained case).  Case 5 uses the *_gap variant: it certifies
# second-order sensitivities lazily at the terminal certification, so
# certify_gap() can report an optimality gap.
CASE_MODULES = {
    "case1": "case1_poisson2d",
    "case2": "case2_heat1d",
    "case3": "case3_semilinear1d",
    "case4": "case4_wave_spline",
    "case5": "case5_burgers_budget_gap",
    "case6": "case6_state_constraint",
}

# Per-case campaign settings (not part of the case modules): gap target, probe
# rounds and, for case 4, the shorter training schedule.  The solver-free
# baseline is run with the same settings, so the runs are comparable.
CAMPAIGN_ARGS = {
    "case1": ["--gap_target", "1e-2", "--probe_rounds", "4"],
    "case2": ["--gap_target", "1e-2", "--probe_rounds", "4"],
    "case3": ["--probe_rounds", "4"],
    "case4": ["--offline_epochs", "3000", "--refine_epochs", "300",
              "--max_refine_rounds", "5", "--lbfgs_steps", "60",
              "--gap_target", "5e-2", "--probe_rounds", "2"],
    "case5": ["--probe_rounds", "4"],
    "case6": ["--gap_target", "1e-2", "--probe_rounds", "4"],
}

ECHO_KEYS = ("width", "depth", "n_cert", "alpha", "delta0", "tol", "max_iters",
             "offline_epochs", "refine_epochs", "max_refine_rounds",
             "lbfgs_steps")


def _find_case_class(mod):
    """The case modules expose exactly one concrete Case subclass."""
    from cpitr_core import Case
    best = None
    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, type) and issubclass(obj, Case) and obj is not Case:
            # the *_gap modules subclass the plain case: take the most derived
            if best is None or issubclass(obj, best):
                best = obj
    if best is None:
        raise RuntimeError(f"no Case subclass in {mod.__name__}")
    return best


def main(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--cases", nargs="*", default=list(CASE_MODULES))
    pre.add_argument("--outdir", default="runs/campaign")
    pre.add_argument("--no_campaign_args", action="store_true",
                     help="ignore CAMPAIGN_ARGS (case-module defaults only; "
                          "not the campaign configuration)")
    known, rest = pre.parse_known_args(argv)

    from cpitr_core import apply_smoke
    from sa_cpitr.case_config import read_case_config
    from sa_cpitr.run_hybrid import hybrid_parser, run_sa_cpitr

    root_out = known.outdir
    os.makedirs(root_out, exist_ok=True)
    results, t0 = {}, time.time()

    for key in known.cases:
        mod_name = CASE_MODULES[key]
        cfg = read_case_config(mod_name, HERE)
        pr = hybrid_parser(key, root_out)
        cfg.apply(pr)
        # campaign args first, user args last, so the command line always wins
        argv_case = ([] if known.no_campaign_args
                     else list(CAMPAIGN_ARGS.get(key, []))) + list(rest)
        args, unknown = pr.parse_known_args(argv_case)
        args = apply_smoke(args)
        if unknown:
            print(f"[{key}] note: options not defined for this case are "
                  f"ignored: {' '.join(unknown)}", flush=True)

        mod = importlib.import_module(mod_name)
        cls = _find_case_class(mod)
        case = cfg.build(cls, args)
        args.outdir = os.path.join(root_out, case.name)

        print("\n" + "=" * 78)
        print(f"  {case.name}   budget={args.solve_budget} "
              f"roles={args.roles} triggers={args.triggers} "
              f"r3_when={args.r3_when}")
        print("  config: " + "  ".join(
            f"{k}={getattr(args, k)}" for k in ECHO_KEYS if hasattr(args, k)))
        print(f"  source: {cfg.describe()}")
        print("=" * 78, flush=True)
        try:
            results[key] = run_sa_cpitr(case, args)
        except SystemExit as exc:                       # consistency abort
            print(f"[{key}] ABORTED: {exc}", flush=True)
            results[key] = dict(case=case.name, status="error:consistency")
        except Exception as exc:                        # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"[{key}] FAILED: {type(exc).__name__}: {exc}", flush=True)
            results[key] = dict(case=case.name,
                                status=f"error:{type(exc).__name__}")

    with open(os.path.join(root_out, "report.json"), "w") as fh:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "args"}
                   for k, v in results.items()}, fh, indent=2, default=float)

    print("\n" + "=" * 118)
    print(f"{'case':22s}{'status':30s}{'cert':>5s}{'anch':>5s}{'bound':>11s}"
          f"{'chi':>11s}{'eta_g':>11s}{'solv':>5s}{'R1/R2/R3':>10s}{'sec':>8s}")
    print("-" * 118)
    tot = 0
    for key, s in results.items():
        sa = s.get("sa", {}) or {}
        by = sa.get("solves_by_role", {}) or {}
        tot += int(sa.get("solves_spent", 0) or 0)
        print(f"{str(s.get('case', key))[:21]:22s}"
              f"{str(s.get('status', ''))[:29]:30s}"
              f"{'yes' if s.get('terminal_certificate') else 'no':>5s}"
              f"{'yes' if s.get('terminal_certificate_anchored') else '-':>5s}"
              f"{(s.get('returned_bound') or float('nan')):11.3e}"
              f"{(s.get('chi_final') or float('nan')):11.3e}"
              f"{(s.get('eta_g_final') or float('nan')):11.3e}"
              f"{int(sa.get('solves_spent', 0) or 0):5d}"
              f"{f'{by.get(chr(82)+chr(49),0)}/{by.get(chr(82)+chr(50),0)}/{by.get(chr(82)+chr(51),0)}':>10s}"
              f"{(s.get('wall_seconds') or 0):8.0f}")
    print("-" * 118)
    n = sum(1 for s in results.values() if s.get("terminal_certificate"))
    print(f"certified {n}/{len(results)}   solve events {tot}   "
          f"wall {(time.time() - t0) / 3600:.2f} h")
    print("=" * 118)
    return results


if __name__ == "__main__":
    main()
