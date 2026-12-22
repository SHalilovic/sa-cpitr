#!/usr/bin/env python3
"""Driver for the out-of-distribution (OOD) study: the OOD variants of C2 and C5.

Runs the per-case loop of run_campaign.py for the two OOD case modules
(run_campaign.py is imported for its helpers and its CAMPAIGN_ARGS table).
The OOD cases are the unchanged problems C2 and C5 whose surrogate is trained
on a box that does NOT contain the true optimum; the optimizer starts inside
that box and has to leave it.  See case2_heat1d_ood.py / case5_burgers_ood.py
for the geometry.

    python src/run_ood.py --cases case2ood --solve_budget 5 --seed 0 --ood_train_hi 3 3 --max_iters 20
    python src/run_ood.py --cases case5ood --solve_budget 0 --seed 0 --train_rad 0.03
    python src/run_ood.py --cases case2ood --frozen_surrogate --seed 0

The event-layer rules (R1) budget-before-abstention and (R2) demand-aware
state anchor are selected with --abstain_policy budget_first|legacy and
--ej_policy demand|legacy (defaults: budget_first, demand; 'legacy' is the
rule used by the main campaign).

Per-case configuration is read exactly as run_campaign.py reads it: the OOD
module's own __main__ block (flags, set_defaults, constructor argument) via
sa_cpitr/case_config.py, plus the campaign arguments of the PARENT case
(run_campaign.CAMPAIGN_ARGS['case2'] / ['case5']) so that a run is configured
as the parent case is in the campaign (gap target, probe rounds).  The
command line always wins.

Result folders are named after the case (`case2_heat1d_ood`,
`case5_burgers_budget_gap_ood`), so they never collide with the
in-distribution results, and the case names keep the case2/case5 prefix, so
the solver-assisted layer picks the right reference solver and the analysis
the right reference optimum.  A summary of all cases goes to
<outdir>/ood_report.json.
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

# OOD key -> (module, parent campaign key)
OOD_MODULES = {
    "case2ood": ("case2_heat1d_ood", "case2"),
    "case5ood": ("case5_burgers_ood", "case5"),
}


def main(argv=None):
    import run_campaign as campaign              # helpers + campaign table only
    from cpitr_core import apply_smoke
    from sa_cpitr.case_config import read_case_config
    from sa_cpitr.run_hybrid import hybrid_parser, run_sa_cpitr

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--cases", nargs="*", default=list(OOD_MODULES))
    pre.add_argument("--outdir", default="runs/ood")
    pre.add_argument("--no_campaign_args", action="store_true",
                     help="ignore the parent case's CAMPAIGN_ARGS")
    known, rest = pre.parse_known_args(argv)

    root_out = known.outdir
    os.makedirs(root_out, exist_ok=True)
    results, t0 = {}, time.time()

    for key in known.cases:
        if key not in OOD_MODULES:
            raise SystemExit(f"unknown OOD case '{key}'; choose from "
                             f"{sorted(OOD_MODULES)}")
        mod_name, parent = OOD_MODULES[key]
        cfg = read_case_config(mod_name, HERE)
        pr = hybrid_parser(key, root_out)
        cfg.apply(pr)
        argv_case = ([] if known.no_campaign_args
                     else list(campaign.CAMPAIGN_ARGS.get(parent, []))) + list(rest)
        args, unknown = pr.parse_known_args(argv_case)
        args = apply_smoke(args)
        if unknown:
            print(f"[{key}] note: options not defined for this case are "
                  f"ignored: {' '.join(unknown)}", flush=True)

        mod = importlib.import_module(mod_name)
        cls = campaign._find_case_class(mod)
        case = cfg.build(cls, args)
        args.outdir = os.path.join(root_out, case.name)

        print("\n" + "=" * 78)
        print(f"  {case.name}   budget={args.solve_budget} "
              f"roles={args.roles} triggers={args.triggers} "
              f"frozen={bool(getattr(args, 'frozen_surrogate', False))}")
        print("  config: " + "  ".join(
            f"{k}={getattr(args, k)}" for k in campaign.ECHO_KEYS if hasattr(args, k)))
        print("  ood:    " + "  ".join(
            f"{k}={getattr(args, k)}" for k in
            ("ood_train_hi", "ood_bounds", "ood_big_hi", "train_rad")
            if hasattr(args, k)))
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

    with open(os.path.join(root_out, "ood_report.json"), "w") as fh:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "args"}
                   for k, v in results.items()}, fh, indent=2, default=float)

    print("\n" + "=" * 118)
    print(f"{'case':28s}{'status':30s}{'cert':>5s}{'anch':>5s}{'bound':>11s}"
          f"{'chi':>11s}{'solv':>5s}{'modeA':>6s}{'d_ref':>10s}{'sec':>8s}")
    print("-" * 118)
    for key, s in results.items():
        sa = s.get("sa", {}) or {}
        val = s.get("validation", {}) or {}
        print(f"{str(s.get('case', key))[:27]:28s}"
              f"{str(s.get('status', ''))[:29]:30s}"
              f"{'yes' if s.get('terminal_certificate') else 'no':>5s}"
              f"{'yes' if s.get('terminal_certificate_anchored') else '-':>5s}"
              f"{(s.get('returned_bound') or float('nan')):11.3e}"
              f"{(s.get('chi_final') or float('nan')):11.3e}"
              f"{int(sa.get('solves_spent', 0) or 0):5d}"
              f"{len(sa.get('mode_A_iters', []) or []):6d}"
              f"{float(val.get('dist_to_ref', val.get('abs_A_error', float('nan')))):10.3e}"
              f"{(s.get('wall_seconds') or 0):8.0f}")
    print("-" * 118)
    print(f"wall {(time.time() - t0) / 3600:.2f} h")
    return results


if __name__ == "__main__":
    main()
