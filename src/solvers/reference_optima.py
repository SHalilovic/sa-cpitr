#!/usr/bin/env python3
"""Reference optima c*_ref of C1-C6 by classical solver-in-the-loop optimization.

This is not part of SA-CPITR.  It gives, per case,

  * the reference optimum c*_ref used as ground truth (distance of the
    returned controls to the optimum, exact objective at the optimum), and
  * the cost yardstick of the paper: the number of PDE solves a classical
    optimizer spends, where every objective/gradient evaluation costs one
    state solve plus p tangent solves.

The problem constants (alpha, nu, D, ...) are read from a logged run of the
case with the same function the solver-assisted layer uses to configure its
anchors (`sa_cpitr.hybrid_cert.solver_kwargs_from_args`), so the reference
problem is exactly the problem the runs optimize.  The optimizer is SciPy's
SLSQP (ftol 1e-14) started once from the case's own c0, the same start as the
runs; the solve counts refer to this single start.  `--landscape K` adds K-1
random starts and only reports whether a better basin was found.

    python src/solvers/reference_optima.py --out results/reference_optima.json
    python src/solvers/reference_optima.py --cases case2 case5 --landscape 10 --out results/ref.json

The file shipped in this folder, `solvers/reference_optima.json`, is the
output used in the paper; the script refuses to overwrite an existing file
unless --force is given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from solvers.cases import ALL_CASES                                  # noqa: E402

# Logged runs whose summary.json provides the problem constants of each case.
DEFAULT_RUN_ROOTS = [os.path.join(ROOT, "data", "campaign", "cpitr"),
                     os.path.join(ROOT, "data", "campaign", "sa_cpitr")]


def _hybrid_cert_bits():
    """RESOLUTION_LADDER and solver_kwargs_from_args without importing torch.

    `import sa_cpitr` also imports the trust-region loop (and therefore
    torch); this script needs numpy/scipy only, so fall back to loading
    sa_cpitr/hybrid_cert.py directly from its path."""
    try:
        from sa_cpitr.hybrid_cert import (RESOLUTION_LADDER,
                                          solver_kwargs_from_args)
        return RESOLUTION_LADDER, solver_kwargs_from_args
    except Exception:                                           # noqa: BLE001
        import importlib.util
        path = os.path.join(SRC, "sa_cpitr", "hybrid_cert.py")
        spec = importlib.util.spec_from_file_location("_hybrid_cert", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.RESOLUTION_LADDER, mod.solver_kwargs_from_args


RESOLUTION_LADDER, solver_kwargs_from_args = _hybrid_cert_bits()


class SolveCounter:
    """Objective and gradient of a reference case, counting the PDE solves."""

    def __init__(self, case):
        self.case = case
        self.n_state = 0
        self.n_tangent = 0

    def fun_and_grad(self, c):
        f = self.case.state(c)
        self.n_state += 1
        t = self.case.tangents(c, f)
        self.n_tangent += self.case.p
        zero = (0.0, 0.0) if self.case.name.startswith("case4") else 0.0
        zj = [(0.0, 0.0)] * self.case.p if self.case.name.startswith("case4") \
            else np.zeros(self.case.p)
        out = self.case.assemble(f, t, c, zero, zj)
        return float(out["J"]), np.asarray(out["g"], float)


class _Args:
    """Expose a summary's stored argparse namespace as attributes."""

    def __init__(self, d):
        self.__dict__.update(d or {})


def find_summary(case_key: str, roots):
    """First summary.json below `roots` that belongs to `case_key`."""
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dp, _dn, fn in sorted(os.walk(root)):
            if "summary.json" not in fn:
                continue
            path = os.path.join(dp, "summary.json")
            try:
                S = json.load(open(path))
            except Exception:                                   # noqa: BLE001
                continue
            name = str(S.get("case", ""))
            # the out-of-distribution variants change the training box only
            if name.startswith(case_key) and not name.endswith("_ood") and S.get("args"):
                return path
    return None


def constants_for(case_key: str, roots, verbose=True):
    """(solver kwargs, source) for the reference case of `case_key`."""
    path = find_summary(case_key, roots)
    if path is None:
        if verbose:
            print(f"[{case_key}] no run summary found under {roots}; "
                  f"using the constructor defaults of solvers/cases.py", flush=True)
        return {}, "constructor defaults"
    S = json.load(open(path))
    kw = solver_kwargs_from_args(case_key, _Args(S.get("args")))
    # level-0 mesh of the anchor ladder (= the constructor defaults), stated
    # explicitly so that the resolution is recorded in the output
    kw.update(RESOLUTION_LADDER.get(case_key, [{}])[0])
    return kw, os.path.relpath(path, ROOT)


def solve_reference(case_key: str, kw: dict, n_starts: int = 1, seed: int = 0,
                    maxiter: int = 300, verbose: bool = True) -> dict:
    """SLSQP from c0 on the reference case built with `kw` (+ optional landscape)."""
    case = ALL_CASES[case_key](**kw)
    cons = case.constraints()
    bounds = case.bounds

    def run_from(x0, counter):
        return minimize(counter.fun_and_grad, np.asarray(x0, float), jac=True,
                        method="SLSQP", bounds=bounds, constraints=cons,
                        options={"maxiter": maxiter, "ftol": 1e-14})

    # single start from c0: the optimum and the solve count
    ctr = SolveCounter(case)
    t0 = time.time()
    best = run_from(np.asarray(case.c0, float), ctr)
    dt = time.time() - t0
    J_opt, g_opt = ctr.fun_and_grad(best.x)      # one extra evaluation, counted

    if bounds is not None:
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        proj = np.clip(best.x - g_opt, lo, hi)
    else:
        proj = best.x - g_opt
    chi = float(np.linalg.norm(proj - best.x))

    out = dict(
        case=case_key, p=int(case.p),
        note=("constants taken from a logged run of the case; c_ref and the "
              "solve counts are from one SLSQP start at c0; chi_unit_step is "
              "the projected-gradient criticality with respect to the box only "
              "and is a diagnostic where other constraints are active"),
        constants=dict(kw),
        c_ref=[float(v) for v in best.x], J_ref=float(J_opt),
        grad_norm=float(np.linalg.norm(g_opt)), chi_unit_step=chi,
        success=bool(best.success), message=str(best.message),
        n_iter=int(best.nit),
        n_state_solves=ctr.n_state, n_tangent_solves=ctr.n_tangent,
        n_starts=1, wall_seconds=round(dt, 2),
    )

    # optional landscape check: reported separately, never replaces c_ref
    if n_starts > 1:
        rng = np.random.default_rng(seed)
        ctr2 = SolveCounter(case)
        best_extra, t1 = None, time.time()
        for _ in range(n_starts - 1):
            if bounds is None:
                x0 = rng.normal(scale=1.0, size=case.p)
            else:
                lo = np.array([b[0] for b in bounds])
                hi = np.array([b[1] for b in bounds])
                x0 = lo + (hi - lo) * rng.random(case.p)
            res = run_from(x0, ctr2)
            if best_extra is None or res.fun < best_extra.fun:
                best_extra = res
        J_extra = float(ctr2.fun_and_grad(best_extra.x)[0])
        out.update(landscape_n_starts=int(n_starts),
                   landscape_best_J=J_extra,
                   landscape_better_than_c0_start=bool(J_extra < J_opt - 1e-12),
                   landscape_dist_to_c_ref=float(
                       np.linalg.norm(np.asarray(best_extra.x) - best.x)),
                   landscape_wall_seconds=round(time.time() - t1, 2))
    if verbose:
        extra = ""
        if n_starts > 1:
            extra = (f"  | landscape({n_starts}) best J={out['landscape_best_J']:.6e}"
                     + ("  better basin found" if out["landscape_better_than_c0_start"]
                        else "  no better basin"))
        print(f"[{case_key}] J*={out['J_ref']:.6e}  |c|^2={float(best.x @ best.x):.4f}  "
              f"|g|={out['grad_norm']:.2e}  solves: {ctr.n_state} state / "
              f"{ctr.n_tangent} tangent  ({dt:.1f}s){extra}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", nargs="*", default=list(ALL_CASES))
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUN_ROOTS,
                    help="folders searched for a summary.json of each case "
                         "(default: the logged campaign runs in data/campaign)")
    ap.add_argument("--out", required=True,
                    help="output JSON (refused if it exists, see --force)")
    ap.add_argument("--landscape", type=int, default=1,
                    help="total number of starts for the landscape check (1 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="allow overwriting --out")
    A = ap.parse_args(argv)

    if os.path.exists(A.out) and not A.force:
        sys.exit(f"{A.out} exists; choose another --out or pass --force")
    res = {}
    for k in A.cases:
        kw, src = constants_for(k, A.runs)
        print(f"[{k}] constants {kw or '(defaults)'} from {src}", flush=True)
        rec = solve_reference(k, kw, n_starts=A.landscape, seed=A.seed)
        rec["constants_source"] = src
        res[k] = rec
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    with open(A.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {A.out}")
    return res


if __name__ == "__main__":
    main()
