#!/usr/bin/env python3
"""Tests of sens_weight.py (torch, CPU, a few seconds; no PDE solve).

  1. the original loss and the patched loss with w = 1 are bitwise equal on random
     residuals (certificate-weighted and flat forms);
  2. with w = 0 the patched loss equals the state term alone, and its gradient with
     respect to the sensitivity residuals is zero;
  3. after install(w), the case modules of C2 and C4 use the patched function (they
     import it by name), so the offline training and the refinement see w.

Each check runs in a fresh interpreter, because install() patches modules for the
whole process.

    python test_sens_weight.py --supp <supplementary_code>
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CHECK = r'''
import sys, types, torch
sys.path.insert(0, {src!r}); sys.path.insert(0, {here!r})
import cpitr_core
orig = cpitr_core.weighted_residual_loss
torch.manual_seed(0)
r = torch.randn(500, 1, dtype=torch.float64, requires_grad=True)
rv = [torch.randn(500, 1, dtype=torch.float64, requires_grad=True) for _ in range(3)]
for flat in (False, True):
    args = types.SimpleNamespace(cert_weighted_loss=not flat)
    ref_ = orig(r, rv, args)
    import sens_weight
    sens_weight._INSTALLED.clear()
    f = sens_weight.install({w}, verbose=False)
    got = f(r, rv, args)
    cpitr_core.weighted_residual_loss = orig
    sens_weight._INSTALLED.clear()
    if {w} == 1.0:
        assert got.item() == ref_.item(), (flat, got.item(), ref_.item())
    else:
        state = orig(r, [], args) if flat else 1.0 * len(rv) * torch.mean(r**2) / torch.sqrt(torch.mean(r**2)).detach()
        assert abs(got.item() - state.item()) <= 1e-15 * abs(state.item()), (flat, got.item(), state.item())
        g = torch.autograd.grad(got, rv, allow_unused=True)
        assert all(x is None or float(x.abs().max()) == 0.0 for x in g)
print("ok")
'''

IMPORT = r'''
import sys
sys.path.insert(0, {src!r}); sys.path.insert(0, {here!r})
import sens_weight
f = sens_weight.install(0.0, verbose=False)
import case2_heat1d, case4_wave_spline
assert case2_heat1d.weighted_residual_loss is f and case4_wave_spline.weighted_residual_loss is f
print("ok")
'''


def run(code):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if r.returncode != 0 or r.stdout.strip() != "ok":
        raise SystemExit(f"FAILED\n{r.stdout}\n{r.stderr}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--supp", default=os.environ.get("SACPITR_SUPP"))
    a = ap.parse_args()
    src = os.path.join(os.path.abspath(a.supp), "src")
    run(CHECK.format(src=src, here=HERE, w=1.0))
    print("1. w = 1: patched loss bitwise equal to the supplement's loss (certificate-weighted and flat)")
    run(CHECK.format(src=src, here=HERE, w=0.0))
    print("2. w = 0: patched loss equals the state term; zero gradient with respect to the sensitivity residuals")
    run(IMPORT.format(src=src, here=HERE))
    print("3. installed before import: C2 and C4 case modules use the patched loss")
    print("OK")


if __name__ == "__main__":
    main()
