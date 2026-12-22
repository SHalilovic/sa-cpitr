#!/usr/bin/env python3
r"""C2-OOD -- the 1D heat inverse problem of case2_heat1d.py with the
TRUE OPTIMUM OUTSIDE THE OFFLINE-TRAINING BOX (out-of-distribution study).
Subclasses HeatCase from case2_heat1d.py, which is used unchanged.

The problem is unchanged:

    s_t - D s_xx = A1 sin(pi x) + A2 sin(2 pi x),   min_A ||s - s_target||^2,
    A* = (5, 2),   D = 0.1,   same network, certificates and validation.

What differs from C2 is ONLY where the surrogate is trained and where it is
allowed to go:

  * offline training box   T = [-1, h1] x [-1, h2]   (--ood_train_hi h1 h2,
    default 3 3) -- `sample_controls` draws from T.  A* = (5, 2) lies
    OUTSIDE T (5 > h1; with the "hard" setting 2 1 also 2 > h2).
  * design space (feasible set)  B = [-1, H]^2 with H = --ood_big_hi
    (default 20, i.e. a box ~4x wider than the training box) or, with
    --ood_bounds half, the half-open set [-1, inf)^2.  Both contain A*.
  * start  c0 = (1, 1)  inside T (as in C2).

So the optimizer starts where the surrogate is trustworthy and must walk
into the region where the surrogate has never been trained.  The run then
shows whether the surrogate is rescued by the *refinement* of the
trust-region loop (per-instance PINN training at the clamped control, which
needs no data and therefore works out of distribution -- `refine_at` is
called at every trial point and at every gated centre), by the *anchors*
(mode A: the corrected model built from a solver gradient at the centre), or
not at all (abstention).  The frozen-surrogate baseline (--frozen_surrogate)
is the plug-in practice: it optimizes the untouched offline surrogate over B
and lands wherever the extrapolation says.

Everything else -- reference solver (solvers/cases.py C2Heat1D, the modal
solution is valid for every A), certificates, gates, events, logging -- is
shared with C2.  The case name keeps the `case2` prefix so the
solver-assisted layer maps it to the C2 reference solver and the analysis
to the C2 reference optimum.

Diagnostics added to the validation block (summary.json, flattened by the
analysis as val_ood_*):  ood_train_hi1/2, ood_dist_final (Euclidean
distance of the returned control from T, 0 inside), ood_dist_opt (distance
of A* from T), ood_final_outside (0/1), ood_bounds_hi.

  python src/case2_heat1d_ood.py --outdir results/case2_ood [--smoke]
  python src/run_ood.py --cases case2ood --solve_budget 5 --seed 0 --ood_train_hi 3 3 --max_iters 20
"""
import numpy as np, torch
from cpitr_core import run_cpitr, base_parser, apply_smoke
from case2_heat1d import HeatCase, A_TARGET


def dist_to_box(c, box):
    """Euclidean distance of the point c from the box (list of (lo, hi))."""
    c = np.asarray(c, float)
    lo = np.array([b[0] for b in box], float)
    hi = np.array([b[1] for b in box], float)
    return float(np.linalg.norm(np.maximum(lo - c, 0) + np.maximum(c - hi, 0)))


class HeatOODCase(HeatCase):
    name = "case2_heat1d_ood"
    # class-level placeholders; the run's flags set them in build_net (which
    # the driver calls before offline training, so sample_controls, the
    # feasible set of the inner NLP and the projected criticality all see
    # the OOD geometry from the first iterate on)
    train_box = [(-1.0, 3.0), (-1.0, 3.0)]
    bounds = [(-1.0, 20.0), (-1.0, 20.0)]
    c0 = np.array([1.0, 1.0])

    def build_net(self, args, device):
        h1, h2 = [float(v) for v in args.ood_train_hi]
        self.train_box = [(-1.0, h1), (-1.0, h2)]
        if args.ood_bounds == "half":
            self.bounds = [(-1.0, float("inf")), (-1.0, float("inf"))]
        else:
            H = float(args.ood_big_hi)
            self.bounds = [(-1.0, H), (-1.0, H)]
        self.c0 = np.array([1.0, 1.0])
        d_opt = dist_to_box(A_TARGET, self.train_box)
        if d_opt <= 0.0:
            raise SystemExit(f"[ood] the true optimum {A_TARGET.tolist()} lies "
                             f"INSIDE the training box {self.train_box}; "
                             f"choose --ood_train_hi so that it is outside")
        if dist_to_box(self.c0, self.train_box) > 0.0:
            raise SystemExit(f"[ood] the start {self.c0.tolist()} must lie "
                             f"inside the training box {self.train_box}")
        print(f"[ood] case2: training box {self.train_box}, design space "
              f"{self.bounds}, start {self.c0.tolist()}, true optimum "
              f"{A_TARGET.tolist()} at distance {d_opt:.3f} outside the box",
              flush=True)
        return super().build_net(args, device)

    def sample_controls(self, n, device, args):
        # offline training draws from the TRAINING box, not from the design
        # space (the only line that makes the surrogate out of distribution)
        lo = torch.tensor([b[0] for b in self.train_box], device=device)
        hi = torch.tensor([b[1] for b in self.train_box], device=device)
        return (lo + (hi - lo) * torch.rand(n, 2, device=device)
                ).requires_grad_(True)

    def validate(self, net, c, args, device):
        out = super().validate(net, c, args, device)
        d_fin = dist_to_box(c, self.train_box)
        out.update(ood_train_hi1=float(self.train_box[0][1]),
                   ood_train_hi2=float(self.train_box[1][1]),
                   ood_dist_final=d_fin,
                   ood_dist_opt=dist_to_box(A_TARGET, self.train_box),
                   ood_final_outside=int(d_fin > 0.0),
                   ood_bounds_hi=(float("inf") if args.ood_bounds == "half"
                                  else float(args.ood_big_hi)))
        return out


if __name__ == "__main__":
    pr = base_parser("case2_ood", "results/case2_ood")
    pr.add_argument("--diff", type=float, default=0.1)
    pr.add_argument("--ood_train_hi", type=float, nargs=2, default=[3.0, 3.0],
                    help="upper corner (h1, h2) of the offline-training box "
                         "[-1,h1]x[-1,h2]; A*=(5,2) must lie outside "
                         "(3 3: OOD in A1 only; 2 1: OOD in both)")
    pr.add_argument("--ood_bounds", choices=("big", "half"), default="big",
                    help="design space: 'big' = [-1,ood_big_hi]^2, "
                         "'half' = [-1,inf)^2 (half-open)")
    pr.add_argument("--ood_big_hi", type=float, default=20.0)
    a = apply_smoke(pr.parse_args())
    run_cpitr(HeatOODCase(), a)
