#!/usr/bin/env python3
r"""C5-OOD -- steady viscous Burgers (p = 16, budget + equality
constraints, certified optimality gap) with the TRUE OPTIMUM OUTSIDE THE
OFFLINE-TRAINING BOX (out-of-distribution study).  Subclasses BurgersGapCase
from case5_burgers_budget_gap.py, which is used unchanged.

The problem is unchanged (same PDE, nu, target u_d = 0.30 sin(pi x),
power budget |c|^2 <= 3, mass-balance equality, box +-6, alpha = 1e-3,
same network width 128, same certificates and the same reference solver).
What differs from C5 is ONLY the offline-training distribution:

  * C5 trains on the cube  [-c_rad, c_rad]^16  with c_rad = 3, which
    contains the whole feasible set (|c| <= sqrt 3);
  * C5-OOD trains on the cube  T = [-r, r]^16  with r = --train_rad
    (default 0.10; "hard" 0.03).  The true optimum (alpha = 1e-3: the power
    constraint is ACTIVE, |c*|^2 = 3, coefficients up to |c*_k| = 0.60;
    solvers/reference_optima.json) has 14 of 16 coefficients outside T
    at r = 0.10 (distance 1.37 from T) and 15 of 16 at r = 0.03 (distance
    1.62): the forcing amplitudes the optimizer needs were never seen in
    training.
  * start  c0 = 0  (inside T, as in C5); design space unchanged (bounds
    +-6 and the two constraints -- the feasible set is already ~17x wider
    than T in every coordinate, so no enlargement is needed here).

The question is the same as for case2_heat1d_ood.py: once the iterates leave
T, is the surrogate rescued by the refinement of the trust-region loop
(per-instance PINN training at the clamped control, which needs no data), by
the anchors (mode A), or not at all; and what does the plug-in practice
(--frozen_surrogate: optimize the offline surrogate as is) return instead?
Here the certificate is CONDITIONAL (coercivity margin kappa > 0 must be
verified at every iterate): an extrapolating surrogate can also lose the
certificate altogether (eta = +inf), which is a distinct, observable failure
mode.

Diagnostics added to the validation block (flattened as val_ood_*):
ood_train_rad, ood_dist_final (Euclidean distance of the returned control
from T), ood_dist_opt (distance of c*_ref from T), ood_final_outside,
ood_n_coords_outside (how many coefficients of the returned control lie
outside [-r, r]), dist_to_ref (distance of the returned control from c*_ref).

  python src/case5_burgers_ood.py --outdir results/case5_ood [--smoke]
  python src/run_ood.py --cases case5ood --solve_budget 5 --seed 0 --train_rad 0.10 --max_iters 20
"""
import json, os
import numpy as np, torch
from cpitr_core import run_cpitr, base_parser, apply_smoke
from case5_burgers_budget_gap import BurgersGapCase

HERE = os.path.dirname(os.path.abspath(__file__))


def dist_to_cube(c, r):
    c = np.asarray(c, float)
    return float(np.linalg.norm(np.maximum(np.abs(c) - r, 0.0)))


def reference_optimum(p):
    """Reference optimum c*_ref of C5 (alpha = 1e-3, power constraint active,
    |c*|^2 = 3), read from solvers/reference_optima.json; None if it is not
    available.  Used for the OOD diagnostics only, never by the method."""
    try:
        d = json.load(open(os.path.join(HERE, "solvers", "reference_optima.json")))
        c = np.asarray(d["case5"]["c_ref"], float)
        if c.shape[0] == p:
            return c
    except Exception:                                  # noqa: BLE001
        pass
    return None


class BurgersGapOODCase(BurgersGapCase):
    name = "case5_burgers_budget_gap_ood"
    train_rad = 0.10                                   # set from --train_rad

    def build_net(self, args, device):
        self.train_rad = float(args.train_rad)
        cref = reference_optimum(self.p)
        if cref is not None:
            d_opt = dist_to_cube(cref, self.train_rad)
            n_out = int(np.sum(np.abs(cref) > self.train_rad))
            if d_opt <= 0.0:
                raise SystemExit(f"[ood] the reference optimum lies INSIDE the "
                                 f"training cube [-{self.train_rad},"
                                 f"{self.train_rad}]^{self.p}; choose a smaller "
                                 f"--train_rad")
            print(f"[ood] case5: training cube [-{self.train_rad:g},"
                  f"{self.train_rad:g}]^{self.p}, start c0=0, reference optimum "
                  f"at distance {d_opt:.3f} outside it ({n_out}/{self.p} "
                  f"coefficients outside); feasible set unchanged", flush=True)
        else:
            print(f"[ood] case5: training cube [-{self.train_rad:g},"
                  f"{self.train_rad:g}]^{self.p} (reference optimum not found "
                  f"for the OOD check)", flush=True)
        return super().build_net(args, device)

    def sample_controls(self, n, device, args):
        # the only line that makes the surrogate out of distribution: the
        # offline draws come from the small cube T, not from [-c_rad, c_rad]^p
        r = self.train_rad
        return (2 * r * torch.rand(n, self.p, device=device) - r
                ).requires_grad_(True)

    def validate(self, net, c, args, device):
        out = super().validate(net, c, args, device)
        c = np.asarray(c, float)
        r = self.train_rad
        d_fin = dist_to_cube(c, r)
        out.update(ood_train_rad=r, ood_dist_final=d_fin,
                   ood_final_outside=int(d_fin > 0.0),
                   ood_n_coords_outside=int(np.sum(np.abs(c) > r)))
        cref = reference_optimum(self.p)
        if cref is not None:
            out.update(ood_dist_opt=dist_to_cube(cref, r),
                       dist_to_ref=float(np.linalg.norm(c - cref)))
        return out


if __name__ == "__main__":
    pr = base_parser("case5_ood", "results/case5_ood")
    pr.add_argument("--p", type=int, default=16)
    pr.add_argument("--nu", type=float, default=0.20,
                    help="viscosity; larger => larger coercivity margin kappa => tighter certificate")
    pr.add_argument("--power_max", type=float, default=3.0,
                    help="|c|^2 budget; 3.0 makes the constraint ACTIVE at the optimum")
    pr.add_argument("--c_rad", type=float, default=3.0,
                    help="kept for CLI compatibility; NOT used for sampling "
                         "in the OOD case (see --train_rad)")
    pr.add_argument("--train_rad", type=float, default=0.10,
                    help="half-width r of the offline-training cube [-r,r]^p; "
                         "the reference optimum (|c*_k| up to 0.285) must lie "
                         "outside (0.10: 14/16 coefficients outside, distance "
                         "1.37; 0.03: 15/16, distance 1.62)")
    # same defaults as case5_burgers_budget_gap.py (incl. width 128)
    pr.set_defaults(delta0=1.0, n_cert=192, alpha=1e-3, width=128)
    a = apply_smoke(pr.parse_args())
    run_cpitr(BurgersGapOODCase(a.p), a)
