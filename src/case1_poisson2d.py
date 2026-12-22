#!/usr/bin/env python3
"""C1 -- 2D Poisson equation with a scalar control (PINN surrogate and certificates).

  Delta s = -A sin(pi x) sin(pi y)  on (0,1)^2,  s = 0 on the boundary
  min_A  J = ||s - s_goal||^2 ,  A in [1,10],  s_goal from A* = 7.5.

Certificate (solver-free): hard-BC network => pointwise residual r;
Friedrichs C_F = 1/(pi sqrt 2) gives ||e|| <= C_F^2 ||r|| =: mu0, and the
tangent equation -Delta v = sin sin gives ||v - v_true|| <= C_F^2 ||r_v||.
The state is affine in A, so the reduced Hessian is constant and is exported
for the optimality-gap certificate.  Ground truth (analytic) is used only in
validate().  The runs use this module through src/run_campaign.py; run alone
it executes the solver-free CPITR loop:

  python src/case1_poisson2d.py --outdir results/case1 [--smoke]
"""
import math, numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from cpitr_core import (Case, MLP, dgrad, l2, run_cpitr, base_parser,
                        apply_smoke, PI,
                        weighted_residual_loss)

CF = 1.0 / (PI * math.sqrt(2.0))
A_TARGET = 7.5


def s_exact(xy, a):                       # analytic solution: VALIDATION ONLY
    return a * torch.sin(PI * xy[:, 0:1]) * torch.sin(PI * xy[:, 1:2]) / (2 * PI**2)


class Net(nn.Module):
    def __init__(self, w, d):
        super().__init__(); self.mlp = MLP(3, w, d)

    def forward(self, xy, a):
        bc = xy[:, 0:1] * (1 - xy[:, 0:1]) * xy[:, 1:2] * (1 - xy[:, 1:2])
        return bc * self.mlp(torch.cat([xy, a / 10.0], 1))


class PoissonCase(Case):
    name, p = "case1_poisson2d_scalarA", 1
    basis_note = ("single scalar amplitude A on phi=sin(pi x)sin(pi y); "
                  "||phi||_L2 = 1/2, so the coefficient norm equals "
                  "2 x the L2(Omega) norm of the control -- a fixed "
                  "constant, not the identity")
    c0 = np.array([1.0]); bounds = [(1.0, 10.0)]

    def build_net(self, args, device):
        n = args.n_cert
        h = 1.0 / n
        xs = torch.linspace(h / 2, 1 - h / 2, n)
        X, Y = torch.meshgrid(xs, xs, indexing="ij")
        self.xy = torch.stack([X.flatten(), Y.flatten()], 1).to(device)
        self.goal = s_exact(self.xy, torch.full((self.xy.shape[0], 1),
                                                A_TARGET, device=device))
        self.device = device
        return Net(args.width, args.depth).to(device)

    def sample_controls(self, n, device, args):
        return (1.0 + 9.0 * torch.rand(n, 1, device=device)).requires_grad_(True)

    def _pack(self, net, xy, a):
        s = net(xy, a)
        g = dgrad(s, xy)
        lap = dgrad(g[:, 0:1], xy)[:, 0:1] + dgrad(g[:, 1:2], xy)[:, 1:2]
        phi = torch.sin(PI * xy[:, 0:1]) * torch.sin(PI * xy[:, 1:2])
        r = lap + a * phi
        v = dgrad(s, a)
        gv = dgrad(v, xy)
        lapv = dgrad(gv[:, 0:1], xy)[:, 0:1] + dgrad(gv[:, 1:2], xy)[:, 1:2]
        return s, r, v, lapv + phi

    def physics_loss(self, net, c, args, device):
        xy = torch.rand(args.n_col, 2, device=device, requires_grad=True)
        a = c.requires_grad_(True)
        _, r, _, rv = self._pack(net, xy, a)
        return weighted_residual_loss(r, [rv], args)

    def certify(self, net, c, args):
        xy = self.xy.clone().requires_grad_(True)
        a = torch.full((xy.shape[0], 1), float(np.asarray(c).ravel()[0]),
                       device=self.device, requires_grad=True)
        s, r, v, rv = self._pack(net, xy, a)
        mis = s - self.goal
        with torch.no_grad():
            nr, nrv = l2(r).item(), l2(rv).item()
            mu0, mu1 = CF**2 * nr, CF**2 * nrv
            sm, vn = l2(mis).item(), l2(v).item()
            J = torch.mean(mis**2).item()
            g = 2.0 * torch.mean(mis * v).item()
            eta_J = (2 * sm + mu0) * mu0
            eta_g = 2 * mu0 * vn + 2 * (sm + mu0) * mu1
            # Affine state => second-order sensitivities z_ij = 0, so the
            # reduced Hessian is CONSTANT: H = (Gram) + alpha*I.  Expose the
            # surrogate Hessian H_theta and its entrywise majorants E
            # (|H - H_theta| <= E) for the optimality-gap certificate.
            H_theta = np.array([[2.0*vn*vn]])
            E = np.array([[2.0*(2.0*vn*mu1 + mu1*mu1)]])
        return dict(J=J, g=np.array([g]), eta_J=eta_J, eta_g=eta_g, res=nr,
                    mu0=mu0, H_theta=H_theta, E=E)

    def validate(self, net, c, args, device):
        A = float(np.asarray(c).ravel()[0])
        with torch.no_grad():
            a = torch.full((self.xy.shape[0], 1), A, device=device)
            err = float(torch.sqrt(torch.mean((net(self.xy, a)
                                               - s_exact(self.xy, a))**2)))
        Jt = (A - A_TARGET)**2 * 0.25 / (2 * PI**2)**2
        cert = self.certify(net, c, args)
        return dict(A_final=A, A_true_opt=A_TARGET, abs_A_error=abs(A - A_TARGET),
                    J_true=Jt, true_state_L2=err,
                    certified_state_L2=cert["mu0"],
                    effectivity=cert["mu0"] / max(err, 1e-300))


if __name__ == "__main__":
    a = apply_smoke(base_parser("case1", "results/case1").parse_args())
    run_cpitr(PoissonCase(), a)
