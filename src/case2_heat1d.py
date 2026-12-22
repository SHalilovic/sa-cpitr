#!/usr/bin/env python3
r"""C2 -- 1D heat equation, two-parameter source identification (PINN
surrogate and certificates).

  s_t - D s_xx = A1 sin(pi x) + A2 sin(2 pi x)  on Q=(0,1)^2,
  s(0,t)=s(1,t)=0, s(x,0)=0;  min_A ||s - s_target||^2_{L2(Q)}, A* = (5,2).

PARABOLIC certificate (the elliptic energy argument extended in time):
testing the error equation with e and using e(0)=0 gives
  (1/2)||e(T)||^2 + D \int ||grad e||^2 <= \int <r,e>
  => ||grad e||_{L2(Q)} <= (C_F/D)||r||_{L2(Q)}
  => ||e||_{L2(Q)}      <= (C_F^2/D)||r||_{L2(Q)} =: mu0,  C_F = 1/pi.
Hard IC+BC (mask x(1-x)t) makes r pointwise computable; tangent equations
inherit the same bound.  The state is affine in A, so the reduced Hessian is
constant and is exported for the optimality-gap certificate.  Analytic
Fourier solution: VALIDATION ONLY.  The runs use this module through
src/run_campaign.py; run alone it executes the solver-free CPITR loop:

  python src/case2_heat1d.py --outdir results/case2 [--smoke]
"""
import math, numpy as np, torch, torch.nn as nn
from cpitr_core import (Case, MLP, dgrad, l2, run_cpitr, base_parser,
                        apply_smoke, PI,
                        weighted_residual_loss)

CF = 1.0 / PI
A_TARGET = np.array([5.0, 2.0])


def s_exact(xt, A, D):                    # VALIDATION ONLY
    out = 0.0
    for k in (1, 2):
        lam = D * k**2 * PI**2
        out = out + A[:, k-1:k] * (1 - torch.exp(-lam * xt[:, 1:2])) / lam \
            * torch.sin(k * PI * xt[:, 0:1])
    return out


class Net(nn.Module):
    def __init__(self, w, d):
        super().__init__(); self.mlp = MLP(4, w, d)

    def forward(self, xt, A):
        m = xt[:, 0:1] * (1 - xt[:, 0:1]) * xt[:, 1:2]
        return m * self.mlp(torch.cat([xt, A / 6.0], 1))


class HeatCase(Case):
    name, p = "case2_heat1d_twoparam", 2
    basis_note = ("sin(k pi x), k=1,2: ORTHOGONAL but not normalized "
                  "(||.||_L2 = 1/sqrt2), so coefficient norm = sqrt2 x "
                  "L2(Omega) norm -- a fixed constant")
    c0 = np.array([1.0, 1.0]); bounds = [(-1.0, 7.0), (-1.0, 4.0)]

    def build_net(self, args, device):
        self.D = args.diff
        n = args.n_cert; h = 1.0 / n
        xs = torch.linspace(h/2, 1-h/2, n)
        X, T = torch.meshgrid(xs, xs, indexing="ij")
        self.xt = torch.stack([X.flatten(), T.flatten()], 1).to(device)
        At = torch.tensor(A_TARGET, device=device).expand(self.xt.shape[0], 2)
        self.target = s_exact(self.xt, At, self.D)
        self.device = device
        self.C = CF**2 / self.D
        return Net(args.width, args.depth).to(device)

    def sample_controls(self, n, device, args):
        lo = torch.tensor([b[0] for b in self.bounds], device=device)
        hi = torch.tensor([b[1] for b in self.bounds], device=device)
        return (lo + (hi-lo)*torch.rand(n, 2, device=device)).requires_grad_(True)

    def _pack(self, net, xt, A):
        s = net(xt, A)
        g = dgrad(s, xt)
        sxx = dgrad(g[:, 0:1], xt)[:, 0:1]
        f = A[:, 0:1]*torch.sin(PI*xt[:, 0:1]) + A[:, 1:2]*torch.sin(2*PI*xt[:, 0:1])
        r = f - g[:, 1:2] + self.D * sxx
        V = dgrad(s, A); rv = []
        for i in range(2):
            vi = V[:, i:i+1]; gv = dgrad(vi, xt)
            vxx = dgrad(gv[:, 0:1], xt)[:, 0:1]
            rv.append(torch.sin((i+1)*PI*xt[:, 0:1]) - gv[:, 1:2] + self.D*vxx)
        return s, r, V, rv

    def physics_loss(self, net, c, args, device):
        xt = torch.rand(args.n_col, 2, device=device, requires_grad=True)
        A = c.requires_grad_(True)
        _, r, _, rv = self._pack(net, xt, A)
        return weighted_residual_loss(r, list(rv), args)

    def certify(self, net, c, args):
        xt = self.xt.clone().requires_grad_(True)
        A = torch.tensor(np.asarray(c, float), device=self.device
                         ).expand(xt.shape[0], 2).clone().requires_grad_(True)
        s, r, V, rv = self._pack(net, xt, A)
        mis = s - self.target
        with torch.no_grad():
            mu0 = self.C * l2(r).item(); sm = l2(mis).item()
            J = torch.mean(mis**2).item(); g, eg = [], []
            for i in range(2):
                vi = V[:, i:i+1]; mu1 = self.C * l2(rv[i]).item()
                g.append(2.0*torch.mean(mis*vi).item())
                eg.append(2*mu0*l2(vi).item() + 2*(sm+mu0)*mu1)
            eta_g = float(np.sqrt(sum(e*e for e in eg)))
            eta_J = (2*sm + mu0) * mu0
            # Affine state => second-order sensitivities z_ij = 0, so the
            # reduced Hessian is CONSTANT: H = (Gram) + alpha*I.  Expose the
            # surrogate Hessian H_theta and its entrywise majorants E
            # (|H - H_theta| <= E) for the optimality-gap certificate.
            muV = np.array([self.C*l2(rv[i]).item() for i in range(2)])
            Vn = torch.stack([V[:, i] for i in range(2)], 1)
            G = (Vn.t() @ Vn / Vn.shape[0]).cpu().numpy()   # mean inner prods
            H_theta = 2.0*G
            nw = np.sqrt(np.maximum(np.diag(G), 0.0))
            E = 2.0*(np.outer(nw, muV) + np.outer(muV, nw) + np.outer(muV, muV))
        return dict(J=J, g=np.array(g), eta_J=eta_J, eta_g=eta_g,
                    res=l2(r).item(), mu0=mu0, H_theta=H_theta, E=E)

    def validate(self, net, c, args, device):
        A = np.asarray(c, float)
        with torch.no_grad():
            At = torch.tensor(A, device=device).expand(self.xt.shape[0], 2)
            st = net(self.xt, At); tr = s_exact(self.xt, At, self.D)
            err = float(torch.sqrt(torch.mean((st-tr)**2)))
            Jt = float(torch.mean((tr-self.target)**2))
        cert = self.certify(net, c, args)
        return dict(A_final=list(A), A_true_opt=list(A_TARGET),
                    abs_A_error=float(np.linalg.norm(A-A_TARGET)), J_true=Jt,
                    true_state_L2Q=err, certified_state_L2Q=cert["mu0"],
                    effectivity=cert["mu0"]/max(err, 1e-300))


if __name__ == "__main__":
    pr = base_parser("case2", "results/case2")
    pr.add_argument("--diff", type=float, default=0.1)
    a = apply_smoke(pr.parse_args())
    run_cpitr(HeatCase(), a)
