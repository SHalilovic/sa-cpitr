#!/usr/bin/env python3
r"""CASE 2p -- 1D heat equation with p sine modes (control-dimension sweep).

New file for the p-sweep study; case2_heat1d.py is untouched.  The problem
generalizes C2 from 2 to p control coefficients:

  u_t - D u_xx = sum_{k=1..p} c_k sin(k pi x)  on Q=(0,1)^2,
  u(0,t)=u(1,t)=0, u(x,0)=0;   min_c ||u(c) - u_target||^2_{L2(Q)},
  u_target = u(A*),  A*_k = 5/k  (p = 2 is close to the published C2).

Certificate, mask, network structure and analytic Fourier solution are
those of case2_heat1d.py, with 2 replaced by p everywhere:
  ||e||_{L2(Q)} <= (C_F^2/D) ||r||_{L2(Q)},  C_F = 1/pi,
and the tangent equations inherit the same bound.  The reduced objective is
pure tracking (no alpha term), the state is affine in c, and the exact
optimum is A* itself, so `validate` reports abs_A_error directly and no
reference_optima entry is needed.

The study asks how the method scales with the control dimension p:
certificate-evaluation cost (p tangent majorants), anchor cost (a gradient
anchor solves the state and its p tangents, 1+p PDE solves), certificate
tightness, and the certified/abstention outcome, at fixed PDE and target
structure.

  python case2_heat1d_pmodes.py --outdir results/c2p --p 8 [--smoke]
  python run_psweep.py --cases c2p --p 8 --outdir psweep/x --solve_budget 5
"""
import math, numpy as np, torch, torch.nn as nn
from cpitr_core import (Case, MLP, dgrad, l2, run_cpitr, base_parser,
                        apply_smoke, PI, weighted_residual_loss)

CF = 1.0 / PI


def a_target(p):
    """Exact optimum of the p-mode tracking problem: A*_k = 5/k."""
    return 5.0 / np.arange(1, int(p) + 1, dtype=float)


def s_exact(xt, A, D):                    # analytic solution; VALIDATION ONLY
    out = 0.0
    p = A.shape[1]
    for k in range(1, p + 1):
        lam = D * k**2 * PI**2
        out = out + A[:, k-1:k] * (1 - torch.exp(-lam * xt[:, 1:2])) / lam \
            * torch.sin(k * PI * xt[:, 0:1])
    return out


class Net(nn.Module):
    def __init__(self, w, d, p):
        super().__init__(); self.mlp = MLP(2 + p, w, d)

    def forward(self, xt, A):
        m = xt[:, 0:1] * (1 - xt[:, 0:1]) * xt[:, 1:2]
        return m * self.mlp(torch.cat([xt, A / 6.0], 1))


class HeatPModesCase(Case):
    name = "c2p_heat1d_pmodes"
    basis_note = ("sin(k pi x), k=1..p: orthogonal but not normalized, "
                  "as in case 2")

    def __init__(self, p):
        self.p = int(p)
        self.A_TARGET = a_target(self.p)
        self.c0 = np.ones(self.p)
        self.bounds = [(-1.0, 7.0)] * self.p

    def build_net(self, args, device):
        self.D = args.diff
        n = args.n_cert; h = 1.0 / n
        xs = torch.linspace(h/2, 1-h/2, n)
        X, T = torch.meshgrid(xs, xs, indexing="ij")
        self.xt = torch.stack([X.flatten(), T.flatten()], 1).to(device)
        At = torch.tensor(self.A_TARGET, device=device
                          ).expand(self.xt.shape[0], self.p)
        self.target = s_exact(self.xt, At, self.D)
        self.device = device
        self.C = CF**2 / self.D
        print(f"[c2p] p={self.p}, D={self.D}, width={args.width}, "
              f"A*_1={self.A_TARGET[0]:g}, A*_p={self.A_TARGET[-1]:g}",
              flush=True)
        return Net(args.width, args.depth, self.p).to(device)

    def sample_controls(self, n, device, args):
        lo = torch.tensor([b[0] for b in self.bounds], device=device)
        hi = torch.tensor([b[1] for b in self.bounds], device=device)
        return (lo + (hi-lo)*torch.rand(n, self.p, device=device)
                ).requires_grad_(True)

    def _pack(self, net, xt, A):
        s = net(xt, A)
        g = dgrad(s, xt)
        sxx = dgrad(g[:, 0:1], xt)[:, 0:1]
        f = 0.0
        for k in range(1, self.p + 1):
            f = f + A[:, k-1:k] * torch.sin(k * PI * xt[:, 0:1])
        r = f - g[:, 1:2] + self.D * sxx
        V = dgrad(s, A); rv = []
        for i in range(self.p):
            vi = V[:, i:i+1]; gv = dgrad(vi, xt)
            vxx = dgrad(gv[:, 0:1], xt)[:, 0:1]
            rv.append(torch.sin((i+1)*PI*xt[:, 0:1]) - gv[:, 1:2]
                      + self.D*vxx)
        return s, r, V, rv

    def physics_loss(self, net, c, args, device):
        xt = torch.rand(args.n_col, 2, device=device, requires_grad=True)
        A = c.requires_grad_(True)
        _, r, _, rv = self._pack(net, xt, A)
        return weighted_residual_loss(r, list(rv), args)

    def certify(self, net, c, args):
        xt = self.xt.clone().requires_grad_(True)
        A = torch.tensor(np.asarray(c, float), device=self.device
                         ).expand(xt.shape[0], self.p).clone(
                         ).requires_grad_(True)
        s, r, V, rv = self._pack(net, xt, A)
        mis = s - self.target
        with torch.no_grad():
            mu0 = self.C * l2(r).item(); sm = l2(mis).item()
            J = torch.mean(mis**2).item(); g, eg = [], []
            for i in range(self.p):
                vi = V[:, i:i+1]; mu1 = self.C * l2(rv[i]).item()
                g.append(2.0*torch.mean(mis*vi).item())
                eg.append(2*mu0*l2(vi).item() + 2*(sm+mu0)*mu1)
            eta_g = float(np.sqrt(sum(e*e for e in eg)))
            eta_J = (2*sm + mu0) * mu0
            # affine state => constant reduced Hessian; expose H_theta and
            # the entry majorants E exactly as case2_heat1d.py does
            muV = np.array([self.C*l2(rv[i]).item() for i in range(self.p)])
            Vn = torch.stack([V[:, i] for i in range(self.p)], 1)
            G = (Vn.t() @ Vn / Vn.shape[0]).cpu().numpy()
            H_theta = 2.0*G
            nw = np.sqrt(np.maximum(np.diag(G), 0.0))
            E = 2.0*(np.outer(nw, muV) + np.outer(muV, nw)
                     + np.outer(muV, muV))
        return dict(J=J, g=np.array(g), eta_J=eta_J, eta_g=eta_g,
                    res=l2(r).item(), mu0=mu0, H_theta=H_theta, E=E)

    def validate(self, net, c, args, device):
        A = np.asarray(c, float)
        with torch.no_grad():
            At = torch.tensor(A, device=device).expand(self.xt.shape[0],
                                                       self.p)
            st = net(self.xt, At); tr = s_exact(self.xt, At, self.D)
            err = float(torch.sqrt(torch.mean((st-tr)**2)))
            Jt = float(torch.mean((tr-self.target)**2))
        cert = self.certify(net, c, args)
        return dict(A_final=list(A), A_true_opt=list(self.A_TARGET),
                    p_modes=self.p,
                    abs_A_error=float(np.linalg.norm(A-self.A_TARGET)),
                    J_true=Jt, true_state_L2Q=err,
                    certified_state_L2Q=cert["mu0"],
                    effectivity=cert["mu0"]/max(err, 1e-300))


if __name__ == "__main__":
    pr = base_parser("c2p", "results/c2p")
    pr.add_argument("--diff", type=float, default=0.1)
    pr.add_argument("--p", type=int, default=16,
                    help="number of sine modes / control coefficients")
    a = apply_smoke(pr.parse_args())
    run_cpitr(HeatPModesCase(a.p), a)
