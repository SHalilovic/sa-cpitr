#!/usr/bin/env python3
r"""C6 -- POINTWISE STATE CONSTRAINT with a CERTIFIED SAFETY MARGIN (1D):
PINN surrogate, certificates and the tightened feasible set.

  -u'' = z(x),  u(0)=u(1)=0,  z = sum_k c_k B_k(x)  (cubic B-splines, p = 10)

  min_c  1/2||u-u_d||^2 + alpha/2|c|^2
  s.t.   u(x) <= u_max   for all x in S = [0.4, 0.6]   (POINTWISE STATE CONSTRAINT)
         |c|^2 <= P_max                                 (control power budget)
         c_lo <= c_k <= c_hi

State constraints are the classical hard case in PDE-constrained
optimization (the multiplier is only a measure, Lagrange theory is delicate).
For a SURROGATE-based method they are harder still: satisfying the
constraint for the SURROGATE state u_theta says nothing about the TRUE state
u unless the surrogate error is controlled in L^infty, whereas the other
certificates in the suite are L^2/energy bounds.

THE DEVICE.  In 1D, H_0^1(0,1) embeds in L^infty with the SHARP constant
C_inf = 1/sqrt2:  ||e||_inf <= C_inf ||e'||.  With the elliptic residual
bound ||e'|| <= C_F ||r|| this yields the computable margin
      eps_inf := C_inf C_F ||r||_{L2}   >=   ||u - u_theta||_inf .
We therefore give the NLP solver the TIGHTENED constraint
      u_theta(x_j) + eps_inf <= u_max ,   x_j in S,
so that any point feasible for the tightened surrogate constraint is
PROVABLY feasible for the true state constraint:
      u(x_j) <= u_theta(x_j) + ||e||_inf <= u_theta(x_j) + eps_inf <= u_max .
This is a certified-feasibility guarantee obtained WITHOUT a PDE solve.

SCOPE.  The device is genuinely 1D: H^1 does NOT embed in L^infty in
d = 2, 3, so eps_inf is unavailable there and pointwise state constraints
would need either higher-regularity (H^2 -> C^0 for d<=3) residual bounds
with computable constants, or constraint relaxation (integral / moment
constraints).

APPROXIMATION USED.  eps_inf is FROZEN at the value certified at the current
TR centre while the subproblem is solved (it depends on c through the
residual).  It is re-certified at every accepted iterate, and the reported
feasibility check uses the freshly certified margin, so the final guarantee
is exact; only the inner iterate's tightening is (mildly) stale.

The state is affine in c, so the reduced Hessian is constant and is exported
for the optimality-gap certificate.  Ground truth: exact quadrature solution
of -u''=z with Green's function, VALIDATION ONLY (quarantined).  The runs use
this module through src/run_campaign.py; run alone it executes the
solver-free CPITR loop:

  python src/case6_state_constraint.py --outdir results/case6 [--smoke]
"""
import math, numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from cpitr_core import (Case, MLP, dgrad, l2, run_cpitr, base_parser,
                        apply_smoke, PI,
                        weighted_residual_loss)
from case4_wave_spline import bspline_basis

CF, CINF = 1.0/PI, 1.0/math.sqrt(2.0)


class Net(nn.Module):
    def __init__(self, p, w, d):
        super().__init__(); self.mlp = MLP(1+p, w, d)

    def forward(self, x, c):
        return x*(1-x)*self.mlp(torch.cat([x, c/4.0], 1))


class StateConstrainedCase(Case):
    name = "case6_state_constraint"
    basis_note = ("cubic B-splines in x: NEITHER orthogonal NOR normalized; "
                  "certified radii are statements about COEFFICIENTS, up to "
                  "the B-spline Gram factor")

    def __init__(self, p=10):
        self.p = p
        self.c0 = np.zeros(p)
        self.bounds = [(-8.0, 8.0)]*p
        self._eps_inf = 0.0
        self._net = None

    # ---- constraints (state constraint + power budget) -------------------
    def constraints(self, args):
        P = args.power_max

        def state_fun(x):
            """u_max - u_theta(x_j) - eps_inf >= 0 on the constrained set."""
            with torch.enable_grad():
                ct = torch.tensor(np.asarray(x, float), device=self.device
                                  ).expand(self.xs.shape[0], self.p).clone()
                with torch.no_grad():
                    u = self._net(self.xs, ct).cpu().numpy().ravel()
            return args.u_max - u - self._eps_inf

        def state_jac(x):
            ct = torch.tensor(np.asarray(x, float), device=self.device
                              ).expand(self.xs.shape[0], self.p
                                       ).clone().requires_grad_(True)
            u = self._net(self.xs, ct)
            W = dgrad(u, ct, create_graph=False)
            return -W.detach().cpu().numpy()

        return [{"type": "ineq", "fun": state_fun, "jac": state_jac},
                {"type": "ineq",
                 "fun": lambda x, P=P: np.array([P - float(x @ x)]),
                 "jac": lambda x: (-2.0*np.asarray(x, float))[None, :]}]

    # ---- problem ---------------------------------------------------------
    def build_net(self, args, device):
        self.alpha = args.alpha
        n = args.n_cert; h = 1.0/n
        self.x = torch.linspace(h/2, 1-h/2, n, device=device).reshape(-1, 1)
        self.B = bspline_basis(self.x, self.p)
        self.ud = args.u_target*torch.sin(PI*self.x)
        mask = ((self.x >= args.s_lo) & (self.x <= args.s_hi)).ravel()
        self.xs = self.x[mask].clone()          # constrained subset S
        self.device = device
        return Net(self.p, args.width, args.depth).to(device)

    def sample_controls(self, n, device, args):
        return (2*args.c_rad*torch.rand(n, self.p, device=device)
                - args.c_rad).requires_grad_(True)

    def _pack(self, net, x, c, B):
        u = net(x, c); ux = dgrad(u, x); uxx = dgrad(ux, x)
        z = (B*c).sum(1, keepdim=True)
        r = uxx + z
        # Tangent residuals via the identity  r_v = d r / d c  :  since
        # r(c) = N(u_theta(c); c), differentiating gives
        #   dr/dc_k = N'(u)[du/dc_k] + dN/dc_k = tangent residual.
        # One backward pass replaces p second-order graphs (verified to
        # machine precision; ~p-fold speedup).
        W = dgrad(u, c)
        RW = dgrad(r, c)
        rw = [RW[:, k:k+1] for k in range(self.p)]
        return u, r, W, rw

    def physics_loss(self, net, c, args, device):
        x = torch.rand(args.n_col, 1, device=device, requires_grad=True)
        c = c.requires_grad_(True)
        B = bspline_basis(x, self.p)
        _, r, _, rw = self._pack(net, x, c, B)
        return weighted_residual_loss(r, list(rw), args)

    def certify(self, net, c, args):
        self._net = net                        # constraints use the live model
        x = self.x.clone().requires_grad_(True)
        ct = torch.tensor(np.asarray(c, float), device=self.device
                          ).expand(x.shape[0], self.p).clone().requires_grad_(True)
        B = bspline_basis(x, self.p)
        u, r, W, rw = self._pack(net, x, ct, B)
        mis = u - self.ud
        with torch.no_grad():
            nr = l2(r).item(); mu0 = CF**2*nr
            eps_inf = CINF*CF*nr               # certified L-infinity margin
            self._eps_inf = eps_inf
            um = l2(mis).item(); cv = np.asarray(c, float)
            J = 0.5*torch.mean(mis**2).item() + 0.5*self.alpha*float(cv@cv)
            g, eg = [], []
            for k in range(self.p):
                wk = W[:, k:k+1]; mu1 = CF**2*l2(rw[k]).item()
                g.append(torch.mean(mis*wk).item() + self.alpha*cv[k])
                eg.append(mu0*l2(wk).item() + (um+mu0)*mu1)
            eta_g = float(np.sqrt(sum(e*e for e in eg)))
            eta_J = 0.5*(2*um+mu0)*mu0
            # Affine state => second-order sensitivities z_ij = 0, so the
            # reduced Hessian is CONSTANT: H = (Gram) + alpha*I.  Expose the
            # surrogate Hessian H_theta and its entrywise majorants E
            # (|H - H_theta| <= E) for the optimality-gap certificate.
            muV = np.array([CF**2*l2(rw[k]).item() for k in range(self.p)])
            G = (W.t() @ W / W.shape[0]).cpu().numpy()
            H_theta = G + self.alpha*np.eye(self.p)
            nw = np.sqrt(np.maximum(np.diag(G), 0.0))
            E = np.outer(nw, muV) + np.outer(muV, nw) + np.outer(muV, muV)
        return dict(J=J, g=np.array(g), eta_J=eta_J, eta_g=eta_g, res=nr,
                    mu0=mu0, eps_inf=eps_inf, H_theta=H_theta, E=E)

    # ---- POST-HOC ONLY: exact Green's-function solution -------------------
    def _exact(self, c, n=4001):
        xs = np.linspace(0, 1, n)
        Bx = bspline_basis(torch.tensor(xs.reshape(-1, 1)), self.p).numpy()
        z = Bx @ np.asarray(c, float)
        trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        # u(x) = \int G(x,s) z(s) ds,  G = s(1-x) for s<x, x(1-s) for s>=x
        u = np.empty(n)
        for i, xi in enumerate(xs):
            G = np.where(xs < xi, xs*(1-xi), xi*(1-xs))
            u[i] = trap(G*z, xs)
        return xs, u

    def validate(self, net, c, args, device):
        c = np.asarray(c, float); xs, u = self._exact(c)
        trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        ud = args.u_target*np.sin(PI*xs)
        Jt = 0.5*trap((u-ud)**2, xs) + 0.5*self.alpha*float(c@c)
        with torch.no_grad():
            ct = torch.tensor(c, device=device).expand(self.x.shape[0], self.p)
            uth = net(self.x, ct).cpu().numpy().ravel()
        ug = np.interp(self.x.cpu().numpy().ravel(), xs, u)
        err = float(np.sqrt(np.mean((uth-ug)**2)))
        einf_true = float(np.max(np.abs(uth-ug)))
        cert = self.certify(net, c, args)
        insideS = (xs >= args.s_lo) & (xs <= args.s_hi)
        u_true_max = float(np.max(u[insideS]))
        with torch.no_grad():
            u_th_max = float(self._net(self.xs,
                                       torch.tensor(c, device=device).expand(
                                           self.xs.shape[0], self.p)).max())
        return dict(J_true=float(Jt), true_state_L2=err,
                    certified_state_L2=cert["mu0"],
                    effectivity=cert["mu0"]/max(err, 1e-300),
                    true_Linf_error=einf_true,
                    certified_Linf_margin=cert["eps_inf"],
                    Linf_effectivity=cert["eps_inf"]/max(einf_true, 1e-300),
                    u_max_limit=args.u_max,
                    surrogate_max_on_S=u_th_max,
                    TRUE_max_on_S=u_true_max,
                    true_constraint_satisfied=bool(u_true_max
                                                   <= args.u_max + 1e-12),
                    certified_feasible=bool(u_th_max + cert["eps_inf"]
                                            <= args.u_max + 1e-12),
                    power_used=float(c@c), power_max=args.power_max)

    def extra_plots(self, net, c, args, device, outdir):
        import os
        c = np.asarray(c, float); xs, u = self._exact(c)
        with torch.no_grad():
            ct = torch.tensor(c, device=device).expand(self.x.shape[0], self.p)
            uth = net(self.x, ct).cpu().numpy().ravel()
        xg = self.x.cpu().numpy().ravel()
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(xg, uth, "b-", label=r"$u_\theta$")
        ax[0].plot(xs, u, "g--", label="exact at $c_k$")
        ax[0].plot(xs, args.u_target*np.sin(PI*xs), "r:", label="$u_d$")
        ax[0].axhline(args.u_max, color="k", ls="-.", label="$u_{max}$")
        ax[0].axvspan(args.s_lo, args.s_hi, color="orange", alpha=.15)
        ax[0].fill_between(xg, uth-self._eps_inf, uth+self._eps_inf,
                           color="b", alpha=.2, label=r"certified $\pm\epsilon_\infty$")
        ax[0].legend(fontsize=8); ax[0].set_title("state, constraint and certified tube")
        Bx = bspline_basis(self.x, self.p).cpu().numpy()
        ax[1].plot(xg, Bx @ c, "k-"); ax[1].set_title("optimal control $z(x)$")
        for a_ in ax: a_.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fig_state.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    pr = base_parser("case6", "results/case6")
    pr.add_argument("--p", type=int, default=10)
    pr.add_argument("--u_max", type=float, default=0.06)
    pr.add_argument("--u_target", type=float, default=0.15)
    pr.add_argument("--s_lo", type=float, default=0.4)
    pr.add_argument("--s_hi", type=float, default=0.6)
    pr.add_argument("--power_max", type=float, default=64.0)
    pr.add_argument("--c_rad", type=float, default=4.0)
    # WIDER SURROGATE (width 128).  At width 64 the binding limit in this
    # case is eta_J against the available model decrease (rejections are
    # classified as NOISE rejections: predicted decrease below the summed
    # eta_J).  A smaller residual shrinks eta_J and eta_g together.
    pr.set_defaults(delta0=1.0, n_cert=128, alpha=1e-4, width=128)
    a = apply_smoke(pr.parse_args())
    run_cpitr(StateConstrainedCase(a.p), a)
