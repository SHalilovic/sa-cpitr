#!/usr/bin/env python3
r"""C5 -- NONLINEAR (advective) PDE: steady viscous Burgers with a
B-spline-parametrized distributed control (p = 16) under EQUALITY and
INEQUALITY constraints (PINN surrogate and first-order certificates).

  -nu u'' + (u^2/2)' = z(x),  u(0)=u(1)=0,
  z(x) = sum_k c_k B_k(x)   (cubic B-splines, p = 16)

  min_c  1/2||u-u_d||^2 + alpha/2|c|^2
  s.t.   sum_k c_k w_k = 0        (EQUALITY: zero net forcing / mass balance)
         |c|^2 <= P_max           (INEQUALITY: actuator power budget)
         c_lo <= c_k <= c_hi      (bounds)

Burgers is the standard 1D model for the Navier-Stokes nonlinearity
(quadratic advection); the certificate below is the 1D instance of the
classical small-data argument used for steady NS.  Full 2D NS additionally
requires an inf-sup-stable pressure treatment and is not covered here.

CONDITIONAL CERTIFICATE (nonlinear).  For e = u - u_theta, testing the error
equation with e and integrating the advection term by parts,
    nu||e'||^2 - \int (u+u_theta)/2 * e * e' = <r,e>
    |\int (u+u_th)/2 e e'| <= (1/2) M ||e|| ||e'|| <= (1/2) M C_F ||e'||^2,
with M = ||u + u_theta||_inf.  Hence, IF the computable coercivity margin
    kappa := nu - (1/2) M C_F > 0,
then  ||e'|| <= C_F||r||/kappa  and  ||e|| <= C_F^2||r||/kappa.
M itself involves the unknown u, so we close the estimate by a VERIFIED
fixed point: with U = ||u_theta||_inf and d = ||e||_inf <= C_inf C_F ||r||/kappa,
    M <= 2U + d,   kappa = nu - (1/2)(2U+d) C_F,
which is a scalar quadratic in d; we solve it and CHECK the discriminant and
kappa > 0.  If the check fails the certificate is reported as INVALID for
that iterate (eta = +inf), the gate cannot pass, and the trust region
shrinks -- the conservative behaviour the theory prescribes.

Ground truth: fine FD-Newton, VALIDATION ONLY (quarantined).

The runs use the subclass in case5_burgers_budget_gap.py, which adds the
certified second-order sensitivities for the optimality gap.  Run alone, this
module executes the solver-free CPITR loop:

  python src/case5_burgers_budget.py --outdir results/case5 [--smoke]
"""
import math, numpy as np, torch, torch.nn as nn
from cpitr_core import (Case, MLP, dgrad, l2, run_cpitr, base_parser,
                        apply_smoke, PI,
                        weighted_residual_loss)
from case4_wave_spline import bspline_basis

CF, CINF = 1.0/PI, 1.0/math.sqrt(2.0)


class Net(nn.Module):
    def __init__(self, p, w, d):
        super().__init__(); self.mlp = MLP(1+p, w, d)

    def forward(self, x, c):
        return x*(1-x)*self.mlp(torch.cat([x, c], 1))


class BurgersCase(Case):
    name = "case5_burgers_budget"
    basis_note = ("cubic B-splines in x: NEITHER orthogonal NOR normalized; "
                  "certified radii are statements about COEFFICIENTS, up to "
                  "the B-spline Gram factor")

    def __init__(self, p=16):
        self.p = p
        self.c0 = np.zeros(p)
        self.bounds = [(-6.0, 6.0)]*p

    def constraints(self, args):
        w = self.wk                     # spline integral weights
        P = args.power_max
        return [
            {"type": "eq",
             "fun": lambda x, w=w: np.array([float(x @ w)]),
             "jac": lambda x, w=w: w[None, :].copy()},
            {"type": "ineq",
             "fun": lambda x, P=P: np.array([P - float(x @ x)]),
             "jac": lambda x: (-2.0*np.asarray(x, float))[None, :]},
        ]

    def build_net(self, args, device):
        self.nu, self.alpha = args.nu, args.alpha
        n = args.n_cert; h = 1.0/n
        self.x = torch.linspace(h/2, 1-h/2, n, device=device).reshape(-1, 1)
        self.B = bspline_basis(self.x, self.p)
        self.wk = (self.B.mean(0)).cpu().numpy().astype(float)   # \int B_k dx
        self.ud = 0.30*torch.sin(PI*self.x)
        self.device = device
        return Net(self.p, args.width, args.depth).to(device)

    def sample_controls(self, n, device, args):
        return (2*args.c_rad*torch.rand(n, self.p, device=device)
                - args.c_rad).requires_grad_(True)

    def _pack(self, net, x, c, B):
        u = net(x, c); ux = dgrad(u, x); uxx = dgrad(ux, x)
        z = (B*c).sum(1, keepdim=True)
        r = self.nu*uxx - u*ux + z                       # -nu u'' + u u' - z = -r
        # Tangent residuals via the identity  r_v = d r / d c  :  since
        # r(c) = N(u_theta(c); c), differentiating gives
        #   dr/dc_k = N'(u)[du/dc_k] + dN/dc_k = tangent residual.
        # One backward pass replaces p second-order graphs (verified to
        # machine precision; ~p-fold speedup).
        W = dgrad(u, c)
        RW = dgrad(r, c)
        rw = [RW[:, k:k+1] for k in range(self.p)]
        return u, ux, r, W, rw

    def physics_loss(self, net, c, args, device):
        x = torch.rand(args.n_col, 1, device=device, requires_grad=True)
        c = c.requires_grad_(True)
        B = bspline_basis(x, self.p)
        _, _, r, _, rw = self._pack(net, x, c, B)
        return weighted_residual_loss(r, list(rw), args)

    def _kappa_fixed_point(self, U, nr):
        """Verified scalar fixed point for the coercivity margin.
        Solve d = C_inf C_F nr / (nu - (U + d/2) C_F) with kappa > 0.
        Returns (kappa, d, ok)."""
        a = 0.5*CF
        b = self.nu - U*CF                      # kappa(d) = b - a d
        rhs = CINF*CF*nr
        # d (b - a d) = rhs  ->  a d^2 - b d + rhs = 0
        disc = b*b - 4*a*rhs
        if b <= 0 or disc < 0:
            return 0.0, float("inf"), False
        d = (b - math.sqrt(disc)) / (2*a)       # smaller root = valid branch
        kappa = b - a*d
        return kappa, d, kappa > 0

    def certify(self, net, c, args):
        x = self.x.clone().requires_grad_(True)
        ct = torch.tensor(np.asarray(c, float), device=self.device
                          ).expand(x.shape[0], self.p).clone().requires_grad_(True)
        B = bspline_basis(x, self.p)
        u, ux, r, W, rw = self._pack(net, x, ct, B)
        mis = u - self.ud
        with torch.no_grad():
            nr = l2(r).item(); U = u.abs().max().item()
            kappa, dinf, ok = self._kappa_fixed_point(U, nr)
            cv = np.asarray(c, float)
            um = l2(mis).item()
            J = 0.5*torch.mean(mis**2).item() + 0.5*self.alpha*float(cv@cv)
            if not ok:                       # certificate invalid at this point
                g = [torch.mean(mis*W[:, k:k+1]).item() + self.alpha*cv[k]
                     for k in range(self.p)]
                return dict(J=J, g=np.array(g), eta_J=float("inf"),
                            eta_g=float("inf"), res=nr, kappa=0.0, valid=0)
            mu0 = CF**2*nr/kappa
            M = 2*U + dinf
            # --- linearized coercivity margin for the tangent bounds --------
            # The LINEARIZED operator -nu w'' + (u w)' has coercivity margin
            #   kappa_lin = nu - ||u||_inf * C_F        (factor 1),
            # NOT the state margin kappa = nu - (1/2)||u+u_th||_inf*C_F.
            # These are numerically close (M ~ 2||u||_inf) but are not provably
            # ordered, so using kappa for the tangent bound is not guaranteed
            # conservative.  We use kappa_lin, bounding ||u||_inf by the
            # certified quantity ||u_theta||_inf + ||e||_inf.
            kappa_lin = self.nu - (U + dinf)*CF
            if kappa_lin <= 0:                 # certificate invalid
                g = [torch.mean(mis*W[:, k:k+1]).item() + self.alpha*cv[k]
                     for k in range(self.p)]
                return dict(J=J, g=np.array(g), eta_J=float("inf"),
                            eta_g=float("inf"), res=nr, kappa=kappa,
                            kappa_lin=kappa_lin, valid=0)
            g, eg = [], []
            for k in range(self.p):
                wk = W[:, k:k+1]; Wi = wk.abs().max().item()
                # tangent residual + operator perturbation ((u-u_th) w)' term
                mu1 = CF*(CF*l2(rw[k]).item() + Wi*mu0) / kappa_lin
                g.append(torch.mean(mis*wk).item() + self.alpha*cv[k])
                eg.append(mu0*l2(wk).item() + (um+mu0)*mu1)
            eta_g = float(np.sqrt(sum(e*e for e in eg)))
            eta_J = 0.5*(2*um+mu0)*mu0
        return dict(J=J, g=np.array(g), eta_J=eta_J, eta_g=eta_g, res=nr,
                    kappa=kappa, kappa_lin=kappa_lin, mu0=mu0, valid=1)

    # ---- POST-HOC ONLY: FD Newton (quarantined) ---------------------------
    def _fd(self, c, n=2001):
        h = 1.0/(n-1); xs = np.linspace(0, 1, n)
        Bx = bspline_basis(torch.tensor(xs.reshape(-1, 1)), self.p).numpy()
        z = Bx @ np.asarray(c, float)
        u = np.zeros(n)
        for _ in range(80):
            um1, up1 = np.roll(u, 1), np.roll(u, -1)
            F = (-self.nu*(up1-2*u+um1)/h**2 + u*(up1-um1)/(2*h) - z)[1:-1]
            lo = -self.nu/h**2 - u[1:-1]/(2*h)
            di = 2*self.nu/h**2 + (up1[1:-1]-um1[1:-1])/(2*h)
            hi = -self.nu/h**2 + u[1:-1]/(2*h)
            d = -F.copy(); bb = di.copy(); a = lo[1:]; cc = hi[:-1]
            for i in range(1, len(bb)):
                m = a[i-1]/bb[i-1]; bb[i] -= m*cc[i-1]; d[i] -= m*d[i-1]
            du = np.zeros_like(d); du[-1] = d[-1]/bb[-1]
            for i in range(len(bb)-2, -1, -1):
                du[i] = (d[i]-cc[i]*du[i+1])/bb[i]
            u[1:-1] += du
            if np.max(np.abs(du)) < 1e-12: break
        return xs, u

    def validate(self, net, c, args, device):
        c = np.asarray(c, float); xs, u = self._fd(c)
        trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        ud = 0.30*np.sin(PI*xs)
        Jt = 0.5*trap((u-ud)**2, xs) + 0.5*self.alpha*float(c@c)
        with torch.no_grad():
            ct = torch.tensor(c, device=device).expand(self.x.shape[0], self.p)
            uth = net(self.x, ct).cpu().numpy().ravel()
        ug = np.interp(self.x.cpu().numpy().ravel(), xs, u)
        err = float(np.sqrt(np.mean((uth-ug)**2)))
        cert = self.certify(net, c, args)
        return dict(J_true=float(Jt), true_state_L2=err,
                    certified_state_L2=cert.get("mu0", float("inf")),
                    effectivity=cert.get("mu0", float("inf"))/max(err, 1e-300),
                    coercivity_margin_kappa=cert.get("kappa"),
                    coercivity_margin_kappa_lin=cert.get("kappa_lin"),
                    nu=self.nu,
                    eq_residual=float(c @ self.wk),
                    power_used=float(c@c), power_max=args.power_max)


if __name__ == "__main__":
    pr = base_parser("case5", "results/case5")
    pr.add_argument("--p", type=int, default=16)
    pr.add_argument("--nu", type=float, default=0.20,
                    help="viscosity; larger => larger coercivity margin kappa => tighter certificate")
    pr.add_argument("--power_max", type=float, default=3.0,
                    help="|c|^2 budget; 3.0 makes the constraint ACTIVE at the optimum")
    pr.add_argument("--c_rad", type=float, default=3.0)
    # WIDER SURROGATE (width 128).  At width 64 (13,697 parameters) for
    # p = 16 -- the highest-dimensional case in the suite -- the eta_g
    # plateau sits far above the gate floor and extra training barely lowers
    # it (a capacity limit).
    pr.set_defaults(delta0=1.0, n_cert=192, alpha=1e-3, width=128)
    a = apply_smoke(pr.parse_args())
    run_cpitr(BurgersCase(a.p), a)
