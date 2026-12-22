#!/usr/bin/env python3
r"""C4 -- HYPERBOLIC: 1D wave equation, B-spline control in time (p = 12),
with an energy-budget inequality constraint (PINN surrogate and certificates).
Also provides bspline_basis(), shared with C5 and C6.

  u_tt - c^2 u_xx = g(t) phi(x),  phi = sin(pi x),  on (0,1) x (0,T)
  u(0,t)=u(1,t)=0,  u(x,0)=u_t(x,0)=0
  g(t) = sum_k a_k B_k(t)   (cubic B-spline basis, p = 12 coefficients)

  min_a  J = 1/2||u(.,T) - u_d||^2 + 1/2||u_t(.,T)||^2 + alpha/2 |a|^2
  s.t.   |a|^2 <= E_max        (actuator energy budget, inequality)
         a_lo <= a_k <= a_hi   (per-coefficient bounds)

This is the classical "steer to a target state and bring to rest" wave
control problem.  The budget constraint is handed directly to SLSQP.

HYPERBOLIC CERTIFICATE (the elliptic/parabolic bounds do not apply).
The error e = u - u_theta satisfies e_tt - c^2 e_xx = r with e = e_t = 0 at
t = 0 and homogeneous BC.  With the energy E(t) = 1/2(||e_t||^2 + c^2||e_x||^2),
    E'(t) = <r(t), e_t(t)> <= ||r(t)|| sqrt(2E(t))
    => d/dt sqrt(E) <= ||r(t)||/sqrt2
    => sqrt(E(T)) <= (1/sqrt2) \int_0^T ||r(t)|| dt =: R/sqrt2
hence   ||e_t(T)|| <= R,   ||e_x(T)|| <= R/c,   ||e(T)|| <= C_F R / c,
with R = \int_0^T ||r(t)||_{L2(0,1)} dt computed by quadrature of the
network residual (no solve).  NOTE the linear-in-T growth of R: unlike the
elliptic case there is no contraction, so hyperbolic certificates degrade
with the horizon.
Tangent equations v_tt - c^2 v_xx = B_k(t) phi(x) obey the same bound.  The
state is affine in a, so the reduced Hessian is constant and is exported for
the optimality-gap certificate.

Ground truth: modal (Duhamel) solution, VALIDATION ONLY.  The runs use this
module through src/run_campaign.py; run alone it executes the solver-free
CPITR loop:

  python src/case4_wave_spline.py --outdir results/case4 [--smoke]
"""
import math, numpy as np, torch, torch.nn as nn
from cpitr_core import (Case, MLP, dgrad, run_cpitr, base_parser,
                        apply_smoke, PI,
                        weighted_residual_loss)

CF = 1.0 / PI


# ---------------------------------------------------------------- B-splines
def bspline_basis(t, p, degree=3):
    """Open-uniform cubic B-spline basis on [0,1], evaluated by Cox-de Boor.
    t: (N,1) torch tensor.  Returns (N,p)."""
    t = torch.clamp(t, 0.0, 1.0 - 1e-12)   # keep the last span half-open so
    #                                        partition of unity holds at t=1
    n_knots = p + degree + 1
    kv = np.concatenate([np.zeros(degree),
                         np.linspace(0, 1, n_knots - 2*degree),
                         np.ones(degree)])
    kv = torch.tensor(kv, dtype=t.dtype, device=t.device)
    N = [((t >= kv[i]) & (t < kv[i+1])).to(t.dtype)
         for i in range(len(kv)-1)]
    for d in range(1, degree+1):
        Nn = []
        for i in range(len(N)-1):
            d1 = kv[i+d] - kv[i]
            d2 = kv[i+d+1] - kv[i+1]
            a = ((t - kv[i]) / d1) * N[i] if d1 > 0 else torch.zeros_like(t)
            b = ((kv[i+d+1] - t) / d2) * N[i+1] if d2 > 0 else torch.zeros_like(t)
            Nn.append(a + b)
        N = Nn
    return torch.cat(N[:p], dim=1)


class Net(nn.Module):
    """u = x(1-x) t^2 NN  => u=0 on x-boundary, u(0)=u_t(0)=0 exactly."""
    def __init__(self, p, w, d):
        super().__init__(); self.mlp = MLP(2+p, w, d); self.p = p

    def forward(self, xt, a):
        m = xt[:, 0:1]*(1-xt[:, 0:1])*xt[:, 1:2]**2
        return m * self.mlp(torch.cat([xt, a], 1))


class WaveCase(Case):
    name = "case4_wave_spline"
    basis_note = ("cubic B-splines in t: NEITHER orthogonal NOR normalized. "
                  "Coefficient norm and L2(0,T) norm of g(t) differ by the "
                  "B-spline Gram matrix (bounded equivalence, not equality), "
                  "so certified radii are statements about COEFFICIENTS")

    def __init__(self, p=12):
        self.p = p
        self.c0 = np.zeros(p)
        self.bounds = [(-4.0, 4.0)]*p

    # --- constraints ------------------------------------------------------
    def constraints(self, args):
        E = args.energy_max
        return [{"type": "ineq",
                 "fun": lambda x, E=E: np.array([E - float(x @ x)]),
                 "jac": lambda x: (-2.0*np.asarray(x, float))[None, :]}]

    def build_net(self, args, device):
        self.alpha, self.c, self.T = args.alpha, args.wave_c, args.T
        n = args.n_cert; h = 1.0/n
        xs = torch.linspace(h/2, 1-h/2, n, device=device)
        ts = torch.linspace(h/2, 1-h/2, n, device=device)*self.T
        X, Tt = torch.meshgrid(xs, ts, indexing="ij")
        self.xt = torch.stack([X.flatten(), Tt.flatten()], 1)
        self.nx, self.nt, self.dt = n, n, self.T/n
        # final-time slice (t = T, exactly)
        self.xT = torch.stack([xs, torch.full_like(xs, self.T)], 1)
        self.ud = 0.15*torch.sin(PI*xs).reshape(-1, 1)     # target profile
        self.device = device
        return Net(self.p, args.width, args.depth).to(device)

    def sample_controls(self, n, device, args):
        return (2.0*torch.rand(n, self.p, device=device)-1.0
                ).requires_grad_(True)*2.0

    def _resid(self, net, xt, a):
        u = net(xt, a); g = dgrad(u, xt)
        utt = dgrad(g[:, 1:2], xt)[:, 1:2]
        uxx = dgrad(g[:, 0:1], xt)[:, 0:1]
        B = bspline_basis(xt[:, 1:2]/self.T, self.p)
        gt = (B*a).sum(1, keepdim=True)
        phi = torch.sin(PI*xt[:, 0:1])
        r = utt - self.c**2*uxx - gt*phi
        return u, g, r, B, phi

    def _tangent_resid(self, r, a):
        # Tangent residuals via the identity  r_v = d r / d c  :  since
        # r(c) = N(u_theta(c); c), differentiating gives
        #   dr/dc_k = N'(u)[du/dc_k] + dN/dc_k = tangent residual.
        # One backward pass replaces p second-order graphs (verified to
        # machine precision; ~p-fold speedup).
        RV = dgrad(r, a)
        return [RV[:, k:k+1] for k in range(self.p)]

    def physics_loss(self, net, c, args, device):
        xt = torch.rand(args.n_col, 2, device=device)
        xt[:, 1] *= self.T
        xt.requires_grad_(True)
        a = c.requires_grad_(True)
        u, g, r, B, phi = self._resid(net, xt, a)
        rv = self._tangent_resid(r, a)
        return weighted_residual_loss(r, list(rv), args)

    def _R_integral(self, r):
        r"""R = \int_0^T ||r(.,t)|| dt on the (nx x nt) tensor grid."""
        rr = r.reshape(self.nx, self.nt)
        per_t = torch.sqrt(torch.mean(rr**2, dim=0))     # ||r(.,t)||_L2(0,1)
        return torch.sum(per_t)*self.dt

    def certify(self, net, c, args):
        xt = self.xt.clone().requires_grad_(True)
        a = torch.tensor(np.asarray(c, float), device=self.device
                         ).expand(xt.shape[0], self.p).clone().requires_grad_(True)
        u, g, r, B, phi = self._resid(net, xt, a)
        V = dgrad(u, a)
        rv = self._tangent_resid(r, a)
        # final-time quantities (separate exact slice at t = T)
        xT = self.xT.clone().requires_grad_(True)
        aT = torch.tensor(np.asarray(c, float), device=self.device
                          ).expand(xT.shape[0], self.p).clone().requires_grad_(True)
        uT = net(xT, aT); gT = dgrad(uT, xT)
        utT = gT[:, 1:2]
        VT = dgrad(uT, aT)
        VtT = torch.stack([dgrad(VT[:, k:k+1], xT)[:, 1] for k in range(self.p)], 1)
        with torch.no_grad():
            R = self._R_integral(r).item()
            e_T = CF*R/self.c            # ||e(T)||
            et_T = R                     # ||e_t(T)||
            mis = (uT - self.ud)
            sm = float(torch.sqrt(torch.mean(mis**2)))
            vm = float(torch.sqrt(torch.mean(utT**2)))
            cv = np.asarray(c, float)
            J = 0.5*sm**2 + 0.5*vm**2 + 0.5*self.alpha*float(cv@cv)
            gvec, eg = [], []
            for k in range(self.p):
                Rk = self._R_integral(rv[k]).item()
                e_k = CF*Rk/self.c; et_k = Rk
                vk = VT[:, k:k+1]; vtk = VtT[:, k:k+1]
                gvec.append(float(torch.mean(mis*vk) + torch.mean(utT*vtk))
                            + self.alpha*cv[k])
                nk = float(torch.sqrt(torch.mean(vk**2)))
                ntk = float(torch.sqrt(torch.mean(vtk**2)))
                eg.append(e_T*nk + (sm+e_T)*e_k + et_T*ntk + (vm+et_T)*et_k)
            eta_g = float(np.sqrt(sum(e*e for e in eg)))
            eta_J = (sm+0.5*e_T)*e_T + (vm+0.5*et_T)*et_T
            res = float(torch.sqrt(torch.mean(r**2)))
            # Affine state => second-order sensitivities z_ij = 0, so the
            # reduced Hessian is CONSTANT: H = (Gram) + alpha*I.  Expose the
            # surrogate Hessian H_theta and its entrywise majorants E
            # (|H - H_theta| <= E) for the optimality-gap certificate.
            # H_ij = <v_i(T),v_j(T)> + <v_i,t(T),v_j,t(T)> + alpha delta_ij
            n_pts = VT.shape[0]
            G0 = (VT.t() @ VT / n_pts).cpu().numpy()
            G1 = (VtT.t() @ VtT / n_pts).cpu().numpy()
            H_theta = G0 + G1 + self.alpha*np.eye(self.p)
            Rk_all = np.array([self._R_integral(rv[k]).item()
                               for k in range(self.p)])
            mu0v = CF*Rk_all/self.c          # majorants for v_k(T)
            mu1v = Rk_all                    # majorants for v_k,t(T)
            n0 = np.sqrt(np.maximum(np.diag(G0), 0.0))
            n1 = np.sqrt(np.maximum(np.diag(G1), 0.0))
            E = (np.outer(n0, mu0v) + np.outer(mu0v, n0) + np.outer(mu0v, mu0v)
                 + np.outer(n1, mu1v) + np.outer(mu1v, n1)
                 + np.outer(mu1v, mu1v))
        return dict(J=J, g=np.array(gvec), eta_J=eta_J, eta_g=eta_g, res=res,
                    R=R, e_T=e_T, H_theta=H_theta, E=E)

    # ---- POST-HOC ONLY: modal Duhamel reference ---------------------------
    def validate(self, net, c, args, device):
        c = np.asarray(c, float)
        nt = 4001; t = np.linspace(0, self.T, nt); dt = t[1]-t[0]
        tt = torch.tensor(t.reshape(-1, 1))
        B = bspline_basis(tt/self.T, self.p).numpy()
        g = B @ c
        w = self.c*PI                          # first mode only (phi = sin pi x)
        # q'' + w^2 q = g(t), q(0)=q'(0)=0  ->  Duhamel
        s = np.sin(w*(t[-1]-t)); cs = np.cos(w*(t[-1]-t))
        q_T = np.trapezoid(g*s, t)/w if hasattr(np, "trapezoid") else np.trapz(g*s, t)/w
        qd_T = np.trapezoid(g*cs, t) if hasattr(np, "trapezoid") else np.trapz(g*cs, t)
        # u(x,T) = q_T sin(pi x); ||sin||_rms^2 = 1/2
        Jt = 0.5*(0.5*(q_T-0.15)**2) + 0.5*(0.5*qd_T**2) \
            + 0.5*self.alpha*float(c@c)
        with torch.no_grad():
            aT = torch.tensor(c, device=device).expand(self.xT.shape[0], self.p)
            uth = net(self.xT, aT).cpu().numpy().ravel()
        xs = self.xT[:, 0].cpu().numpy()
        err = float(np.sqrt(np.mean((uth - q_T*np.sin(PI*xs))**2)))
        cert = self.certify(net, c, args)
        return dict(J_true_modal=float(Jt), q_T=float(q_T), qdot_T=float(qd_T),
                    true_stateT_L2=err, certified_stateT_L2=cert["e_T"],
                    effectivity=cert["e_T"]/max(err, 1e-300),
                    energy_used=float(c@c), energy_max=args.energy_max)


if __name__ == "__main__":
    pr = base_parser("case4", "results/case4")
    pr.add_argument("--p", type=int, default=12)
    pr.add_argument("--wave_c", type=float, default=1.0)
    pr.add_argument("--T", type=float, default=1.0)
    pr.add_argument("--energy_max", type=float, default=9.0)
    # WIDER SURROGATE (width 128).  At width 64 (13,505 parameters) for
    # p = 12 the eta_g plateau sits far above the gate floor and extra
    # training barely lowers it -- a capacity limit, not a training-budget
    # limit.
    pr.set_defaults(delta0=1.0, n_cert=48, alpha=1e-3, width=128)
    a = apply_smoke(pr.parse_args())
    run_cpitr(WaveCase(a.p), a)
