#!/usr/bin/env python3
"""C3 -- 1D semilinear elliptic problem (nonlinear control-to-state map):
PINN surrogate, first- and second-order certificates.

  -u'' + u^3 = z,  u(0)=u(1)=0,  z = sum_k c_k sqrt2 sin(k pi x), p = 4
  min_c  1/2||u-u_d||^2 + alpha/2 |c|^2,  u_d = 0.2 sin(pi x), alpha = 1e-2.

Certificate: monotonicity of t->t^3 gives C_stab = 1, hence
||e|| <= C_F^2||r|| =: mu0 and ||e||_inf <= C_inf C_F ||r||.  The TANGENT
equation -w'' + 3u^2 w = phi_k carries a coefficient-perturbation term:
||w_k - w_th,k|| <= C_F^2( ||r_w,k|| + 3 M_u W_k mu0 ),  M_u = 2||u_th||_inf
+ ||e||_inf, W_k = ||w_th,k||_inf -- all computable.  The state is nonlinear
in c, so the certified second-order sensitivities (_second_order) include the
misfit-curvature term.  FD-Newton reference: VALIDATION ONLY (quarantined).
The runs use this module through src/run_campaign.py; run alone it executes
the solver-free CPITR loop:

  python src/case3_semilinear1d.py --outdir results/case3 [--smoke]
"""
import math, numpy as np, torch, torch.nn as nn
from cpitr_core import (Case, MLP, dgrad, l2, run_cpitr, base_parser,
                        apply_smoke, PI,
                        weighted_residual_loss)

CF, CINF = 1.0/PI, 1.0/math.sqrt(2.0)


class Net(nn.Module):
    def __init__(self, p, w, d):
        super().__init__(); self.mlp = MLP(1+p, w, d)

    def forward(self, x, c):
        return x*(1-x)*self.mlp(torch.cat([x, c/2.0], 1))


class SemilinearCase(Case):
    name = "case3_semilinear1d"
    basis_note = ("sqrt2 sin(k pi x): L2-ORTHONORMAL on (0,1).  Coefficient "
                  "Euclidean norm EQUALS the L2(Omega) norm of the control "
                  "exactly -- the only case in the suite for which the "
                  "trust region is literally an L2 ball on the function")

    def __init__(self, p=4):
        self.p = p; self.c0 = np.zeros(p); self.bounds = None

    def build_net(self, args, device):
        self.alpha = args.alpha
        n = args.n_cert; h = 1.0/n
        self.x = torch.linspace(h/2, 1-h/2, n, device=device).reshape(-1, 1)
        self.ud = 0.2*torch.sin(PI*self.x); self.device = device
        return Net(self.p, args.width, args.depth).to(device)

    def sample_controls(self, n, device, args):
        return (2*args.c_rad*torch.rand(n, self.p, device=device)
                - args.c_rad).requires_grad_(True)

    def _pack(self, net, x, c):
        u = net(x, c); ux = dgrad(u, x); uxx = dgrad(ux, x)
        modes = torch.cat([math.sqrt(2.)*torch.sin((k+1)*PI*x)
                           for k in range(self.p)], 1)
        z = (modes*c).sum(1, keepdim=True)
        r = uxx - u**3 + z
        W = dgrad(u, c); rw = []
        for k in range(self.p):
            wk = W[:, k:k+1]
            rw.append(dgrad(dgrad(wk, x), x) - 3*u**2*wk
                      + math.sqrt(2.)*torch.sin((k+1)*PI*x))
        return u, r, W, rw

    def physics_loss(self, net, c, args, device):
        x = torch.rand(args.n_col, 1, device=device, requires_grad=True)
        c = c.requires_grad_(True)
        _, r, _, rw = self._pack(net, x, c)
        return weighted_residual_loss(r, list(rw), args)

    def certify(self, net, c, args):
        x = self.x.clone().requires_grad_(True)
        ct = torch.tensor(np.asarray(c, float), device=self.device
                          ).expand(x.shape[0], self.p).clone().requires_grad_(True)
        u, r, W, rw = self._pack(net, x, ct)
        mis = u - self.ud
        with torch.no_grad():
            nr = l2(r).item(); mu0 = CF**2*nr; einf = CINF*CF*nr
            Mu = 2*u.abs().max().item() + einf
            um = l2(mis).item(); cv = np.asarray(c, float)
            J = 0.5*torch.mean(mis**2).item() + 0.5*self.alpha*float(cv@cv)
            g, eg = [], []
            for k in range(self.p):
                wk = W[:, k:k+1]; Wi = wk.abs().max().item()
                mu1 = CF**2*(l2(rw[k]).item() + 3*Mu*Wi*mu0)
                g.append(torch.mean(mis*wk).item() + self.alpha*cv[k])
                eg.append(mu0*l2(wk).item() + (um+mu0)*mu1)
            eta_g = float(np.sqrt(sum(e*e for e in eg)))
            eta_J = 0.5*(2*um+mu0)*mu0
        H_theta, E = self._second_order(net, x, ct, u, r, W, rw, mis,
                                        mu0, einf, um, args)
        return dict(J=J, g=np.array(g), eta_J=eta_J, eta_g=eta_g, res=nr,
                    mu0=mu0, H_theta=H_theta, E=E, hessian_constant=False)

    # ---- certified second-order sensitivities (optimality gap) ------------
    def _second_order(self, net, x, ct, u, r, W, rw, mis, mu0, einf, um, args):
        """Assemble H_theta and the entrywise majorants E (|H - H_theta| <= E;
        second-order tangent lemma and entrywise Hessian majorant of the
        paper) for the SEMILINEAR case, where the state is NONLINEAR in c,
        so the misfit-curvature block <u-u_d, z_ij> does not vanish.

        z_theta,ij = d^2 u_theta / dc_i dc_j and the second-order tangent
        residual R2_ij = d^2 r / dc_i dc_j are both obtained by differentiating
        the already-computed first-order objects once more in c -- O(p)
        backward passes total, not O(p^2), because each pass returns a full
        Jacobian row.
        """
        p_ = self.p
        # second derivatives of the state and of the residual, row by row
        Z = [dgrad(W[:, i:i+1], ct) for i in range(p_)]      # Z[i][:,j] = z_ij
        R2 = [dgrad(rw[i], ct) for i in range(p_)]           # R2[i][:,j]
        with torch.no_grad():
            # --- graded majorants (L2, H1, Linfty grades) -------------------
            muS, muS_inf = mu0, einf
            muV = np.array([CF**2*(l2(rw[k]).item()
                                   + 3*(2*u.abs().max().item()+einf)
                                   * W[:, k].abs().max().item()*mu0)
                            for k in range(p_)])
            muV_inf = muV/(CF**2)*(CINF*CF)      # same residual, Linfty grade
            u_inf = u.abs().max().item()
            U_inf = u_inf + muS_inf
            Wt_inf = np.array([W[:, k].abs().max().item() for k in range(p_)])
            W_inf = Wt_inf + muV_inf
            nW = np.array([l2(W[:, k:k+1]).item() for k in range(p_)])

            H = np.zeros((p_, p_)); E = np.zeros((p_, p_))
            for i in range(p_):
                for j in range(p_):
                    zij = Z[i][:, j:j+1]
                    nz = l2(zij).item(); nz_inf = zij.abs().max().item()
                    # ---- mu_Z,ij >= ||z_ij - z_th,ij|| (second-order tangent)
                    P_rhs = (W_inf[i]*W_inf[j]*muS
                             + u_inf*W_inf[j]*muV[i]
                             + u_inf*Wt_inf[i]*muV[j])
                    P_op = (U_inf + u_inf)*nz_inf*muS
                    muZ = CF**2*(l2(R2[i][:, j:j+1]).item()
                                 + 6*P_rhs + 3*P_op)
                    # ---- surrogate Hessian and entry majorant --------------
                    H[i, j] = (torch.mean(W[:, i]*W[:, j]).item()
                               + torch.mean(mis.squeeze()*zij.squeeze()).item()
                               + (self.alpha if i == j else 0.0))
                    E[i, j] = (nW[i]*muV[j] + nW[j]*muV[i] + muV[i]*muV[j]
                               + nz*muS + (um + muS)*muZ)
            H = 0.5*(H + H.T); E = 0.5*(E + E.T)     # symmetrize (z_ij=z_ji)
        return H, E

    # ---- POST-HOC ONLY: FD Newton reference (quarantined) -----------------
    def _fd(self, c, n=2001):
        h = 1.0/(n-1); x = np.linspace(0, 1, n)
        z = sum(c[k]*math.sqrt(2)*np.sin((k+1)*PI*x) for k in range(len(c)))
        u = np.zeros(n)
        for _ in range(60):
            F = (-(np.roll(u, -1)-2*u+np.roll(u, 1))/h**2 + u**3 - z)[1:-1]
            b = 2.0/h**2 + 3*u[1:-1]**2; a = cc = -1.0/h**2*np.ones(n-3)
            d = -F.copy(); bb = b.copy()
            for i in range(1, len(bb)):
                m = a[i-1]/bb[i-1]; bb[i] -= m*cc[i-1]; d[i] -= m*d[i-1]
            du = np.zeros_like(d); du[-1] = d[-1]/bb[-1]
            for i in range(len(bb)-2, -1, -1):
                du[i] = (d[i]-cc[i]*du[i+1])/bb[i]
            u[1:-1] += du
            if np.max(np.abs(du)) < 1e-12: break
        return x, u

    def validate(self, net, c, args, device):
        c = np.asarray(c, float); x, u = self._fd(c)
        ud = 0.2*np.sin(PI*x)
        Jt = 0.5*np.trapezoid((u-ud)**2, x) + 0.5*self.alpha*float(c@c) \
            if hasattr(np, "trapezoid") else \
            0.5*np.trapz((u-ud)**2, x) + 0.5*self.alpha*float(c@c)
        with torch.no_grad():
            ct = torch.tensor(c, device=device).expand(self.x.shape[0], self.p)
            uth = net(self.x, ct).cpu().numpy().ravel()
        ug = np.interp(self.x.cpu().numpy().ravel(), x, u)
        err = float(np.sqrt(np.mean((uth-ug)**2)))
        cert = self.certify(net, c, args)
        return dict(J_true=float(Jt), true_state_L2=err,
                    certified_state_L2=cert["mu0"],
                    effectivity=cert["mu0"]/max(err, 1e-300))


if __name__ == "__main__":
    pr = base_parser("case3", "results/case3")
    pr.add_argument("--p", type=int, default=4)
    pr.add_argument("--c_rad", type=float, default=2.0)
    pr.set_defaults(delta0=0.5, n_cert=256)
    a = apply_smoke(pr.parse_args())
    run_cpitr(SemilinearCase(a.p), a)
