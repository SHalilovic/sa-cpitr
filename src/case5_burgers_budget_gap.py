#!/usr/bin/env python3
r"""C5 with CERTIFIED SECOND-ORDER SENSITIVITIES -- steady viscous Burgers
(p = 16): the second-order chain of the optimality-gap certificate (H_theta,
E) extended to a state that is NONLINEAR in itself (quadratic advection).
This is the C5 module used in all runs (see src/run_campaign.py).

Same problem, constraints, first-order certificates, training and validation
as case5_burgers_budget.py -- this file only ADDS the export of the surrogate
reduced Hessian H_theta and the entrywise majorant E, so that certify_gap()
can produce a certified design-space radius ||c - c*||.

========================  DERIVATION  =====================================
State equation           -nu u'' + u u' = z,   u(0) = u(1) = 0,
                         z = sum_k c_k B_k    (cubic B-splines, p = 16).

First-order tangents     L_u w_k = B_k,     L_u w := -nu w'' + (u w)'.
Second-order tangents    differentiate once more in c_j:
                         L_u z_ij = -(w_i w_j)'.
(The operator acquires no new terms; the quadratic nonlinearity contributes
exactly the product source -(w_i w_j)'.  z_ij is symmetric in (i,j).)

Reduced objective        J = 1/2||u - u_d||^2 + alpha/2 |c|^2  gives the
EXACT reduced Hessian    H_ij = <w_i, w_j> + <u - u_d, z_ij> + alpha d_ij.

SURROGATE: H_theta,ij uses the network's u_th, w_th (one autodiff pass,
already present) and z_th (p extra passes: z_th rows are the Jacobian of
w_th in c).  The second-order residuals R2_ij = d^2 r / dc_i dc_j are rows
of the Jacobian of the first-order residuals rw_i -- by the same identity
used for rw itself, R2_ij is EXACTLY the residual of the second-order
tangent equation at the network quantities:
      R2_ij = nu z_th,ij'' - (u_th z_th,ij)' - (w_th,i w_th,j)'.

MAJORANTS (coercivity route, same constants as the first-order chain).
All bounds run through the linearized margin
      kappa_lin = nu - (||u_th||_inf + d_inf) C_F  > 0    (computed by the
first-order chain; certificates are declared invalid when it fails).  With
mu0 = C_F^2 ||r|| / kappa   (state, as in the first-order chain)  and, per
direction,
      muV_k     = C_F ( C_F ||rw_k|| + W_k mu0 ) / kappa_lin      (as there)
      muV_inf,k = (C_inf/C_F) muV_k,          W_k = ||w_th,k||_inf,
the error e_z = z_ij - z_th,ij satisfies  L_{u_true} e_z = -R2_ij
      + ((u_true - u_th) z_th,ij)' + (w_i w_j - w_th,i w_th,j)',
and testing with e_z gives, term by term,
      |<R2_ij, e_z>|                       <= C_F ||R2_ij||       ||e_z'||
      |<(u-u_th) z_th,ij, e_z'>|           <= Z_ij mu0            ||e_z'||
      |<w_i w_j - w_th,i w_th,j, e_z'>|    <= P_ij                ||e_z'||
with  Z_ij = ||z_th,ij||_inf  and, using  ||w_true,k||_inf <= W_k + muV_inf,k,
      P_ij = (W_i + muV_inf,i) muV_j + (W_j + muV_inf,j) muV_i
          >= || w_i w_j - w_th,i w_th,j ||_{L2}.
Hence  ||z_ij - z_th,ij|| <= muZ_ij
       = C_F ( C_F ||R2_ij|| + Z_ij mu0 + P_ij ) / kappa_lin,
and the entry majorant has the same algebra as in C3:
      E_ij = nW_i muV_j + nW_j muV_i + muV_i muV_j
             + ||z_th,ij|| mu0 + (||u_th - u_d|| + mu0) muZ_ij
      >= |H_ij - H_theta,ij|,       nW_k = ||w_th,k||_{L2}.

The Hessian VARIES with c (hessian_constant=False), so the core runs the
monitored-M_H route: the certificate is LOCAL (a ball around the returned
control) and conditional on the Hessian-Lipschitz assumption (monitored M_H),
as in C3.

LIMITATION: every second-order majorant carries 1/kappa_lin (~6.5x at
nu = 0.2, where kappa_lin ~ 0.154), the product term P couples ALL pairs,
and the training loss never sees the second-order residuals R2 -- they are
certified, not optimized.  If ||E||_2 >= lambda_min(H_theta) the gap is
reported as 'surrogate not accurate enough' (mu_hat <= 0); this is a
measured outcome, not an error.

COST CONTROL: assembling H_theta/E costs 2p extra backward passes and a p^2
loop.  certify() is called ~10-20x per TR iteration inside the gate loops,
so the block is computed ONLY when the core requests it (case.want_hessian,
set immediately before the terminal certification -- which also covers the
M_H probes and the validation) or when --hessian_every is passed.  The
trust-region loop itself runs at the speed of case5_burgers_budget.py.

Run alone, this module executes the solver-free CPITR loop:

  python src/case5_burgers_budget_gap.py --outdir results/case5_gap [--smoke]
"""
import math, numpy as np, torch
from cpitr_core import dgrad, l2, run_cpitr, base_parser, apply_smoke, PI
from case4_wave_spline import bspline_basis
from case5_burgers_budget import BurgersCase, CF, CINF


class BurgersGapCase(BurgersCase):
    name = "case5_burgers_budget_gap"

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
            if not ok:                     # certificate invalid at this point
                g = [torch.mean(mis*W[:, k:k+1]).item() + self.alpha*cv[k]
                     for k in range(self.p)]
                return dict(J=J, g=np.array(g), eta_J=float("inf"),
                            eta_g=float("inf"), res=nr, kappa=0.0, valid=0)
            mu0 = CF**2*nr/kappa
            # kappa_lin: see the note on the linearized coercivity margin in
            # case5_burgers_budget.py
            kappa_lin = self.nu - (U + dinf)*CF
            if kappa_lin <= 0:             # certificate invalid
                g = [torch.mean(mis*W[:, k:k+1]).item() + self.alpha*cv[k]
                     for k in range(self.p)]
                return dict(J=J, g=np.array(g), eta_J=float("inf"),
                            eta_g=float("inf"), res=nr, kappa=kappa,
                            kappa_lin=kappa_lin, valid=0)
            g, eg = [], []
            W_inf = np.empty(self.p); nW = np.empty(self.p)
            muV = np.empty(self.p)
            for k in range(self.p):
                wk = W[:, k:k+1]
                W_inf[k] = wk.abs().max().item()
                nW[k] = l2(wk).item()
                # tangent residual + operator perturbation ((u-u_th) w)' term
                muV[k] = CF*(CF*l2(rw[k]).item() + W_inf[k]*mu0) / kappa_lin
                g.append(torch.mean(mis*wk).item() + self.alpha*cv[k])
                eg.append(mu0*nW[k] + (um+mu0)*muV[k])
            eta_g = float(np.sqrt(sum(e*e for e in eg)))
            eta_J = 0.5*(2*um+mu0)*mu0
        out = dict(J=J, g=np.array(g), eta_J=eta_J, eta_g=eta_g, res=nr,
                   kappa=kappa, kappa_lin=kappa_lin, mu0=mu0, valid=1)
        # ---- LAZY second-order block (see module docstring, COST CONTROL) --
        if bool(getattr(self, "want_hessian", False)
                or getattr(args, "hessian_every", False)):
            H_theta, E = self._second_order(W, rw, ct, mis, mu0, um,
                                            kappa_lin, W_inf, nW, muV)
            out.update(H_theta=H_theta, E=E, hessian_constant=False)
        return out

    # ---- certified second-order sensitivities for the ADVECTIVE state -----
    def _second_order(self, W, rw, ct, mis, mu0, um, kappa_lin,
                      W_inf, nW, muV):
        """Assemble H_theta and the entry majorants E (module docstring).

        z_th,ij and R2_ij are rows of the Jacobians of the already-computed
        first-order objects: O(p) backward passes total, not O(p^2), because
        each pass returns a full Jacobian row.  Same pattern as C3.
        """
        p_ = self.p
        Z = [dgrad(W[:, i:i+1], ct) for i in range(p_)]    # Z[i][:,j] = z_ij
        R2 = [dgrad(rw[i], ct) for i in range(p_)]         # R2[i][:,j]
        with torch.no_grad():
            muV_inf = (CINF/CF) * muV       # same residual, L-infinity grade
            Wbar = W_inf + muV_inf          # certified ||w_true,k||_inf
            H = np.zeros((p_, p_)); E = np.zeros((p_, p_))
            for i in range(p_):
                for j in range(p_):
                    zij = Z[i][:, j:j+1]
                    nz = l2(zij).item()
                    z_inf = zij.abs().max().item()
                    # product-source term  -(w_i w_j)'  mismatch
                    P = Wbar[i]*muV[j] + Wbar[j]*muV[i]
                    # ---- muZ_ij: coercivity bound on ||z_ij - z_th,ij|| ----
                    muZ = CF*(CF*l2(R2[i][:, j:j+1]).item()
                              + z_inf*mu0 + P) / kappa_lin
                    # ---- surrogate Hessian entry and its majorant ----------
                    H[i, j] = (torch.mean(W[:, i]*W[:, j]).item()
                               + torch.mean(mis.squeeze()*zij.squeeze()).item()
                               + (self.alpha if i == j else 0.0))
                    E[i, j] = (nW[i]*muV[j] + nW[j]*muV[i] + muV[i]*muV[j]
                               + nz*mu0 + (um + mu0)*muZ)
            H = 0.5*(H + H.T); E = 0.5*(E + E.T)   # symmetrize (z_ij = z_ji)
        return H, E


if __name__ == "__main__":
    pr = base_parser("case5_gap", "results/case5_gap")
    pr.add_argument("--p", type=int, default=16)
    pr.add_argument("--nu", type=float, default=0.20,
                    help="viscosity; larger => larger coercivity margin kappa => tighter certificate")
    pr.add_argument("--power_max", type=float, default=3.0,
                    help="|c|^2 budget; 3.0 makes the constraint ACTIVE at the optimum")
    pr.add_argument("--c_rad", type=float, default=3.0)
    # same defaults as case5_burgers_budget.py (incl. width 128)
    pr.set_defaults(delta0=1.0, n_cert=192, alpha=1e-3, width=128)
    a = apply_smoke(pr.parse_args())
    run_cpitr(BurgersGapCase(a.p), a)
