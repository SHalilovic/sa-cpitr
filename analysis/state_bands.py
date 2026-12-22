#!/usr/bin/env python3
"""Certified pointwise state-error bands of the returned networks (C1-C6).

For every case and both certified arms (solver-free CPITR = solve budget 0,
SA-CPITR = budget 5) the trained network of the run is evaluated at the
returned control, its PDE residual r = N(u_theta; c) is formed with
forward-mode derivatives, and the error e = u(c) - u_theta(c) is bounded
pointwise through the Green's function of each case's error equation,

    |e(x)| <= ||G(x, .)||_{L2} ||r||_{L2}          (Cauchy-Schwarz);

the network satisfies the boundary and initial conditions exactly (through
its mask), so the error equation has homogeneous data:

  C1  -Lap e = r on (0,1)^2, Dirichlet (slice y = 1/2):
      ||G(x,.)||^2 = sum_{m,n} 4 sin^2(m pi x) sin^2(n pi y) / (pi^4 (m^2+n^2)^2)
      (series of positive terms, truncated with an explicit tail bound);
  C2  e_t - D e_xx = r on Q = (0,1)^2, e(0) = 0 (at t = T):
      ||G(x,T;.)||^2 = sum_k 2 sin^2(k pi x) (1 - exp(-2 D k^2 pi^2 T)) / (2 D k^2 pi^2);
  C3  -e'' + q e = r, q = u^2 + u u_theta + u_theta^2 >= 0: by the comparison
      principle 0 <= G_q <= G_0, the kernel of -d^2/dx^2, and
      ||G_0(x,.)|| = x(1-x)/sqrt(3);
  C4  e_tt - c^2 e_xx = -r, e(0) = e_t(0) = 0 (at t = T):
      |e(x,T)| <= sqrt(x(1-x))/c * int_0^T ||r(.,t)|| dt  (Duhamel, and
      sum_k 2 sin^2(k pi x)/(k pi)^2 = x(1-x));
  C5  -nu e'' + (m e)' = r, m = (u+u_theta)/2: the coercivity margin kappa of
      the verified fixed point (as in src/case5_burgers_budget.py) gives
      ||e'|| <= C_F ||r|| / kappa and |e(x)| <= sqrt(x(1-x)) ||e'||;
  C6  -e'' = r: as C3 with q = 0.

The residual norms are evaluated on fine tensor/midpoint grids (4096
midpoints in 1D, 256 x 256 in 2D), i.e. the bands hold up to quadrature, as
every grid-evaluated certificate of the campaign.  Two checks guard the
result: the network evaluation must reproduce the run's logged residual norm
on the run's own certification grid (the relative mismatch is recorded as
res_match_rel), and every band must contain the exact state of the reference
solver (taken from the ground-truth file); the script stops otherwise.

The networks are read from the checkpoints WITHOUT torch (torch-free reader
of analysis/network_quadrature_bound.py); numpy only.  The returned control
is the one of the run: model_best.pt when the run returned its best
certified iterate, model_final.pt otherwise.  The bands are the shaded state
bands of the ground-truth figures.

Usage (from the root of the supplement):

    python analysis/state_bands.py
    python analysis/state_bands.py --gt results/ground_truth     # after analysis/ground_truth.py

Inputs : data/campaign/{cpitr,sa_cpitr}/<case>/{summary.json,log.csv,model_best.pt,model_final.pt},
         data/derived/ground_truth/caseN.json (plot grid, returned control, exact state)
Outputs: results/ground_truth/caseN_bands.json (N = 1..6);
         data/derived/ground_truth/caseN_bands.json is this output.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
for _p in (HERE, SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PI = math.pi
RUN = {"case1": "case1_poisson2d_scalarA", "case2": "case2_heat1d_twoparam",
       "case3": "case3_semilinear1d", "case4": "case4_wave_spline",
       "case5": "case5_burgers_budget_gap", "case6": "case6_state_constraint"}
ARMDIR = {"sa": "sa_cpitr", "cpitr": "cpitr"}


# ------------------------------------------------------------------ network
def mlp_jets(Ws, bs, Z, dirs):
    """Value and, for each input index in `dirs`, first and second directional
    derivatives of the tanh MLP at the rows of Z.  Returns (v, {i: (d1, d2)})."""
    out = {}
    h = Z
    jets = {i: (np.zeros_like(Z), np.zeros_like(Z)) for i in dirs}
    for i in dirs:
        jets[i][0][:, i] = 1.0
    nL = len(Ws)
    for l, (W, b) in enumerate(zip(Ws, bs)):
        a = h @ W.T + b
        aj = {i: (d1 @ W.T, d2 @ W.T) for i, (d1, d2) in jets.items()}
        if l < nL - 1:
            t = np.tanh(a)
            s = 1.0 - t * t
            h = t
            jets = {i: (s * a1, s * a2 - 2.0 * t * s * a1 * a1) for i, (a1, a2) in aj.items()}
        else:
            h = a
            jets = aj
    for i, (d1, d2) in jets.items():
        out[i] = (d1[:, 0], d2[:, 0])
    return h[:, 0], out


def load_net(path):
    from network_quadrature_bound import weights_from_pt
    return weights_from_pt(path)


def bsp(t, p):
    from solvers.basis import bspline_basis
    return bspline_basis(t, p)


# ------------------------------------------------------- per-case residuals
def resid_1d(case, Ws, bs, c, x, p):
    """C3, C5, C6: u = x(1-x) N(x, c/s); returns u, u', u'' on x."""
    scale = {"case3": 2.0, "case5": 1.0, "case6": 4.0}[case]
    Z = np.column_stack([x, np.tile(np.asarray(c) / scale, (len(x), 1))])
    N, J = mlp_jets(Ws, bs, Z, [0])
    N1, N2 = J[0]
    m, m1, m2 = x * (1 - x), 1 - 2 * x, -2.0
    return m * N, m1 * N + m * N1, m2 * N + 2 * m1 * N1 + m * N2


def state_and_residual(case, Ws, bs, c, prm):
    """Residual norm of the network at c on the grid of `prm` and, per case,
    the quantities the band needs (C2: space-time norm; C4: int_0^T ||r(.,t)|| dt;
    C5: coercivity margin of the verified fixed point)."""
    c = np.asarray(c, float)
    if case == "case1":
        n = prm["n"]
        xs = (np.arange(n) + 0.5) / n
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        x, y = X.ravel(), Y.ravel()
        Z = np.column_stack([x, y, np.full_like(x, c[0] / 10.0)])
        N, J = mlp_jets(Ws, bs, Z, [0, 1])
        (Nx, Nxx), (Ny, Nyy) = J[0], J[1]
        mx, my = x * (1 - x), y * (1 - y)
        lap = (-2 * my * N + 2 * (1 - 2 * x) * my * Nx + mx * my * Nxx
               - 2 * mx * N + 2 * (1 - 2 * y) * mx * Ny + mx * my * Nyy)
        r = lap + c[0] * np.sin(PI * x) * np.sin(PI * y)
        return dict(res=float(np.sqrt(np.mean(r ** 2))))
    if case in ("case2", "case4"):
        n = prm["n"]
        T = prm["T"]
        xs = (np.arange(n) + 0.5) / n
        ts = (np.arange(n) + 0.5) / n * T
        X, TT = np.meshgrid(xs, ts, indexing="ij")
        x, t = X.ravel(), TT.ravel()
        if case == "case2":
            Z = np.column_stack([x, t, np.tile(c / 6.0, (len(x), 1))])
            N, J = mlp_jets(Ws, bs, Z, [0, 1])
            (Nx, Nxx), (Nt, _) = J[0], J[1]
            mx = x * (1 - x)
            uxx = t * (-2 * N + 2 * (1 - 2 * x) * Nx + mx * Nxx)
            ut = mx * (N + t * Nt)
            f = c[0] * np.sin(PI * x) + c[1] * np.sin(2 * PI * x)
            r = f - ut + prm["D"] * uxx
            return dict(res=float(np.sqrt(np.mean(r ** 2))),
                        res_L2Q=float(np.sqrt(np.mean(r ** 2) * T)))
        Z = np.column_stack([x, t, np.tile(c, (len(x), 1))])
        N, J = mlp_jets(Ws, bs, Z, [0, 1])
        (Nx, Nxx), (Nt, Ntt) = J[0], J[1]
        mx = x * (1 - x)
        uxx = t * t * (-2 * N + 2 * (1 - 2 * x) * Nx + mx * Nxx)
        utt = mx * (2 * N + 4 * t * Nt + t * t * Ntt)
        g = bsp(t / T, len(c)) @ c
        r = utt - prm["wave_c"] ** 2 * uxx - g * np.sin(PI * x)
        rr = r.reshape(n, n)
        per_t = np.sqrt(np.mean(rr ** 2, axis=0))
        R = float(np.sum(per_t) * T / n)
        return dict(res=float(np.sqrt(np.mean(r ** 2))), R=R)
    # 1D elliptic
    n = prm["n"]
    x = (np.arange(n) + 0.5) / n
    u, u1, u2 = resid_1d(case, Ws, bs, c, x, len(c))
    if case == "case3":
        z = (np.sqrt(2.0) * np.sin(np.outer(x, np.arange(1, len(c) + 1)) * PI)) @ c
        r = u2 - u ** 3 + z
    elif case == "case5":
        z = bsp(x, len(c)) @ c
        r = prm["nu"] * u2 - u * u1 + z
    else:
        z = bsp(x, len(c)) @ c
        r = u2 + z
    out = dict(res=float(np.sqrt(np.mean(r ** 2))))
    if case == "case5":
        CF, CINF = 1.0 / PI, 1.0 / math.sqrt(2.0)
        U = float(np.max(np.abs(u)))
        nr = out["res"]
        a = 0.5 * CF
        b = prm["nu"] - U * CF
        disc = b * b - 4 * a * CINF * CF * nr
        if b <= 0 or disc < 0:
            raise SystemExit("C5: the verified fixed point does not close")
        d = (b - math.sqrt(disc)) / (2 * a)
        out.update(kappa=float(b - a * d), dinf=float(d), U=U)
    return out


def predicted_state(case, Ws, bs, c, g, prm):
    """u_theta(c) on the plotting grid g (C1 slice y = 1/2; C2, C4 at t = T)."""
    c = np.asarray(c, float)
    if case == "case1":
        Z = np.column_stack([g, np.full_like(g, 0.5), np.full_like(g, c[0] / 10.0)])
        N, _ = mlp_jets(Ws, bs, Z, [])
        return g * (1 - g) * 0.25 * N
    if case == "case2":
        T = prm["T"]
        Z = np.column_stack([g, np.full_like(g, T), np.tile(c / 6.0, (len(g), 1))])
        N, _ = mlp_jets(Ws, bs, Z, [])
        return g * (1 - g) * T * N
    if case == "case4":
        T = prm["T"]
        Z = np.column_stack([g, np.full_like(g, T), np.tile(c, (len(g), 1))])
        N, _ = mlp_jets(Ws, bs, Z, [])
        return g * (1 - g) * T * T * N
    u, _, _ = resid_1d(case, Ws, bs, c, g, len(c))
    return u


def kernel_norm(case, g, prm, K=4000):
    """||G(x,.)|| on the plotting grid (see the module docstring)."""
    if case == "case1":
        m = np.arange(1, K + 1)
        sy = np.sin(m * PI * 0.5) ** 2
        S = np.zeros_like(g)
        for mi in m:
            S += 4 * np.sin(mi * PI * g) ** 2 * np.sum(sy / (PI ** 4 * (mi ** 2 + m ** 2) ** 2))
        tail = 4 / PI ** 4 * 2 * (1 / (3 * K ** 3) + PI / (8 * K ** 2))
        return np.sqrt(S + tail)
    if case == "case2":
        D, T = prm["D"], prm["T"]
        k = np.arange(1, K + 1)
        lam = D * (k * PI) ** 2
        w = (1 - np.exp(-2 * lam * T)) / (2 * lam)
        S = (2 * np.sin(np.outer(g, k) * PI) ** 2) @ w
        tail = 1.0 / (D * PI ** 2 * K)
        return np.sqrt(S + tail)
    if case == "case4":
        return np.sqrt(g * (1 - g)) / prm["wave_c"]
    if case == "case5":
        return np.sqrt(g * (1 - g)) / PI          # times ||r|| / kappa
    return g * (1 - g) / np.sqrt(3.0)             # C3, C6


def run_record(data, case, arm):
    """summary.json and log.csv rows of a campaign run."""
    d = os.path.join(data, "campaign", ARMDIR[arm], RUN[case])
    S = json.load(open(os.path.join(d, "summary.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "log.csv"))))
    return S, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement (holds campaign/)")
    ap.add_argument("--gt", default=None,
                    help="folder with the ground-truth files caseN.json "
                         "(default <data>/derived/ground_truth)")
    ap.add_argument("--cases", nargs="*", default=list(RUN))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ground_truth"),
                    help="output folder")
    A = ap.parse_args(argv)
    gt_dir = A.gt or os.path.join(A.data, "derived", "ground_truth")
    os.makedirs(A.out, exist_ok=True)
    for case in A.cases:
        outp = os.path.join(A.out, f"{case}_bands.json")
        D = json.load(open(os.path.join(gt_dir, f"{case}.json")))
        g = np.array(D["grid_state"])
        rec = dict(case=case, arms={})
        for arm in ("cpitr", "sa"):
            S, rows = run_record(A.data, case, arm)
            a = S["args"]
            prm = dict(n=4096 if case in ("case3", "case5", "case6") else 256,
                       T=float(a.get("T") or 1.0), D=float(a.get("diff") or 0.1),
                       wave_c=float(a.get("wave_c") or 1.0), nu=float(a.get("nu") or 0.2))
            ck = "model_best.pt" if S.get("returned_iterate") == "best" else "model_final.pt"
            Ws, bs = load_net(os.path.join(A.data, "campaign", ARMDIR[arm], RUN[case], ck))
            c = np.asarray(D["arms"][arm]["ret"]["c"], float)
            # (1) reproduce the run's residual norm on its certification grid
            prm_run = dict(prm, n=int(a["n_cert"]))
            run_res = state_and_residual(case, Ws, bs, c, prm_run)["res"]
            logged = [float(rw["res"]) for rw in rows if rw.get("res") not in (None, "")]
            rel = min(abs(run_res - L) / L for L in logged)
            # (2) residual on the fine grid and the pointwise band
            info = state_and_residual(case, Ws, bs, c, prm)
            kn = kernel_norm(case, g, prm)
            if case == "case4":
                band = kn * info["R"]
            elif case == "case5":
                band = kn * info["res"] / info["kappa"]
            else:
                norm = info.get("res_L2Q", info["res"])
                band = kn * norm
            u_th = predicted_state(case, Ws, bs, c, g, prm)
            u_ex = np.array(D["arms"][arm]["ret"]["u"])
            err = np.abs(u_ex - u_th)
            ok = bool(np.all(err <= band * (1 + 1e-9) + 1e-15))
            rec["arms"][arm] = dict(checkpoint=ck, u_theta=u_th.tolist(), band=band.tolist(),
                                    res_fine=info["res"], res_run_grid=run_res,
                                    res_match_rel=rel, contains_exact=ok,
                                    max_err=float(err.max()), max_band=float(band.max()),
                                    **{k: v for k, v in info.items() if k != "res"})
            print(f"{case} {arm}: ckpt {ck}; res(run grid) {run_res:.4e} vs log (rel {rel:.1e}); "
                  f"max |u - u_theta| {err.max():.2e}, max band {band.max():.2e}, contains: {ok}")
            if not ok:
                sys.exit(f"{case} {arm}: band does not contain the exact state; not written")
        json.dump(rec, open(outp, "w"))
        print(f"wrote {outp}")


if __name__ == "__main__":
    main()
