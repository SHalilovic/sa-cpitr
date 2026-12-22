#!/usr/bin/env python3
"""Calibration probe of the sensitivity-poor surrogate (no trust-region loop, no anchor).

For one case and one sensitivity weight w: build the case exactly as the campaign
does (case configuration, campaign arguments, the given options), train the
parametric PINN offline with the loss of sens_weight.install(w), and evaluate the
surrogate certificate at probe controls

    c(d, u) = c* + d * u,   d in --dists,  u in {unit vector towards c0} + --n_dirs random unit vectors

around the reference optimum c*.  At every probe control it records the surrogate
quantities (J_theta, g_theta, eta_J, eta_g, chi_theta) and the exact ones
(reference solver; for C2 also the exact solution on the certificate grid) and
derives (with --refine_rounds R, a copy of the offline network is first refined at
the probe control with R rounds of the loop's refine_at, as the gradient gate does)

    bias      ||g_theta - g|| / ||g||                    (g: exact gradient)
    E_g       eta_g / ||g_theta - g||                    (gradient-certificate effectivity)
    E_J       eta_J / |J_theta - J|                      (C2: same grid, exact solution)
    dz        eta_J / (||g||^2 / (2 L))                  (L: largest eigenvalue of the
              surrogate Hessian; dz >= 1 means that a step that realizes the
              quadratic-model decrease cannot pass the certified ratio test)

Nothing here is used by a run.  Output: one CSV row per probe control (new file).

    python surrogate_probe.py --case case2 --w 0.01 --supp $SACPITR_SUPP --out probe_c2_w0.01.csv \\
        -- --width 16 --offline_scale 0.25 --seed 0
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=("case2", "case4"))
    ap.add_argument("--w", type=float, required=True, help="weight of the sensitivity terms in the loss")
    ap.add_argument("--supp", default=os.environ.get("SACPITR_SUPP"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--dists", default="3,1,0.3,0.1,0.03,0.01,0.003")
    ap.add_argument("--n_dirs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--refine_rounds", type=int, default=0,
                    help="refine a copy of the offline network at each probe control with this many rounds "
                         "of the loop's refine_at (as the gradient gate does) before evaluating it")
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != "--"]
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; give a new file name")
    src = os.path.join(os.path.abspath(a.supp), "src")
    sys.path.insert(0, src)
    sys.path.insert(0, HERE)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)

    import sens_weight
    sens_weight.install(a.w)
    import run_campaign
    import copy
    from cpitr_core import apply_smoke, refine_at, train_offline
    from sa_cpitr.case_config import read_case_config
    from sa_cpitr.run_hybrid import hybrid_parser

    mod_name = run_campaign.CASE_MODULES[a.case]
    cfg = read_case_config(mod_name, src)
    pr = hybrid_parser(a.case, "probe")
    cfg.apply(pr)
    args, _unk = pr.parse_known_args(list(run_campaign.CAMPAIGN_ARGS.get(a.case, [])) + rest)
    args = apply_smoke(args)
    mod = importlib.import_module(mod_name)
    case = cfg.build(run_campaign._find_case_class(mod), args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    scale = float(getattr(args, "offline_scale", 1.0))
    if scale != 1.0:
        args.offline_epochs = max(1, int(round(args.offline_epochs * scale)))
        args.refine_epochs = max(1, int(round(args.refine_epochs * scale)))
    net = case.build_net(args, device)
    t0 = time.time()
    train_offline(case, net, args, device)
    t_train = time.time() - t0

    # exact quantities: reference solver (both cases); C2 also exact solution on the grid
    sys.path.insert(0, os.path.join(HERE, "..", "..", "modeA_stress", "code"))
    import stress_common as sc
    T = sc.truth_tools(os.path.abspath(a.supp))
    ref = T["ref"][a.case]
    c_star = np.asarray(ref["c_ref"], float)
    c0 = np.asarray(case.c0, float)
    rng = np.random.default_rng(12345)
    dirs = [(c0 - c_star) / np.linalg.norm(c0 - c_star)]
    for _ in range(a.n_dirs):
        v = rng.normal(size=case.p)
        dirs.append(v / np.linalg.norm(v))
    rows = []
    for d in [float(x) for x in a.dists.split(",")]:
        for j, u in enumerate(dirs):
            c = c_star + d * u
            if case.bounds is not None:
                lo = np.array([b[0] for b in case.bounds]); hi = np.array([b[1] for b in case.bounds])
                if np.any(c < lo) or np.any(c > hi):
                    continue
            net_c = net
            if a.refine_rounds > 0:
                net_c = copy.deepcopy(net)
                net_c._ref_state = None
                for _ in range(a.refine_rounds):
                    refine_at(case, net_c, c, args, device)
            cert = case.certify(net_c, c, args)
            g_th = np.asarray(cert["g"], float)
            tr = sc.truth_at(T, a.case, c, None)
            g = np.asarray(tr["g_exact"], float)
            H = cert.get("H_theta")
            L = float(np.max(np.linalg.eigvalsh(np.asarray(H, float)))) if H is not None else float("nan")
            rec = dict(case=a.case, w=a.w, seed=args.seed, width=args.width, offline_epochs=args.offline_epochs,
                       refine_rounds=a.refine_rounds, refine_epochs=args.refine_epochs,
                       d=d, dir=j, c=json.dumps([float(v) for v in c]),
                       J_theta=float(cert["J"]), eta_J=float(cert["eta_J"]), eta_g=float(cert["eta_g"]),
                       g_norm=float(np.linalg.norm(g)), err_g=float(np.linalg.norm(g_th - g)),
                       bias=float(np.linalg.norm(g_th - g) / np.linalg.norm(g)),
                       cos=float(g_th @ g / (np.linalg.norm(g_th) * np.linalg.norm(g))),
                       E_g=float(cert["eta_g"]) / max(float(np.linalg.norm(g_th - g)), 1e-300),
                       L_theta=L, chi_exact=float(tr["chi_exact"]))
            if a.case == "case2":
                # exact solution on the certificate grid: J and its gradient with the same quadrature
                mod2 = importlib.import_module("case2_heat1d")
                xt = case.xt
                A = torch.tensor(c, device=device, dtype=xt.dtype).expand(xt.shape[0], 2)
                s = mod2.s_exact(xt, A, case.D)
                mis = s - case.target
                J = float(torch.mean(mis ** 2))
                rec.update(J_grid=J, E_J=float(cert["eta_J"]) / max(abs(float(cert["J"]) - J), 1e-300))
            rec["dz"] = float(cert["eta_J"]) / max(rec["g_norm"] ** 2 / (2 * L), 1e-300) if np.isfinite(L) else float("nan")
            rows.append(rec)
            print(f"d={d:<7g} dir={j} bias={rec['bias']:.3f} cos={rec['cos']:+.3f} E_g={rec['E_g']:.1f} "
                  f"eta_g/|g|={rec['eta_g'] / rec['g_norm']:.2f} dz={rec['dz']:.2e}"
                  + (f" E_J={rec['E_J']:.1f}" if "E_J" in rec else ""), flush=True)
    with open(a.out, "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows), offline training {t_train:.0f}s")


if __name__ == "__main__":
    main()
