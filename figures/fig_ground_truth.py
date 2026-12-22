#!/usr/bin/env python3
"""Per-case ground-truth figures of the paper's appendix (one four-panel
figure per test problem C1-C6): the seed-0 runs of the frozen surrogate,
CPITR and SA-CPITR against the reference optimum computed with the
classical solvers.

    (a) distance of the iterates to the reference optimum;
    (b) certified objective interval J_theta +- eta_J against the exact J(c_k);
    (c) returned controls against the reference optimal control;
    (d) predicted states with their certified pointwise error bands, and the
        exact state at the returned control, which every band contains.

The panels are drawn by figures/gt_panels.py; this script holds the
per-case zoom and inset settings.  For C6 panel (d) shows the bound the
runs actually used in the state constraint: the uniform margin
u_theta +- eps_inf, eps_inf = C_inf C_F ||r|| as certified at the returned
control (summary.json, validation.certified_Linf_margin); the script checks
that it encloses the exact state.

Inputs (read-only):
    <data>/derived/ground_truth/caseN.json, caseN_bands.json
    <data>/campaign/{sa_cpitr,cpitr}/case6_state_constraint/summary.json   (C6)
Outputs: <out>/fig_gt_case1.pdf ... fig_gt_case6.pdf

Usage, from the root of the supplement:
    python figures/fig_ground_truth.py                 # all six cases
    python figures/fig_ground_truth.py --cases 2 4
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from gt_panels import fig_case

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# y-axis label of panel (c) where it differs from the one in caseN.json:
# C2 load z(x) (time independent), C4 load z(x,t) = g(t) sin(pi x) at x = 1/2
CTRL_LABEL = {2: "$z(x)$", 4: "$z(1/2,t)$"}

# keyword arguments of gt_panels.panel_b / panel_c / panel_d per case
OPTS = {
    1: dict(panelB=dict(show_Jref=False, center_k=3, window_radius=0.4,
                        xlim=(2.9, 3.02), force_log=True, ylim=(5e-7, 2e-6),
                        rect=[0.315, 0.32, 0.37, 0.40]),
            panelC=dict(rect=[0.60, 0.39, 0.37, 0.40], ylim=(7.35, 7.55)),
            panelD=dict(ylim=(0.3780, 0.3785), dx=0.01)),
    2: dict(panelB=dict(show_Jref=False, lin_inset=True, main_bands=False,
                        center_k=5.5, window_radius=1.6, xlim=(3.8, 7.2),
                        rect=[0.07, 0.07, 0.33, 0.40], legend_loc="upper right"),
            panelC=dict(rect=[0.20, 0.05, 0.40, 0.42], y_decimals=2),
            panelD=dict(ylim=(3.316, 3.319), dx=0.012,
                        rect=(0.24, 0.05, 0.36, 0.38), legend_loc="upper right")),
    3: dict(panelB=dict(rect=[0.60, 0.45, 0.37, 0.43], window_radius=0.4,
                        center_k=2, force_log=False, legend_loc="lower left",
                        xlim=(1.99, 2.002)),
            panelC={},
            panelD=dict(ylim=(0.10095, 0.1012), dx=0.015)),
    4: dict(panelB=dict(rect=[0.60, 0.13, 0.37, 0.43], legend_loc="upper right",
                        center_k=2, window_radius=0.4, pad_factor=1.05),
            panelC=dict(inset=False),
            panelD=dict(ylim=(0.1075, 0.1105))),
    5: dict(panelB=dict(rect=[0.60, 0.13, 0.37, 0.43], legend_loc="upper right",
                        center_k=3, window_radius=1.5, pad_factor=1.3),
            panelC=dict(curve_pad=0.3),
            panelD=dict(ylim=(0.1425, 0.1435), dx=0.015)),
    6: dict(panelB=dict(rect=[0.25, 0.47, 0.37, 0.43], legend_loc="upper right"),
            panelC=dict(inset=False),
            panelD=dict(ylim=(0.0597, 0.0601), umax=0.06, x0=0.5)),
}


def load_case(data, n):
    gt = os.path.join(data, "derived", "ground_truth")
    with open(os.path.join(gt, f"case{n}.json")) as f:
        D = json.load(f)
    with open(os.path.join(gt, f"case{n}_bands.json")) as f:
        D["bands"] = json.load(f)
    if n in CTRL_LABEL:
        D["ctrl_label"] = CTRL_LABEL[n]
    if n == 6:
        use_c6_margin(D, data)
    return D


def use_c6_margin(D, data):
    """Replace the C6 state bands by the uniform L-infinity margin eps_inf
    of each run (the bound its state constraint u_theta + eps_inf <= u_max
    on Omega_sc = [0.4, 0.6] used) and check that it encloses the exact
    state at the returned control."""
    for arm, run in (("sa", "sa_cpitr"), ("cpitr", "cpitr")):
        with open(os.path.join(data, "campaign", run, "case6_state_constraint",
                               "summary.json")) as f:
            eps = json.load(f)["validation"]["certified_Linf_margin"]
        B = D["bands"]["arms"][arm]
        B["band"] = np.full(len(B["band"]), eps).tolist()
        err = np.abs(np.array(D["arms"][arm]["ret"]["u"]) - np.array(B["u_theta"]))
        assert (err <= eps).all(), f"C6 {arm}: eps_inf does not enclose the exact state"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6],
                    choices=[1, 2, 3, 4, 5, 6], help="test problems to draw")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"),
                    help="data folder of the supplement")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"),
                    help="output folder")
    A = ap.parse_args(argv)
    os.makedirs(A.out, exist_ok=True)
    for n in A.cases:
        D = load_case(A.data, n)
        fig_case(D, os.path.join(A.out, f"fig_gt_case{n}.pdf"), **OPTS[n])


if __name__ == "__main__":
    main()
