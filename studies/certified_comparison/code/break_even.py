#!/usr/bin/env python3
"""Break-even analysis: after how many optimizations does the surrogate pay off?

Notation (all times in seconds):
  t_s    cost of one high-fidelity PDE solve (state, tangent or adjoint;
         one common value, a simplification)
  T_off  offline training cost of the surrogate (residual-only, no solves)
  T_on   online cost of one SA-CPITR optimization without its solves
  N_a    solves per optimization spent by SA-CPITR (its anchors)
  N_cl   solves per optimization of a classical optimizer stopped by the
         same certified test (E2: SLSQP, tangent or adjoint convention)

For Q optimizations of the same parametrized PDE (other targets, weights,
constraints or tolerances, one trained surrogate):

  SA-CPITR : T_off + Q (T_on + N_a t_s)        classical : Q N_cl t_s

so the surrogate pays off for Q > Q* = T_off / (N_cl t_s - T_on - N_a t_s),
which requires N_cl t_s > T_on + N_a t_s, i.e. t_s > t_s^min = T_on/(N_cl - N_a)
(and N_cl > N_a).  A single optimization already pays off (Q* <= 1) once
t_s >= t_s^(1) = (T_off + T_on)/(N_cl - N_a).

T_off and T_on are taken from the logged SA-CPITR runs (offline_seconds and
wall_seconds - offline_seconds of summary.json; these runs used a GPU).
N_cl comes from results/e2_classical_certified.csv (run E2 first).  The
measured solve times of the reference solvers on this machine are reported
for orientation; they are from a different machine than T_off and T_on.

The formula leaves out what the certificate is worth: a classical optimizer
on the discretized problem gives no certified bound on the continuum
criticality unless it is equipped with the same majorants, and a frozen
surrogate followed by a failed terminal check gives no certified design at
all (E3).

Outputs (new files only):
  results/break_even.csv    per case and classical convention: N_cl, N_a,
                            T_off, T_on, t_s^min, t_s^(1), Q* at t_s = 1, 10,
                            60, 600, 3600 s
  data/break_even_curves.json  Q*(t_s) on a log grid of t_s, for the plot
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np

import common
from common import CASES, LABEL

TS_TABLE = [1.0, 10.0, 60.0, 600.0, 3600.0]


def q_star(T_off, T_on, N_cl, N_a, ts):
    den = N_cl * ts - T_on - N_a * ts
    return math.inf if den <= 0 else T_off / den


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--supp", default=None, help="root of the supplementary code")
    A = ap.parse_args(argv)
    root = common.supp_root(A.supp)
    e2 = list(csv.DictReader(open(os.path.join(common.RESULTS, "e2_classical_certified.csv"))))
    ts_grid = np.logspace(-4, 4, 321)
    rows, curves = [], []
    for key in CASES:
        S = common.summary(root, "sa_cpitr", key)
        T_off = float(S["offline_seconds"])
        T_on = float(S["wall_seconds"]) - T_off
        N_a = S["sa"]["n_state_solves"] + S["sa"]["n_tangent_solves"]
        sl = [r for r in e2 if r["case"] == LABEL[key] and r["optimizer"] == "SLSQP"
              and r["stopping"].startswith("certified")][0]
        conv = [("SLSQP, tangent convention", int(sl["solves_tangent_convention"])),
                ("SLSQP, adjoint convention", int(sl["solves_adjoint_convention"]))]
        for name, N_cl in conv:
            dN = N_cl - N_a
            ts_min = T_on / dN if dN > 0 else math.inf
            ts_one = (T_off + T_on) / dN if dN > 0 else math.inf
            row = dict(case=LABEL[key], classical=name, N_cl=N_cl, N_a=N_a, T_off_s=T_off, T_on_s=T_on,
                       ts_min_s=ts_min, ts_single_query_s=ts_one,
                       t_state_here_s=float(sl["t_state_median_here"]),
                       t_tangent_here_s=float(sl["t_tangent_median_here"]))
            for ts in TS_TABLE:
                row[f"Qstar_at_ts_{int(ts)}s"] = q_star(T_off, T_on, N_cl, N_a, ts)
            rows.append(row)
            curves.append(dict(case=LABEL[key], classical=name, N_cl=N_cl, N_a=N_a, T_off=T_off, T_on=T_on,
                               ts=ts_grid.tolist(),
                               Qstar=[q_star(T_off, T_on, N_cl, N_a, t) for t in ts_grid]))
            print(f"{LABEL[key]} {name:40s} N_cl={N_cl:4d} N_a={N_a:3d} T_off={T_off:7.1f} T_on={T_on:7.1f} "
                  f"t_s^min={ts_min:9.3g} s  t_s^(1)={ts_one:9.3g} s", flush=True)
    common.write_csv(os.path.join(common.RESULTS, "break_even.csv"), rows)
    common.write_json(os.path.join(common.DATA, "break_even_curves.json"), curves)


if __name__ == "__main__":
    main()
