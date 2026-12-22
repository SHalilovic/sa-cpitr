#!/usr/bin/env python3
"""Figure 20 of the paper (App. G.3): certificates of the offline-trained surrogate at c0 for the
eight capacities of the calibration, relative to the p = 4 reference (campaign capacity, median of
three seeds), at p = 8 and p = 16.

Input: studies/control_dimension/results/b2_calibration.csv.  Writes
results/figures/fig_psweep_calibration.pdf and the plotted values fig_psweep_calibration_data.csv.
"""
import argparse, csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import C_TUBE, C_BOX, C_TOL
RC = {"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
      "legend.fontsize": 6.8, "xtick.labelsize": 6.5, "ytick.labelsize": 7,
      "axes.spines.top": False, "axes.spines.right": False}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cal", default=os.path.join(ROOT, "studies", "control_dimension", "results", "b2_calibration.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"))
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    out_pdf = os.path.join(A.out, "fig_psweep_calibration.pdf")
    out_csv = os.path.join(A.out, "fig_psweep_calibration_data.csv")
    R = [r for r in csv.DictReader(open(A.cal)) if r["p"] in ("8", "16")]
    keys = ["p", "width", "n_col", "offline_epochs", "eta_g_over_ref", "eta_J_over_ref", "eta_g_after_4_rounds", "offline_h"]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in R: w.writerow({k: r[k] for k in keys})
    plt.rcParams.update(RC)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, p, lab in zip(axs, ("8", "16"), "ab"):
        rows = [r for r in R if r["p"] == p]
        x = np.arange(len(rows))
        ax.bar(x - 0.19, [float(r["eta_g_over_ref"]) for r in rows], 0.36, color=C_TUBE, label=r"$\eta_g(c_0)$")
        ax.bar(x + 0.19, [float(r["eta_J_over_ref"]) for r in rows], 0.36, color=C_BOX, label=r"$\eta_J(c_0)$")
        ax.axhline(1.0, color=C_TOL, lw=0.9, ls=":", label="$p=4$, campaign capacity")
        ax.set_yscale("log"); ax.set_ylim(0.5, 60)
        ax.set_xticks(x)
        ax.set_xticklabels([f"w{r['width']}\n{int(r['n_col'])//1024}k pts\n{int(r['offline_epochs'])//1000}k ep." for r in rows])
        ax.set_title(f"({lab}) $p={p}$", fontsize=8)
        ax.grid(True, axis="y", lw=0.3, alpha=0.45)
    axs[0].set_ylabel("certificate at $c_0$ / $p=4$ reference", fontsize=7.5)
    axs[0].legend(loc="upper right", frameon=False, fontsize=6.6)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight"); print("wrote", out_pdf, out_csv)


if __name__ == "__main__":
    main()
