# Certified comparison

CPU experiments on the six cases. They read the logged campaign (`data/campaign/`), the derived
ground truth (`data/derived/`) and the reference solvers (`src/solvers/`) of this repository and
write only into this folder. Every writer refuses to overwrite an existing output.

| | question | script | outputs | paper |
|---|---|---|---|---|
| E2 | How many PDE solves does the classical optimizer of the reference optima need when it is stopped by the anchored terminal test χ_a + η_g^a ≤ tol? | `e2_classical_certified.py`, `certified_slsqp.py` | `results/e2_classical_certified.csv`, `e2_summary.json`, `data/e2_traces.json`, `figures/e2_solves_to_certified.pdf` | Table 7, Figure 3a |
| BE | After how many optimizations does the offline training pay off, as a function of the cost of one solve? | `break_even.py` (after E2) | `results/break_even.csv`, `data/break_even_curves.json`, `figures/break_even.pdf` | App. F.4 |
| E3 | What do a frozen surrogate or CPITR followed by a solver check at the returned control give, and what does repairing a failed check cost? | `e3_terminal_only.py` | `results/e3_terminal_only*.csv`, `data/e3_*.json`, `figures/e3_terminal_only.pdf` | Table 16 |
| E7 | Do the steps accepted after the refinement budget of the gradient gate ran out decrease the true objective? | `e7_gate_stall_audit.py` | `results/e7_*`, `figures/e7_stalled_steps.pdf` | App. F.5, Table 9 |
| E6b | How do the network certificates at the returned controls change when the certification grid is refined 2 to 16 times? | `e6b_grid_refinement.py` (needs torch) | `results/e6b_grid_refinement*.csv`, `data/e6b_*.json`, `figures/e6b_grid_refinement.pdf` | App. F.6 |
| E1 | Does a complete C3 run whose certificates include the quadrature remainder (validated enclosures) make the same decisions as the grid run? | `e1_validated_c3.py`, `e1_compare.py` (needs torch) | `data/e1_runs/`, `results/e1_comparison_*`, `figures/e1_validated_c3.pdf` | Table 11 |

Solves are counted as in the paper. A gradient costs one state solve and p tangent solves
(tangent convention), or one state and one adjoint solve where an adjoint exists (adjoint
convention, counted, not implemented). SLSQP runs on the reference discretization from the
campaign's c0 with objective and gradient passed separately, and stops at the first feasible
iterate (constraint violation at most 1e-10) that passes the anchored terminal test. SciPy's
`trust-constr` is run as a second optimizer and kept in the tables. "Exact" means that every
integral of the anchored test is evaluated without quadrature error
(`analysis/anchored_terminal_exact.py`).

## Commands

From `code/` (the repository is found at `../..`, or through `--supp` / `SACPITR_SUPP`):

```
python e2_classical_certified.py      # ~6 min
python e3_terminal_only.py            # ~2 min
python e7_gate_stall_audit.py         # seconds
python break_even.py                  # seconds, after E2
python e6b_grid_refinement.py         # ~15 min, torch
python e1_validated_c3.py --mode grid                                  # ~35 min, torch
python e1_validated_c3.py --mode validated --cells 20000 --workers 2   # ~50 min, torch
python e1_compare.py                  # after both E1 runs
python plot_e2_solves.py; python plot_e3_terminal_only.py; python plot_e6b_grid_refinement.py
python plot_e7_stalled_steps.py; python plot_break_even.py
python make_summary.py                # results/summary_tables.md
```

`bash reproduce.sh <new folder>` repeats E7, the break-even analysis, the figures and the summary
in a copy of this folder and compares the tables with `results/`; `--full` as second argument
also repeats E2 and E3. The shipped results were computed with Python 3.13, NumPy 2.5,
SciPy 1.18 and torch 2.15 (CPU).

`results/summary_tables.md` collects the numbers of all six experiments.
