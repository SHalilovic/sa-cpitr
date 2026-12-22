# SA-CPITR: code and run records

Code and run records of the paper *Certifying Physics-Informed Surrogates for
PDE-Constrained Optimization* by Smajil Halilovic and Oliver Heinzel (Technical
University of Munich). It contains the implementation of SA-CPITR and of
its solver-free variant CPITR, the six test problems C1–C6, the scripts that
define every run of the paper, the post-processing against ground truth, and the
logged records of the runs from which all figures and tables are built.

| case | problem | controls |
|---|---|---|
| C1 | Poisson on (0,1)², scalar control | 1 |
| C2 | heat equation, two-parameter source | 2 |
| C3 | semilinear elliptic, −u″ + u³ = z | 4 |
| C4 | wave equation, energy budget | 12 |
| C5 | steady Burgers, mean-zero and power constraints | 16 |
| C6 | Poisson with a pointwise state constraint | 10 |

## Contents

```
src/                         the method
  cpitr_core.py              parametric PINN surrogate, certificates, gates, trust-region
                             subproblem with projected Cauchy safeguard, certified acceptance,
                             refinement; with no solve budget this is CPITR
  case1_poisson2d.py ...     one module per test problem: network, residuals and tangent
  case6_state_constraint.py  residuals, certificate constants, feasible set
                             (C5 runs use case5_burgers_budget_gap.py)
  case2_heat1d_ood.py        C2 and C5 with a training box that excludes the optimum
  case5_burgers_ood.py       (out-of-distribution study)
  sa_cpitr/                  solver-assisted layer: anchors, anchored certificates, the two
                             solve events, solve budget, the SA-CPITR loop (run_hybrid.py)
  solvers/                   classical reference solvers of C1-C6 (anchors and ground truth),
                             reference optima (reference_optima.py / .json)
  run_campaign.py            runs one or more cases with SA-CPITR, CPITR or the frozen surrogate
  run_ood.py                 runs the out-of-distribution variants
experiments/
  make_runs.py               writes the run scripts of each study of the paper
  collect_runs.py            collects finished runs into one CSV
analysis/                    post-processing (CPU): ground truth along the runs, exact
                             re-evaluation of certificates, the paper's tables
figures/                     one script per figure of the paper
data/                        logged records of the runs used in the paper (see data/README.md)
studies/                     the further studies of the paper, each with its code, run records,
                             analysis and results (see studies/README.md)
reproduce.sh                 regenerates all figures and tables from data/ and studies/
```

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

The runs need PyTorch; a CUDA GPU is recommended, but the code also runs on the
CPU. Figures and tables are regenerated from the shipped records with numpy,
scipy, matplotlib and pandas only; torch is needed only for the field figures,
which evaluate the saved networks.

## Regenerate the figures and tables (CPU, a few minutes)

```bash
bash reproduce.sh
```

This writes every figure of the paper to `results/figures/` and every table to
`results/tables/` (one CSV per table, also printed). The figures are identical to
the ones in the paper. It then re-derives the tables of the three studies from their
records into `results/studies/` and compares them with the shipped `results/` of each
study (`same` or `DIFFERENT` per file); each study's README describes its longer steps.

## Re-run the experiments (GPU)

A single case, for a first test:

```bash
python src/run_campaign.py --cases case2 --solve_budget 5 --outdir runs/test          # SA-CPITR
python src/run_campaign.py --cases case2 --solve_budget 0 --outdir runs/test_cpitr    # CPITR
python src/run_campaign.py --cases case1 --smoke --outdir runs/smoke                  # minutes, tiny budgets
```

Each run writes `<outdir>/<case name>/log.csv` (certified quantities per
iteration), `summary.json` (outcome, certificates, solves, configuration) and the
trained networks `model_final.pt` / `model_best.pt`. Runs are deterministic for a
fixed seed on a fixed software and hardware stack.

The studies of the paper are generated as shell scripts, one run per line:

```bash
python experiments/make_runs.py <study> [--parts N]    # writes runs/<study>/run_<study>*.sh
bash runs/<study>/run_<study>.sh
```

| study | runs | GPU hours | used for |
|---|---|---|---|
| `campaign` | SA-CPITR, CPITR, CPITR on C4 with cap 20, frozen surrogate; seed 0 | 7 | main results, ground truth, fields |
| `ablation` | 240: seeds, width, training budget, frozen surrogate, bad surrogate, regime guards | 130 | ablation appendix |
| `policy` | 61: the seed study on C2/C4/C5/C6 and the bad-surrogate pairs under rules (R1), (R2) | 75 | C5 seed count under (R1) |
| `ood` | 36: C2 and C5 out of distribution, 2 levels × 3 arms × 3 seeds | 40 | out-of-distribution appendix |
| `ood_long` | 2: C5 out of distribution with an 8-hour budget | 13 | out-of-distribution appendix |

GPU hours are the sums of the logged wall-clock times. `--parts N` splits a study
into N scripts of similar cost for parallel sessions. The main campaign and the
ablation use the original event layer (`--abstain_policy legacy --ej_policy
legacy`, added by `make_runs.py`); the policy and out-of-distribution studies use
the defaults, i.e. the rules (R1) budget before abstention and (R2) demand-aware
state anchor.

Collect finished runs into the tables that the figure and table scripts read:

```bash
python experiments/collect_runs.py --roots runs/ablation     --out results/ablation_runs.csv
python experiments/collect_runs.py --roots runs/policy_study --out results/policy_runs.csv
python experiments/collect_runs.py --roots runs/ood --ood     --out results/ood_runs.csv
```

To build figures and tables from your own runs, arrange them like `data/` and
pass `--data <folder>` to the scripts.

## Post-processing against ground truth (CPU)

These scripts recompute the derived files in `data/derived/` from the run records
and write them to `results/` (default inputs: the shipped records).

| script | what it computes | output |
|---|---|---|
| `analysis/analyze_campaign.py --root data/campaign` | reference solves at every logged control; objective-certificate checks | `ANALYSIS_DATA.json`, `master.csv` |
| `analysis/ground_truth.py` | exact objective, criticality and fields along the runs of the three arms | `ground_truth/caseN.json` |
| `analysis/state_bands.py` | certified pointwise state bands of the returned networks | `ground_truth/caseN_bands.json` |
| `analysis/theory_audit.py` | the theory's conclusions (valid certificates, true descent, gate decisions) against ground truth | `checks/theory_audit.json` |
| `analysis/anchored_terminal_exact.py` | the solver-side terminal certificates by exact integration | `checks/anchored_terminal_exact.json` |
| `analysis/network_quadrature_bound.py` | the C3 network certificate with interval enclosures of every integral (about 15 minutes) | `checks/network_quad_bound_case3.json` |
| `analysis/c6_continuum_check.py` | C6 feasibility on the whole constraint set, by root finding | `checks/c6_continuum_check.json` |
| `analysis/c6_convex_gap.py` | C6 optimality gap on the exact feasible set, with a dual bound | `checks/c6_convex_gap*.json` |
| `analysis/c5_load_bound.py` | C5: bound on the load over the feasible set and the coercivity margin | printed |
| `src/solvers/reference_optima.py --out <file>` | reference optima and the solve count of a classical optimizer | `reference_optima.json` |

`state_bands.py`, `network_quadrature_bound.py` and `fig_ood_truth.py
--recompute_bands` read the saved networks without torch.

## Where each result comes from

| paper element | script | output |
|---|---|---|
| Table 1, main results at seed 0 | `analysis/tables.py` | `main_results.csv`, `solver_cost.csv` |
| Figure 2, results comparison | `figures/fig_results.py` | `fig_results.pdf` |
| Figure 3, cost and control dimension | `figures/fig_cost_scaling.py` | `fig_cost_scaling.pdf` |
| Figure 4, certificates against the truth | `figures/fig_audit.py` | `fig_audit.pdf` |
| One solve versus the refinement plateau; per-case trajectories | `figures/fig_campaign.py` | `fig_eta_decay.pdf`, `fig_traj.pdf` |
| Theory against ground truth per arm; ground-truth validation | `analysis/tables.py` | `audit.csv`, `validation.csv` |
| Per-case ground truth, C1–C6 | `figures/fig_ground_truth.py` | `fig_gt_case1.pdf` … `fig_gt_case6.pdf` |
| Observed Cauchy condition along the campaign | `analysis/tables.py` | `cauchy_ratio.csv` |
| C4 state along the optimization; sensitivities; final-iterate fields (needs torch) | `figures/fig_fields.py` | `fig_evolution.pdf`, `fig_sensitivity.pdf`, `fig_fields.pdf` |
| Ablation: paired outcomes, seeds, and figure | `analysis/tables.py`, `figures/fig_ablation.py` | `ablation_paired.csv`, `ablation_seeds.csv`, `fig_ablation.pdf` |
| Frozen surrogate and observed curvature | `figures/fig_ablation.py` | `fig_frozen.pdf` |
| Certification frontier and certified balls | `figures/fig_frontier.py` | `fig_frontier.pdf` |
| C2 out of distribution: table and figure | `analysis/tables.py`, `figures/fig_ood_truth.py` | `ood_c2.csv`, `fig_truth.pdf` |
| C5 out of distribution, 8-hour pair; C5 seeds under (R1) | `analysis/tables.py` | `ood_c5_long.csv`, `policy_c5.csv` |
| Numbers quoted in the text next to these tables | `analysis/tables.py` | `key_numbers.csv` |
| Table 7 and the break-even analysis (App. F.4); Table 11 and refined grids (App. F.6); steps after a stalled gate (App. F.5); Table 16 (App. G.2) | `studies/certified_comparison/` | see its README |
| Table 17 and Figure 20, control dimension (App. G.3) | `studies/control_dimension/`, `figures/fig_psweep_calibration.py` | see its README |
| Table 19 and the Mode A runs of App. H | `studies/mode_a/` | see its README |

The problem data and the surrogate configuration tables are the settings of the
case modules (`__main__` block of each `src/caseN_*.py`) and of
`CAMPAIGN_ARGS` in `src/run_campaign.py`.

## What "certified" means in the runs

The majorants of the paper bound integrals of residuals over the domain. Inside
the loop these integrals are evaluated on fixed quadrature grids (midpoint rule
on the certification grid for the network, Gauss–Legendre for the solver
reconstructions) without a bound on the quadrature remainder, and every
certificate, gate and termination test uses these grid values. A run is reported
as certified when its returned bound χ_θ + η_g is at most tol = 1e-4.
`analysis/anchored_terminal_exact.py` and `analysis/network_quadrature_bound.py`
re-evaluate the certificates at the returned points exactly (solver branch) and
with interval enclosures (C3, network branch); `analysis/theory_audit.py` checks
the certificates along the runs against the reference solutions.

## Reproducibility notes

- Every run command of the paper is produced by `experiments/make_runs.py`. For
  the campaign records in `data/campaign/`, the configuration echoed in each
  `summary.json` is exactly the one these commands produce.
- The number of PDE solves of the classical reference optimizer on C5 depends on
  the SciPy version and platform, because SLSQP's iteration path on this case is
  sensitive to rounding. The shipped `src/solvers/reference_optima.json` (the
  counts 16/30/55/91/4641/242 reported in the paper) was computed on the authors'
  machine; on Linux, SciPy 1.15.3 and 1.17.1 reach the same C5 optimum (within
  4e-8) with 748 and 850 solves. The other five counts are reproduced exactly.
- The trust-region subproblem is solved by IPOPT when `cyipopt` is installed and
  by SciPy's `trust-constr` otherwise (`--inner_method auto`). The paper's runs
  used `trust-constr`; to reproduce them, leave `cyipopt` out or pass
  `--inner_method trust-constr`.
- Wall-clock times depend on the hardware. The campaign ran in one session on one
  GPU; the larger studies ran as two sessions sharing one GPU.

## Citation

```bibtex
@misc{halilovic2026certifying,
  title  = {Certifying Physics-Informed Surrogates for {PDE}-Constrained Optimization},
  author = {Halilovic, Smajil and Heinzel, Oliver},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## License

MIT, see [LICENSE](LICENSE).
