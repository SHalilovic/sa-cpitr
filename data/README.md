# Run records

Everything the figures and tables of the paper are built from. Run folders are
named after the case identifiers of the code:

| case | folder |
|---|---|
| C1 | `case1_poisson2d_scalarA` |
| C2 | `case2_heat1d_twoparam` |
| C3 | `case3_semilinear1d` |
| C4 | `case4_wave_spline` |
| C5 | `case5_burgers_budget_gap` |
| C6 | `case6_state_constraint` |

## Records of the runs

```
campaign/                 main results, seed 0, one folder per case
  sa_cpitr/               SA-CPITR (solve budget 5)
  cpitr/                  CPITR, the solver-free variant (solve budget 0)
  cpitr_c4_cap20/         CPITR on C4 with an iteration cap of 20
  frozen/                 the frozen offline surrogate (trained once, then optimized)
    <case>/log.csv        one row per iteration: centre c_k, radius, surrogate objective
                          J_th, criticality chi, certificates eta_g and eta_J, ratio rho,
                          acceptance, refinement rounds, solve events (sa_*)
    <case>/summary.json   outcome, returned control and bound, certificates, solves,
                          validation against the reference solver, full configuration (args)
    <case>/model_final.pt, model_best.pt   trained networks (PyTorch state dicts)
ablation/
  ablation_runs.csv       the 240 runs of the ablation, one row per run
  c2_controls.json        returned C2 controls of the frozen-surrogate runs (frontier figure)
policy_study/
  policy_runs.csv         the 61 runs under the rules (R1) and (R2)
ood/
  ood_runs.csv            the 36 out-of-distribution runs
  ood_long_runs.csv       the C5 pair with an 8-hour budget
  c2_seed0/               logs and summaries of the C2 seed-0 runs of both levels,
                          the networks of the moderate level, and their state bands
```

The CSV tables were written by `experiments/collect_runs.py`; the `path`, `study`
and `tag` columns give the run folder below `runs/` in which `make_runs.py`
places each run. The rows of the ten runs in which Mode A executes (policy study:
`bad_sa_s{0,1,2}_case4`, `bad_sa_s{0,1,2}_case5`, `sa_s1_case5`, `sa_s3_case5`;
out-of-distribution study: `ood_hard_sa_s{1,2}_case5ood`) come from their records in
`studies/mode_a/data/reruns/`. The columns
`J_ref_opt` and `dist_to_ref` of all four tables are computed from
`src/solvers/reference_optima.json`.

## Derived files

Recomputed from the records by the scripts in `analysis/` (see the main README);
shipped so that the figures can be drawn without re-running the post-processing.

```
derived/
  ANALYSIS_DATA.json, master.csv      analysis/analyze_campaign.py
  ground_truth/caseN.json             analysis/ground_truth.py
  ground_truth/caseN_bands.json       analysis/state_bands.py
  checks/theory_audit.json            analysis/theory_audit.py
  checks/anchored_terminal_exact.json analysis/anchored_terminal_exact.py
  checks/network_quad_bound_case3.json analysis/network_quadrature_bound.py
  checks/c6_continuum_check.json      analysis/c6_continuum_check.py
  checks/c6_convex_gap*.json          analysis/c6_convex_gap.py
```

The reference optima c*_ref of the six cases are in `src/solvers/reference_optima.json`.
