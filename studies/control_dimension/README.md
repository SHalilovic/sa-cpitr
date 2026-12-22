# Control dimension: C2 with p sine modes

The problem of App. G.3: u_t − D u_xx = Σ_{k=1..p} c_k sin(kπx) on (0,1)², D = 0.1, homogeneous
boundary and initial data, J(c) = ‖u(c) − u(A*)‖² with A*_k = 5/k, c ∈ [−1, 7]^p, c0 = (1, …, 1),
tol = 1e-4, at most 10 iterations, seeds 0–2, solve budget 5 for SA-CPITR and 0 for CPITR. The
modes decouple, so J is a diagonal quadratic in closed form (`analysis/psweep_common.py`), which
is the truth of every check below.

## Code

- `psweep_src/case2_heat1d_pmodes.py`, `psweep_src/solvers_pmodes.py`: the p-mode case (network,
  residuals, certificates) and its reference solver.
- `code/psweep_run.py`: runs one job with `src/` of this repository. It registers the p-mode case
  and its solver at run time, evaluates anchors of the p-mode solver on its space-time grid and
  records `run_manifest.json`.
- `code/psweep_jobs.py`: every job (id, p, seed, width, collocation points, offline epochs,
  solve budget) and the rule that picks the capacity of the `cap` jobs.
- `code/psweep_select.py`: applies that rule to the calibration jobs and writes
  `capacity_selection.json`.
- `code/psweep_queue.py`, `psweep_status.py`, `psweep_requeue.py`: the GPU queue used for the
  runs (parallel sessions under a memory budget; stage `night1` = `fix` and `cal` jobs, stage
  `night2` = `cap` jobs at p = 8). The queue runs every job through `tools/run_experiment.py`,
  which writes the runner manifest `manifest.json` (command, hashes of all pinned inputs before
  and after the run, exit status), checked by `tools/validate_manifest.py`.
- `code/test_psweep.py`: checks before any GPU run (input hashes, argument equality with the
  earlier runs, registration, anchored certificates of a known network against the closed form,
  queue behaviour).
- `code/extract_september_args.py`: reads the arguments of the earlier runs (below) from their
  records into `data/september_runs.json`.

One job by hand: `python code/psweep_run.py --job fix_p08_sa_s0 --revised ../.. --outdir <new folder>`.
The runner checks the files of `src/sa_cpitr/` against the hashes in `REVISED_FILES.json` of the
folder given by `--revised`. This file is an input that every job pinned and is kept with the run
records in `data/`, so copy it to the repository root before running a job by hand.

## Run records (`data/`)

| folder | jobs | paper |
|---|---|---|
| `runs_cpitr_and_p2/` | CPITR at p = 2, 4, 8, 16 and SA-CPITR at p = 2, seeds 0–2, campaign capacity of C2 (width 64, 1024 collocation points, 6000 offline epochs) | Table 17, Figure 3b |
| `runs/fix_*` | SA-CPITR at p = 4, 8, 16, seeds 0–2, campaign capacity | Table 17, Figure 3b |
| `runs/cal_*` | offline training only: p = 4 (seeds 0–2) at the campaign capacity, p = 8 and 16 (seed 0) at eight capacities (width 64/128, 1024/4096 collocation points, 6000/24000 epochs) | Figure 20 |
| `runs/cap_*` | CPITR and SA-CPITR at p = 8, seeds 0–2, with the capacity chosen by the rule (width 128, 1024 collocation points, 24000 epochs) | row 8‡ of Table 17, Figure 3b |

The runs of `runs_cpitr_and_p2/` come from an earlier sweep with the same case files. Their
arguments are those that `psweep_run.py` resolves for the same job (`test_psweep.py --unit`
checks this against `data/september_runs.json`). The CPITR runs spend no solve, and each
SA-CPITR run at p = 2 certifies with one gradient anchor in the anchored terminal test, whose
bound equals the exact criticality at the returned control (`results/b1_runs.csv`). Each run folder holds `log.csv` and `summary.json`; the folders in `runs/` also
hold the runner manifest, `run_manifest.json` and the console output.

## Analysis (`analysis/`, CPU)

| script | output (`results/`) | paper |
|---|---|---|
| `b0_check.py` | `b0_checks.csv`: runner manifests valid, exit 0, pinned inputs unchanged and equal to the files of this repository, no anchored certificate request skipped | |
| `b1_runs.py` | `b1_runs.csv` (outcome, certifying and reported bound, exact χ, PDE solves per run), `b1_iterations.csv` (every logged certificate against the closed form), `b1_r1_events.csv`, `b1_pairs.csv` (runs identical up to the first solve) | Table 17, audit of App. G.3 |
| `b2_calibration.py` | `b2_calibration.csv`, `b2_selection.json` (η_g and η_J at c0 relative to p = 4) | Figure 20, Table 17 |
| `b4_verify.py` | `b4_verify.txt`: independent checks (reference solver against the closed form, certifying bounds, pairs, counts, calibration) | |
| `b5_capacity.py` | `b5_checks.csv`, `b5_runs.csv`, `b5_iterations.csv`, `b5_pairs.csv`: the same for the `cap` runs | row 8‡ of Table 17 |
| `b6_verify_capacity.py` | `b6_verify.txt`: independent checks of the `cap` runs and of the capacity rule | |

`bash reproduce.sh <new folder>` runs all six scripts on the shipped records (about two minutes)
and compares the tables with `results/`. `figures/fig_cost_scaling.py` and
`figures/fig_psweep_calibration.py` of the repository draw Figure 3 and Figure 20 from
`results/b1_runs.csv`, `b5_runs.csv` and `b2_calibration.csv`.
