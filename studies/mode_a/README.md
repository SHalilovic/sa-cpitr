# Mode A: paired runs and the runs with a Mode A entry

## Paired runs (Table 19, App. H)

A pair runs one configuration twice on one GPU with deterministic kernels. Both arms are
identical up to the first Mode A entry (checked on the network weights, the random-number states
and every log row). From there arm `on` uses the Mode A model, while arm `off` solves, pays for
and stores the same anchor and uses it only to sharpen the certificates.

| family | fixtures | what enters Mode A |
|---|---|---|
| stress (`data/stress/`) | A: C2 out of distribution without refinement, C2 with tol = 2e-5; B: C5 with tol between the anchored terminal bound and the surrogate's bound at the anchor (6.5e-5, 5.65e-5); C: the lost race E1 on the weak C4 surrogate; D: the stalled radius collapse E3 on the weak C4 surrogate | futility rule, E1, E3, value dead zone |
| biased surrogate gradient (`data/biased/`) | `S_c2w_w0_*`, `S_c4w_w0_*`: the small surrogate of the ablation (width 16, a quarter of the training) trained and refined on the state residual only, which leaves its sensitivities inaccurate; five seeds each | E1 and the futility rule |

Code (`code/`, byte-identical to the files the runs pinned):

- `code/stress/stress_driver.py`, `code/biased/regimeA_driver.py`: the fixtures and the pair
  harness. They import the loop from the folder given by `--supp` and set the Mode A model of
  `modeA_fix.py` at run time, which is the model of `src/sa_cpitr/hybrid_cert.py`
  (`code/stress/test_fix_equivalence.py` checks this against `supplement_patch/hybrid_cert.py`,
  a copy of that file). `launch_run.py` runs one fixture and arm through
  `tools/run_experiment.py`, which writes the runner manifest.
- The loop of the pair runs in `data/stress/` and `data/biased/` restarts no futility count after
  a Mode A entry and applies the anchored terminal test at an entry only in the next iteration.
  `src/sa_cpitr/run_hybrid.py` does both, and the study adds them in two steps.
  `code/futility_restart/e1fix_driver.py` runs the fixtures with the futility count restarted
  after an entry (`supplement_patch/run_hybrid.py`). The arms that the restart can change
  (`predict_affected.py`) were run with it (`data/futility_restart/`), and the restart leaves
  the other arms unchanged. `code/entry_test/posthoc_entrytest.py` applies the anchored terminal
  test at the entries made before the step to arm `on` from the logs. It stops a run at an
  entry whose anchored bound is at most tol, or changes the returned control when an entry
  bound is the best of the run. Nothing else changes.

Analysis: `code/*/analyze_*.py` write the tables in `data/analysis_tables/` (with the reference
solvers; minutes on a CPU). From them, `analysis/stress_s1_traces.py`, `stress_s2_mechanisms.py`
and `stress_s5_table.py` write `results/stress_*`; `analysis/biased_s1_traces.py`,
`biased_s2_mechanisms.py` write `results/biased_mechanisms.csv`;
`analysis/s3_regimeA_with_fix.py` combines the biased pairs with the futility-restart runs into
`results/biased_pairs.*`; `posthoc_entrytest.py` writes `results/entry_test_from_logs.csv`.
`analysis/table_pairs.py` turns these into Table 19 (`results/table_pairs.csv`) and the ranges
of J/J* − 1 on C4 quoted in App. H.

## The ten runs with a Mode A entry (App. G, App. H)

`data/reruns/` holds the records of the ten runs of the policy and out-of-distribution studies
in which Mode A executes (C4 and C5 weak, seeds 0–2, C5 standard, seeds 1 and 3, and C5 out of
distribution, hard level, seeds 1 and 2). They were run with `src/` of this repository through
`src/run_campaign.py` or `src/run_ood.py`, with the command of `experiments/make_runs.py` and
deterministic GPU settings. The two C5 runs out of distribution stop after 9 iterations instead
of at a time box, which would make the result depend on the load of the machine.
`analysis/collect_reruns.py` collects their rows with `experiments/collect_runs.py` and checks
that they equal the rows of `data/policy_study/policy_runs.csv` and `data/ood/ood_runs.csv`.

`bash reproduce.sh <new folder>` runs `table_pairs.py` and `collect_reruns.py` (seconds).
