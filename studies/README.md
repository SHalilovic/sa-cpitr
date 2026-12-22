# Further studies

Each study has its code, the records of its runs, the analysis that turns the records into the
numbers of the paper, and its results. `bash <study>/reproduce.sh <new folder>` re-derives the
tables of a study on the CPU and compares them with the shipped `results/` (the top-level
`reproduce.sh` does this for all three). All three studies use `src/` of this repository.

| study | paper | what it answers |
|---|---|---|
| `certified_comparison/` | Table 7, break-even (App. F.4); 12 steps after a stalled gate (App. F.5); Table 11 and refined grids (App. F.6); Table 16 (App. G.2); Figure 3a | how many PDE solves a classical optimizer needs for the same certified stop; what a frozen surrogate or CPITR followed by a solver check gives; whether a C3 run with validated certificates in every decision reaches the same result |
| `control_dimension/` | Table 17, Figure 3b, Figure 20 (App. G.3) | how certification and cost behave on C2 with p = 2, 4, 8, 16 sine modes, and how the certificates depend on the network capacity |
| `mode_a/` | Table 19 and the Mode A runs of App. H and App. G | what Mode A changes, from paired runs that are identical up to the first Mode A entry; the records of the ten runs with a Mode A entry of the policy and out-of-distribution studies |

Paths of the machines on which the GPU runs were made are replaced by `<root>` in all records
(logs, summaries, runner manifests). The SHA-256 values inside the runner manifests refer to the
files before this replacement. The run code of each study (`code/`, `psweep_src/`) is
byte-identical to the files whose SHA-256 the run manifests record.
