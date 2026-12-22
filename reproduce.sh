#!/bin/bash
# Regenerate the figures and tables of the paper from the run records in data/.
# CPU only, a few minutes.  Outputs: results/figures/, results/tables/ and results/studies/.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

$PY analysis/tables.py
for f in fig_results fig_cost_scaling fig_audit fig_campaign fig_ground_truth fig_ablation fig_frontier fig_ood_truth fig_psweep_calibration; do
    echo "== figures/$f.py"
    $PY figures/$f.py
done
if $PY -c "import torch" 2>/dev/null; then
    echo "== figures/fig_fields.py"
    $PY figures/fig_fields.py
else
    echo "torch is not installed: skipped figures/fig_fields.py (field figures)"
fi
mkdir -p results/studies
for st in certified_comparison control_dimension mode_a; do
    echo "== studies/$st"
    rm -rf "results/studies/$st"
    bash studies/$st/reproduce.sh "$PWD/results/studies/$st"
done
echo "done: results/figures, results/tables and results/studies"
