#!/bin/bash
# Re-derive the tables and figures of this study (CPU) in a fresh copy of the study folder and
# compare them with the shipped results/.  Usage: bash reproduce.sh [OUT] [--full]
#   default: E7, the break-even analysis, the figures and summary_tables.md (seconds)
#   --full:  also E2 (about 6 min) and E3 (about 2 min), which call the reference solvers again
set -euo pipefail
OUT=$(realpath -m "${1:-results_check}")
cd "$(dirname "$0")"
PY=${PYTHON:-python}
FULL=${2:-}
SUPP=$(cd ../.. && pwd)
if [ -e "$OUT" ]; then echo "$OUT exists"; exit 1; fi
mkdir -p "$OUT"; cp -r code data "$OUT"/; mkdir -p "$OUT/results" "$OUT/figures"
cp results/e1_comparison_* results/e6b_grid_refinement*.csv "$OUT/results/"
if [ "$FULL" = "--full" ]; then
    rm -f "$OUT"/data/e2_traces.json "$OUT"/data/e3_*.json
else
    cp results/e2_* results/e3_* "$OUT/results/"
fi
rm -f "$OUT"/data/break_even_curves.json
cd "$OUT/code"
export SACPITR_SUPP="$SUPP"
if [ "$FULL" = "--full" ]; then $PY e2_classical_certified.py; $PY e3_terminal_only.py; fi
$PY e7_gate_stall_audit.py
$PY break_even.py
for f in plot_e2_solves plot_e3_terminal_only plot_e6b_grid_refinement plot_e7_stalled_steps plot_break_even; do $PY $f.py; done
$PY make_summary.py
cd - > /dev/null
for f in results/*.csv results/*.json; do
    b=$(basename "$f")
    if cmp -s "$f" "$OUT/results/$b"; then echo "same  $b"; else echo "DIFFERENT  $b"; fi
done
