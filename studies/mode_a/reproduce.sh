#!/bin/bash
# Re-derive Table 19 and the rows of the ten runs with a Mode A entry from the shipped tables and
# records (CPU, seconds) into a new folder.  Usage: bash reproduce.sh [OUT]   (default results_check)
set -euo pipefail
OUT=$(realpath -m "${1:-results_check}")
cd "$(dirname "$0")"
PY=${PYTHON:-python}
if [ -e "$OUT" ]; then echo "$OUT exists"; exit 1; fi
mkdir -p "$OUT"
cd analysis
$PY table_pairs.py --results ../results --out "$OUT/table_pairs.csv"
$PY collect_reruns.py --out "$OUT/reruns_rows.csv"
cd ..
if cmp -s results/table_pairs.csv "$OUT/table_pairs.csv"; then echo "same  table_pairs.csv"; else echo "DIFFERENT  table_pairs.csv"; fi
