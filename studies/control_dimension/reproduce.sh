#!/bin/bash
# Re-derive the tables of this study from the shipped run records (CPU, about two minutes) into
# a new folder and compare them with results/.  Usage: bash reproduce.sh [OUT]   (default results_check)
set -euo pipefail
OUT=$(realpath -m "${1:-results_check}")
cd "$(dirname "$0")"
PY=${PYTHON:-python}
SUPP=$(cd ../.. && pwd)
if [ -e "$OUT" ]; then echo "$OUT exists"; exit 1; fi
mkdir -p "$OUT"
cd analysis
$PY b0_check.py --runs ../data/runs --pkg .. --revised "$SUPP" --out $OUT/b0_checks.csv > $OUT/b0_console.txt
$PY b1_runs.py --runs ../data/runs --sept ../data/runs_cpitr_and_p2 --out $OUT > $OUT/b1_console.txt
$PY b2_calibration.py --runs ../data/runs --pkg .. --out $OUT > $OUT/b2_console.txt
$PY b4_verify.py --runs ../data/runs --sept ../data/runs_cpitr_and_p2 --pkg .. --revised "$SUPP" --results $OUT
$PY b5_capacity.py --runs ../data/runs --tar_results ../data --pkg .. --revised "$SUPP" \
    --campaign_runs $OUT/b1_runs.csv --out $OUT > $OUT/b5_console.txt
$PY b6_verify_capacity.py --runs ../data/runs --tar_results ../data --pkg .. --revised "$SUPP" --results $OUT
cd ..
for f in results/*.csv results/*.json; do
    b=$(basename "$f")
    if [ -e "$OUT/$b" ]; then
        if cmp -s "$f" "$OUT/$b"; then echo "same  $b"; else echo "DIFFERENT  $b"; fi
    fi
done
