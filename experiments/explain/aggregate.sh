#!/usr/bin/env bash
# Compute the explain condition comparison with the RQ1 aggregation code.
# Usage: bash experiments/explain/aggregate.sh [OUT] [--judgments DIR]
set -euo pipefail
OUT=work/explain/aggregate
D_EXPLAIN=results/explain/judgments
if [ $# -gt 0 ] && [ "$1" != --judgments ]; then OUT=$1; shift; fi
while [ $# -gt 0 ]; do
  case "$1" in
    --judgments) D_EXPLAIN=$2; shift 2;;
    *) echo "unknown $1"; exit 1;;
  esac
done
PY=${PYTHON:-python3}
J=work/explain/rq1_judgments
"$PY" experiments/explain/select_rq1.py --out "$J" > /dev/null
for cond in rq1 explain; do
  D="$J"; [ "$cond" != explain ] || D="$D_EXPLAIN"
  "$PY" experiments/rq1/aggregate/build_records.py --own-runs --judgments "$D" --out "$OUT/$cond/derived"
  "$PY" experiments/rq1/aggregate/rq1_statistics.py --own-runs --data "$OUT/$cond/derived" --out "$OUT/$cond/outputs"
done
"$PY" experiments/explain/compare.py --aggregate "$OUT"
