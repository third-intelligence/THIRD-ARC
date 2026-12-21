#!/usr/bin/env bash
# Build the explain judge inputs. --no-gt uses the saved GT without a game server.
# Usage: bash experiments/explain/build_inputs.sh [--no-gt] [--out DIR]
set -euo pipefail
OUT=work/explain/inputs; GT=1
while [ $# -gt 0 ]; do case "$1" in --no-gt) GT=0;; --out) OUT=$2; shift;; *) echo "unknown $1"; exit 1;; esac; shift; done
PY=${PYTHON:-python3}
W="$OUT/.build"; mkdir -p "$W/runs" "$OUT"
if [ "$GT" = 1 ]; then
tail -n +2 experiments/explain/runs.csv | while IFS=, read -r run game model rep rq1 layout rev; do
  mkdir -p "$W/runs/$run"
  gunzip -c "logs/explain/$run/ledger.jsonl.gz" > "$W/runs/$run/ledger.jsonl"
  gunzip -c "logs/explain/$run/recording.jsonl.gz" > "$W/runs/$run/recording.jsonl"
done
fi
if [ "$GT" = 1 ]; then
  for layout in no_reason_code full basic; do
    runs=$(tail -n +2 experiments/explain/runs.csv | awk -F, -v l="$layout" '$6==l{print $1}')
    [ -z "$runs" ] && continue
    "$PY" pipeline/gt/regenerate.py --runs-dir "$W/runs" --runs $runs --layout "$layout" \
      --gameserver pipeline/env/gameserver --server-python pipeline/env/gameserver/.venv/bin/python \
      --out-dir "$W/gt_$layout"
  done
fi
tail -n +2 experiments/explain/runs.csv | while IFS=, read -r run game model rep rq1 layout rev; do
  D="$OUT/$run"; mkdir -p "$D"
  if [ "$GT" = 0 ]; then
    mkdir -p "$W/runs/$run"
    gunzip -c "logs/explain/$run/ledger.jsonl.gz" > "$W/runs/$run/ledger.jsonl"
    gunzip -c "logs/explain/$run/recording.jsonl.gz" > "$W/runs/$run/recording.jsonl"
  fi
  if [ "$GT" = 1 ]; then cp "$W/gt_$layout/$run/gt.jsonl" "$D/gt.jsonl";
  elif [ "$D" != "results/explain/inputs/$run" ]; then cp "results/explain/inputs/$run/gt.jsonl" "$D/gt.jsonl"; fi
  status=0
  "$PY" pipeline/gt/replay/align_ledger_gt.py --ledger "$W/runs/$run/ledger.jsonl" --recording "$W/runs/$run/recording.jsonl" \
    --out "$W/runs/$run/run.aligned.jsonl" > /dev/null || status=$?
  [ "$status" = 0 ] || [ "$status" = 2 ] || exit "$status"
  "$PY" pipeline/judging/common/make_predictions.py --aligned "$W/runs/$run/run.aligned.jsonl" \
    --recording "$W/runs/$run/recording.jsonl" --gt-replay "$D/gt.jsonl" --out "$D/predictions.json" --run-id "$run" > /dev/null
  rm -rf "$W/runs/$run"
done
if [ "$GT" = 1 ]; then
  awk -F'\t' 'FNR>1 && ($8!="51/51" || $9!="True"){print "GT check failed:", $1; bad=1} END{exit bad}' "$W"/gt_*/regenerate_summary.tsv
fi
rm -rf "$W"
echo "built inputs in $OUT"
