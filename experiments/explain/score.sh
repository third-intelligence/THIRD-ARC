#!/usr/bin/env bash
# Score the explain runs with both judges (GPT-5.6 Sol and GLM-5.2), the same settings and evaluation prompts as RQ1.
# Usage (from the repository root, OPENROUTER_API_KEY set): bash experiments/explain/score.sh plan|smoke|all [game ...]
# A rerun with the same phase sends only the missing judgments.
set -euo pipefail
PHASE=${1:-plan}; shift || true
GAMES=${*:-$(tail -n +2 experiments/explain/runs.csv | cut -d, -f2 | sort -u)}
"${PYTHON:-python3}" experiments/explain/make_manifest.py --inputs "${EXPLAIN_INPUTS:-results/explain/inputs}" > /dev/null
for g in $GAMES; do
  "${PYTHON:-python3}" pipeline/judging/score_rq1.py --game "$g" --manifest work/explain/manifest.json \
    --out "work/explain_scores/$g" --phase "$PHASE"
done
if [ "$PHASE" = all ]; then
  "${PYTHON:-python3}" pipeline/judging/collect_judgments.py --scores work/explain_scores/* --manifest work/explain/manifest.json \
    --out work/explain/judgments
fi
