#!/usr/bin/env bash
# Check saved explain inputs and judgments without model or network calls.
# Usage: bash experiments/explain/check_package.sh [OUT]
set -euo pipefail
OUT=${1:-work/check_explain}
PY=${PYTHON:-python3}
bash experiments/explain/build_inputs.sh --no-gt --out "$OUT/inputs"
tail -n +2 experiments/explain/runs.csv | while IFS=, read -r run rest; do
  cmp "$OUT/inputs/$run/predictions.json" "results/explain/inputs/$run/predictions.json"
  cmp "$OUT/inputs/$run/gt.jsonl" "results/explain/inputs/$run/gt.jsonl"
done
"$PY" - <<'PY'
import csv, hashlib, json
from pathlib import Path
root = Path('results/explain/judgments')
rows = list(csv.DictReader((root / 'judgments_manifest.csv').open()))
assert len({(r['cell_id'], r['judge']) for r in rows}) == len(rows)
for r in rows:
    raw = (root / r['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == r['sha256']
    obj = json.loads(raw)
    assert obj['cell'] == r['cell_id']
    assert len(obj['steps']) == int(r['steps'])
    assert sum(len(s['events']) for s in obj['steps']) == int(r['events'])
    assert sum(len(s['claims']) for s in obj['steps']) == int(r['claims'])
    assert all(s['gt'] == {p['step']: p['actual_action_log'] for p in json.loads((Path('results/explain/inputs') / r['cell_id'] / 'predictions.json').read_text())}[s['step']] for s in obj['steps'])
for r in csv.DictReader(open('experiments/explain/runs.csv')):
    for base, run in [('logs/explain', r['run_id']), ('logs/rq1', r['rq1_run_id'])]:
        for name in ['ledger.jsonl.gz', 'recording.jsonl.gz']:
            assert (Path(base) / run / name).is_file()
print(len(rows), 'judgments checked')
PY
echo "check passed"
