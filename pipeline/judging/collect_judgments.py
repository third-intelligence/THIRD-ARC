#!/usr/bin/env python3
"""Write the judgments made by score_rq1.py in the layout of results/rq1/judgments/.

score_rq1.py writes one file per observation and judge (<scores>/jobs/<run>/<judge>/<step>/result.json). This script
writes one file per run and judge, <out>/<run>/{sol,glm}.json, with one record per judged observation (step, n_gt,
gt, events, claims, generic_report, gimmicks_mentioned), and <out>/judgments_manifest.csv. The GT lines of each
observation are taken from the predictions.json of its run; the runs are read from the same manifest as in
score_rq1.py (--manifest; default: the 400 runs of the paper).

With --base results/rq1/judgments, the saved judgments of the other runs are copied as well, so that the RQ1 aggregation runs
on the full set with the new judgments in place of the saved ones. A run that replaces a saved run must hold the same
observations as the saved judgments of that run. No model calls.

Usage:
  python pipeline/judging/collect_judgments.py --scores work/ar25 --base results/rq1/judgments --out work/rq1_judgments
  python experiments/rq1/aggregate/build_records.py --judgments work/rq1_judgments --out work/rq1_derived
  python experiments/rq1/aggregate/rq1_statistics.py --data work/rq1_derived --out work/rq1_outputs
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_manifest import build as build_manifest  # noqa: E402

KEYS = ('events', 'claims', 'generic_report', 'gimmicks_mentioned')
EVENT_KEYS = ('gt_event_id', 'gimmick', 'reported', 'entity', 'content', 'hedge', 'evidence')
CLAIM_KEYS = ('claim', 'gimmick', 'classification', 'gt_event_id')
COLUMNS = ['cell_id', 'game', 'model', 'seed', 'judge', 'path', 'sha256', 'steps', 'events', 'claims']


def read(p):
    return json.loads(Path(p).read_text())


def ordered(d, keys):
    """The keys of a saved event or claim in the order of results/rq1/judgments/."""
    return {**{k: d[k] for k in keys if k in d}, **{k: v for k, v in d.items() if k not in keys}}


def record(step, gt, judgement):
    rec = dict(step=step, n_gt=len(gt), gt=gt, **{k: judgement[k] for k in KEYS})
    rec['events'] = [ordered(e, EVENT_KEYS) for e in rec['events']]
    rec['claims'] = [ordered(c, CLAIM_KEYS) for c in rec['claims']]
    return rec


def text(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scores', type=Path, nargs='+', required=True, help='output folders (--out) of score_rq1.py')
    ap.add_argument('--out', type=Path, required=True, help='folder for the judgments in the layout of results/rq1/judgments/')
    ap.add_argument('--manifest', type=Path, help='scoring manifest used with score_rq1.py (default: the runs of the paper)')
    ap.add_argument('--base', type=Path, help='saved judgments to copy for the other runs (e.g. results/rq1/judgments)')
    a = ap.parse_args()
    manifest = read(a.manifest) if a.manifest else build_manifest()
    base_dir = a.manifest.resolve().parent if a.manifest else R
    cells = {c['cell_id']: c for c in manifest['cells']}

    def path_of(v):
        p = Path(v)
        return p if p.is_absolute() else (base_dir / p if (base_dir / p).exists() else R / p)

    found = {}  # (run, judge) -> {step: judgement}
    for scores in a.scores:
        for f in sorted(scores.glob('jobs/*/*/*/result.json')):
            r = read(f)
            if r.get('status') != 'VALID':
                continue
            found.setdefault((r['cell'], r['judge']), {})[int(r['step'])] = r
    if not found:
        sys.exit('no judgments found under ' + ', '.join(map(str, a.scores)))

    rows, problems = [], []
    if a.base:
        for m in csv.DictReader((a.base / 'judgments_manifest.csv').open()):
            if (m['cell_id'], m['judge']) not in found:
                dst = a.out / m['path']
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(a.base / m['path'], dst)
                rows.append({k: m[k] for k in COLUMNS})
    for (run, judge), by_step in sorted(found.items()):
        if run not in cells:
            sys.exit(f'{run} is not in the manifest (give the manifest used with score_rq1.py)')
        cell = cells[run]
        preds_path = path_of(cell['predictions'])
        preds = {int(p['step']): p for p in read(preds_path)}
        sha = hashlib.sha256(preds_path.read_bytes()).hexdigest()
        steps = []
        for step in sorted(by_step):
            r = by_step[step]
            if r.get('predictions_sha256') and r['predictions_sha256'] != sha:
                problems.append(f'{run} {judge} step {step}: scored from another predictions.json')
            steps.append(record(step, list(preds[step]['actual_action_log']), r['judgement']))
        rel = f'{run}/{judge}.json'
        if a.base and (a.base / rel).exists():
            saved = {int(s['step']) for s in read(a.base / rel)['steps']}
            if saved != set(by_step):
                problems.append(f'{run} {judge}: {len(by_step)} judged observations, the saved judgments hold {len(saved)}')
        raw = text(dict(cell=run, steps=steps)).encode()
        dst = a.out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)
        rows.append(dict(cell_id=run, game=cell['game'], model=cell['model'], seed=cell.get('seed'), judge=judge, path=rel,
                         sha256=hashlib.sha256(raw).hexdigest(), steps=len(steps),
                         events=sum(len(s['events']) for s in steps), claims=sum(len(s['claims']) for s in steps)))
    rows.sort(key=lambda r: (r['cell_id'], {'sol': 0, 'glm': 1}.get(r['judge'], 2)))
    with open(a.out / 'judgments_manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(dict(runs_judges_written=len(found), manifest_rows=len(rows), problems=problems)))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
