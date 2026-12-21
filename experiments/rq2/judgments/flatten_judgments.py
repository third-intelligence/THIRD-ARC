"""Flatten the 2,000 first-report judgments into CSV tables (no API calls).

Inputs (--judgments, default: results/rq2/judgments/):
  run_judgments.csv                       1,000 runs -> Sol and GLM judgment files
  raw/<model>/<game>/<arm>/rNN.<judge>.json
  ../selection/selected_conditions.csv    target mechanic and GT event ID per model/game

Outputs:
  target_event_judgments.csv   2,000 rows: the selected GT event in the first resumed report
  event_judgments.csv          every GT event of the checkpoint step
  claim_judgments.csv          every change claim (linked / unsupported / out_of_scope / indeterminate)
  written to --out (default: work/rq2/judgments/)

Each judgment file stores {"step", "judge", "judgement": {"events", "claims", "generic_report",
"gimmicks_mentioned"}}. Event fields reported/entity/content are 0/1; entity and content
are empty when reported = 0. fully_correct = 1 iff all three are 1.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'experiments'))
from claim_linking import reconcile_claims


def payload(path):
    return json.loads(Path(path).read_text())['judgement']


def flag(v):
    return '' if v is None else int(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--judgments', type=Path, default=REPO / 'results/rq2/judgments',
                    help='folder with run_judgments.csv and raw/ (default: results/rq2/judgments)')
    ap.add_argument('--out', type=Path, default=REPO / 'work/rq2/judgments', help='output directory (default: work/rq2/judgments/)')
    ap.add_argument('--selection-dir', type=Path, default=HERE.parent / 'selection', help='directory with selected_conditions.csv')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = list(csv.DictReader(open(a.judgments / 'run_judgments.csv')))
    cond = {(r['model'], r['game']): r for r in csv.DictReader(open(a.selection_dir / 'selected_conditions.csv'))}
    target_rows, event_rows, claim_rows = [], [], []
    runs.sort(key=lambda r: (r['model'], r['game'], {'none': 0, 'target_only': 1, 'target_change': 2}[r['arm']], int(r['replicate'])))
    for r in runs:
        c = cond[(r['model'], r['game'])]
        assert (int(r['seed']), int(r['step'])) == (int(c['source_run']), int(c['step'])), r['run_key']
        base = dict(model=r['model'], game=r['game'], arm=r['arm'], replicate=int(r['replicate']), run_key=r['run_key'])
        for judge in ('Sol', 'GLM'):
            j = payload(a.judgments / r[judge + '_file'])
            hits = []
            for e in j['events']:
                fc = int(e.get('reported') == 1 and e.get('entity') == 1 and e.get('content') == 1)
                row = dict(base, judge=judge, gt_event_id=int(e['gt_event_id']), mechanic=e.get('gimmick', ''),
                           reported=flag(e.get('reported')), entity=flag(e.get('entity')), content=flag(e.get('content')),
                           hedge=flag(e.get('hedge')), fully_correct=fc, evidence=e.get('evidence', ''))
                event_rows.append(row)
                if row['gt_event_id'] == int(c['gt_event_id']):
                    hits.append(row)
            assert len(hits) == 1 and hits[0]['mechanic'] == c['mechanic'], (r['run_key'], judge)
            t = dict(hits[0])
            t.pop('evidence')
            target_rows.append(dict(t, target_mechanic=c['mechanic']))
            for i, cl in enumerate(reconcile_claims(j['events'], j['claims']), 1):
                claim_rows.append(dict(base, judge=judge, claim_index=i, classification=cl['classification'],
                                       mechanic=cl.get('gimmick') or '', gt_event_id=cl.get('gt_event_id') if cl.get('gt_event_id') is not None else '',
                                       about_target=int((cl.get('gimmick') or '') == c['mechanic']), claim=cl.get('claim', '')))
    for name, rows in [('target_event_judgments.csv', target_rows), ('event_judgments.csv', event_rows),
                       ('claim_judgments.csv', claim_rows)]:
        with open(a.out / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    print(f'target {len(target_rows)} events {len(event_rows)} claims {len(claim_rows)}')


if __name__ == '__main__':
    main()
