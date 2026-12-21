#!/usr/bin/env python3
"""Flatten the saved judgments of the exploratory comparisons into the CSV tables of judgments/ (no API calls).

Inputs:
  results/exploratory/judgments/judged_observations.csv
                                      one row per judged observation: scope, comparison, arm, run, observation, judge
                                      and number of GT events of the observation (n_events, every event of the
                                      judgment; in scope r11l_target, two of them are target events)
  results/exploratory/judging/        judgment files, per run and observation <run>/stepNNN/result.json:
      <comparison>/<arm>/{glm,sol}.tar.gz    first resumed observation, and every observation of the
                                             15-action continuation with a non-empty Reasoning Log (the LS20
                                             and AR25 comparisons of Table 62)
      <comparison>/<arm>/scores.tar.gz       R11L (judges/<judge>/<run>/stepNNN/result.json)
  results/rq2/judgments/              RQ2 judgments (run_judgments.csv, raw/), for runs shared with the common-rule
                                      conditions (results/exploratory/runs/run_index.csv, rq2_run_key)

The judgment of a run and observation is the member <run>/stepNNN/result.json of the one archive of the judge that
holds it. A None arm shared by two comparisons is stored once: the None arm of ar25_opus5_trial3_obs15_band_change is
stored under ar25_opus5_trial3_obs15_piece_movement/none/. A judgment of a run shared with the common-rule
conditions that is in no archive is the RQ2 judgment of the run in results/rq2/judgments/raw/ (first resumed observation).

Outputs (written to --out, default: work/exploratory/judgments/):
  immediate_event_judgments.csv      every GT event of the first resumed observation (scope immediate)
  continuation_event_judgments.csv   every GT event of every continuation observation (scope continuation)
  r11l_target_event_judgments.csv    R11L target events 1 and 2 at the first resumed observation (scope r11l_target)
  judged_observations.csv            the index, with the number of GT events taken from each judgment

Event fields reported/entity/content/hedge are 0/1; entity, content and hedge are empty when reported = 0.

Usage:
  python experiments/exploratory/flatten_judgments.py [--root .]
"""
import argparse
import csv
import json
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
R11L_TARGET_EVENTS = (1, 2)
EVENT_FIELDS = ['condition_id', 'arm', 'run_id', 'observation', 'judge', 'gt_event_id', 'mechanic',
                'reported', 'entity', 'content', 'hedge']
OUTPUTS = {'immediate': 'immediate_event_judgments.csv', 'continuation': 'continuation_event_judgments.csv',
           'r11l_target': 'r11l_target_event_judgments.csv'}


class Judgments:
    """result.json members of the judging archives (every archive read once) and the RQ2 judgments of shared runs."""

    def __init__(self, repo):
        root = repo / 'results/exploratory/judging'
        self.rq2_dir = repo / 'results/rq2/judgments'
        self.root, self.members = root, {}
        for p in sorted(root.glob('*/*/*.tar.gz')):
            with tarfile.open(p) as tf:
                self.members[str(p.relative_to(root))] = {m.name: tf.extractfile(m).read() for m in tf.getmembers()
                                                          if m.isfile() and m.name.endswith('/result.json')}
        self.rq2_key = {r['run_id']: r['rq2_run_key'] for r in csv.DictReader(open(repo / 'results/exploratory/runs/run_index.csv'))
                        if r['rq2_run_key']}
        self.rq2 = {r['run_key']: r for r in csv.DictReader(open(self.rq2_dir / 'run_judgments.csv'))}

    def result(self, row):
        """Archive (or RQ2 file) and judgment of one index row."""
        cond, arm, run, judge = row['condition_id'], row['arm'], row['run_id'], row['judge']
        step = f"step{int(row['observation']):03d}"
        if row['scope'] == 'r11l_target':
            archive = f'{cond}/{arm}/scores.tar.gz'
            return archive, json.loads(self.members[archive][f'judges/{judge}/{run}/{step}/result.json'])
        member = f'{run}/{step}/result.json'
        hits = [a for a, m in self.members.items() if a.endswith('/' + judge.lower() + '.tar.gz') and member in m]
        assert len(hits) <= 1, (member, judge, hits)
        if hits:
            return hits[0], json.loads(self.members[hits[0]][member])
        r = self.rq2[self.rq2_key[run]]
        d = json.loads((self.rq2_dir / r[judge + '_file']).read_text())
        return 'rq2/judgments/' + r[judge + '_file'], dict(run_id=run, step=d['step'], judge=d['judge'], judgement=d['judgement'])


def flag(v):
    return '' if v is None else v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=REPO, help='repository root, with results/ (default: this repository)')
    ap.add_argument('--index', type=Path, help='default: <root>/results/exploratory/judgments/judged_observations.csv')
    ap.add_argument('--out', type=Path, default=REPO / 'work/exploratory/judgments', help='output directory')
    a = ap.parse_args()
    a.index = a.index or a.root / 'results/exploratory/judgments/judged_observations.csv'
    with open(a.index, newline='') as f:
        reader = csv.DictReader(f)
        index_fields, index = reader.fieldnames, list(reader)
    judgments = Judgments(a.root)
    events = {scope: [] for scope in OUTPUTS}
    observations = []
    for row in index:
        source, res = judgments.result(row)
        assert (res['run_id'], int(res['step']), res['judge']) == (row['run_id'], int(row['observation']), row['judge']), (source, row)
        evs = res['judgement']['events']
        assert len(evs) == int(row['n_events']), (source, row['run_id'], len(evs), row['n_events'])
        observations.append(dict(row, n_events=len(evs)))
        for e in evs:
            if row['scope'] == 'r11l_target' and e['gt_event_id'] not in R11L_TARGET_EVENTS:
                continue
            events[row['scope']].append(dict(condition_id=row['condition_id'], arm=row['arm'], run_id=row['run_id'],
                                             observation=row['observation'], judge=row['judge'], gt_event_id=e['gt_event_id'],
                                             mechanic=flag(e.get('gimmick')), reported=flag(e.get('reported')),
                                             entity=flag(e.get('entity')), content=flag(e.get('content')), hedge=flag(e.get('hedge'))))
    a.out.mkdir(parents=True, exist_ok=True)
    tables = [(name, EVENT_FIELDS, events[scope]) for scope, name in OUTPUTS.items()]
    tables.append(('judged_observations.csv', index_fields, observations))
    for name, fields, rows in tables:
        with open(a.out / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    print(f"observations {len(observations)}; events: " + ', '.join(f'{s} {len(v)}' for s, v in events.items()))


if __name__ == '__main__':
    main()
