#!/usr/bin/env python3
"""Level attainment of each RQ2 continuation from its saved steps (Section 3.4, Appendix I.5).

For every run of results/rq2/aggregate/inputs/rq2_runs.csv (the RQ2 continuations and their archives), the script
reads steps.jsonl of the run archive in logs/rq2/ and writes one row of run_outcomes.csv (input of aggregate_rq2.py):

  seed, checkpoint_step       original trial of the source RQ1 run and the observation at which the run resumes
  recorded_actions            actions of the continuation (at most 15)
  start_levels_completed      completed levels at resumption
  first_level_gain_action     first action (1-based, after resumption) whose state after the action has more completed
                              levels than at resumption; empty when there is none within 15 actions. Every action is
                              checked, so a run that resets later is counted at its first attainment.
  attained                    1 when first_level_gain_action <= 15, else 0
  steps_sha256                SHA-256 of steps.jsonl

Usage:
  python experiments/rq2/aggregate/extract_run_outcomes.py    # writes work/rq2/aggregate/inputs/run_outcomes.csv
The output equals results/rq2/aggregate/inputs/run_outcomes.csv. No model or network access is needed.
"""
import argparse
import csv
import hashlib
import json
import re
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
N_ACTIONS = 15
COLUMNS = ['model', 'game', 'arm', 'replicate', 'run_key', 'seed', 'checkpoint_step', 'recorded_actions',
           'start_levels_completed', 'attained', 'first_level_gain_action', 'steps_sha256']


def outcome(run, archive):
    with tarfile.open(archive) as tf:
        raw = tf.extractfile('steps.jsonl').read()
    steps = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()][:N_ACTIONS]
    start = steps[0]['observation']['levels_completed']
    first = next((i for i, s in enumerate(steps, 1) if s['after']['levels_completed'] > start), None)
    return dict(model=run['model'], game=run['game'], arm=run['arm'], replicate=int(run['replicate']),
                run_key=run['run_key'], seed=int(re.search(r'_trial(\d+)_', run['run_id']).group(1)),
                checkpoint_step=steps[0]['step'], recorded_actions=len(steps), start_levels_completed=start,
                attained=int(first is not None), first_level_gain_action='' if first is None else first,
                steps_sha256=hashlib.sha256(raw).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=ROOT, help='repository root, with logs/ and results/ (default: this repository)')
    ap.add_argument('--index', type=Path, help='run list (default: <root>/results/rq2/aggregate/inputs/rq2_runs.csv)')
    ap.add_argument('--out', type=Path, default=ROOT / 'work/rq2/aggregate/inputs/run_outcomes.csv')
    a = ap.parse_args()
    a.index = a.index or a.root / 'results/rq2/aggregate/inputs/rq2_runs.csv'
    runs = list(csv.DictReader(a.index.open(newline='')))
    rows = sorted((outcome(r, a.root / r['path']) for r in runs),
                  key=lambda x: (x['model'], x['game'], {'none': 0, 'target_only': 1, 'target_change': 2}[x['arm']], x['replicate']))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} runs, attained {sum(r["attained"] for r in rows)}')


if __name__ == '__main__':
    main()
