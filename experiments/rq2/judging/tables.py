#!/usr/bin/env python3
"""Turn the output of score_rq2.py into the RQ2 tables (Table 2, Tables 54, 55 and 56-60, Figure 3 points, Qwen3.8-Max three-condition results).

Runs the same code as for the saved judgments on <scores>/judgments instead of results/rq2/judgments/:
  1. experiments/rq2/judgments/flatten_judgments.py  -> <out>/judgments: target_event_judgments.csv, event_judgments.csv,
                                            claim_judgments.csv
  2. experiments/rq2/aggregate/aggregate_rq2.py      -> <out>/aggregate: table2.csv, table53a/b, table54, table55 ... table59,
                                            figure3_points.csv, qwen38max_points_*.csv, qwen38max_three_conditions.csv,
                                            qwen38max_pairwise_inference.json, attainment_inference.json, summary_numbers.json
The tables need all 1,000 runs with both judgments; with fewer runs only step 1 is run.
No API calls.

Usage:
  python experiments/rq2/judging/tables.py --scores work/rq2_judging [--out work/rq2_judging/tables] [--compare]
--compare checks every output byte by byte against the files made from the saved judgments
(results/rq2/judgments/*.csv and results/rq2/aggregate/out/). The attainment of the runs is
results/rq2/aggregate/inputs/run_outcomes.csv.
"""
import argparse
import csv
import filecmp
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'results'
FLAT = ['target_event_judgments.csv', 'event_judgments.csv', 'claim_judgments.csv']
RUNS = 1000


def flatten(judgments, out):
    spec = importlib.util.spec_from_file_location('flatten_judgments', ROOT / 'experiments/rq2/judgments/flatten_judgments.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = sys.argv
    try:
        sys.argv = [str(spec.origin), '--judgments', str(judgments), '--out', str(out),
                    '--selection-dir', str(ROOT / 'experiments/rq2/selection')]
        module.main()
    finally:
        sys.argv = argv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scores', type=Path, required=True, help='--out directory of score_rq2.py')
    ap.add_argument('--out', type=Path, help='default: <scores>/tables')
    ap.add_argument('--compare', action='store_true')
    a = ap.parse_args()
    judgments = a.scores.resolve() / 'judgments'
    out = (a.out or a.scores / 'tables').resolve()
    runs = list(csv.DictReader(open(judgments / 'run_judgments.csv')))
    flatten(judgments, out / 'judgments')
    report = dict(runs=len(runs), judgments=2 * len(runs), flattened=str(out / 'judgments'))
    expected = {(m, g, arm, str(r)) for m in ('qwen38max', 'opus5')
                for g in {x['game'] for x in csv.DictReader(open(ROOT / 'experiments/rq2/selection/selected_conditions.csv'))}
                for arm in (('none', 'target_only', 'target_change') if m == 'qwen38max' else ('none', 'target_change'))
                for r in range(1, 11)}
    observed = [(r['model'], r['game'], r['arm'], str(int(r['replicate']))) for r in runs]
    complete = len(observed) == RUNS and set(observed) == expected
    if complete:
        subprocess.run([sys.executable, str(ROOT / 'experiments/rq2/aggregate/aggregate_rq2.py'), '--judgments-dir', str(out / 'judgments'),
                        '--outcomes', str(DATA / 'rq2/aggregate/inputs/run_outcomes.csv'), '--out', str(out / 'aggregate')], check=True)
        report['aggregate'] = str(out / 'aggregate')
    else:
        report['aggregate'] = f'skipped: {len(runs)} of {RUNS} runs have both judgments'
    if a.compare:
        pairs = [(out / 'judgments' / f, DATA / 'rq2/judgments' / f) for f in FLAT]
        if complete:
            saved = DATA / 'rq2/aggregate/out'
            pairs += [(out / 'aggregate' / p.name, p) for p in sorted(saved.iterdir()) if p.is_file()]
        diff = [str(new.relative_to(out)) for new, ref in pairs if not (new.exists() and filecmp.cmp(new, ref, shallow=False))]
        report['compared'] = len(pairs)
        report['identical'] = len(pairs) - len(diff)
        report['different'] = diff
    print(json.dumps(report, indent=1))
    if a.compare and report['different']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
