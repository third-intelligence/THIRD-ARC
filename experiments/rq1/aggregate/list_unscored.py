"""List the RQ1 observations that are not scored, with the reason (unscored_observations.csv).

Every observation call in the ledger of an RQ1 run is either scored (both judges have a judgment for it in
results/rq1/judgments/) or listed in unscored_observations.csv (columns run, step, reason) with the first reason that applies:

  first_observation             the first observation of the run; there is no earlier frame to compare with
  frame_not_presented           the request carried the frame-omission notice ([FRAME OMITTED: ...]) instead of the frame
  previous_frame_not_presented  the previous frame was not in the request
  not_aligned                   the presented frame was not found in the run's recording
  overflow                      the ledger marks the request as too large for the context budget (overflow_flag)
  unmatched_gt                  the GT row of the presented frame fails the consistency check of the GT builder (event
                                lines if and only if the screen changed; pipeline/gt/REGENERATE.md)
  request_check                 the size check of the request flagged the call (the prompt-token count reported by the
                                API against the client-side size estimate of the request)
  empty_reasoning_log           the Reasoning Log is empty (judge_skip in predictions.json)

unmatched_gt and request_check are read from results/rq1/inputs/excluded_observations.csv, which make_predictions.py
also reads.

The observations are aligned with the recording by pipeline/gt/replay/align_ledger_gt.py. The script checks for every run
that the ledger observations are the scored observations plus the listed ones, and exits with status 1 otherwise.
No model calls.

Inputs: the run folders logs/rq1/<run>/ (ledger.jsonl[.gz] and recording.jsonl[.gz]),
results/rq1/inputs/ and results/rq1/judgments/.

Usage:
  python experiments/rq1/aggregate/list_unscored.py    # writes work/rq1/aggregate/outputs/unscored_observations.csv
"""
import argparse
import csv
import gzip
import importlib.util
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REASONS = ('first_observation', 'frame_not_presented', 'previous_frame_not_presented', 'not_aligned', 'overflow',
           'unmatched_gt', 'request_check', 'empty_reasoning_log')


def load_aligner():
    spec = importlib.util.spec_from_file_location('align_ledger_gt', ROOT / 'pipeline/gt/replay/align_ledger_gt.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_jsonl(run_dir, stem):
    for name, opener in ((f'{stem}.jsonl', open), (f'{stem}.jsonl.gz', gzip.open)):
        if (run_dir / name).is_file():
            with opener(run_dir / name, 'rt', encoding='utf-8') as f:
                return [json.loads(line) for line in f if line.strip()]
    raise FileNotFoundError(f'{run_dir}/{stem}.jsonl[.gz] not found')


def unscored(job):
    """(rows, n_observations) of one run; rows are (step, reason) of the observations without a judgment."""
    run, run_dir, inputs, judged, excluded = job
    A = load_aligner()
    ledger, recording = read_jsonl(run_dir, 'ledger'), read_jsonl(run_dir, 'recording')
    aligned, _ = A.align(ledger, recording)
    obs = [r for r in ledger if r.get('call_kind') == 'observation']
    assert [r['step'] for r in obs] == [a['step'] for a in aligned], run
    preds = {int(p['step']): p for p in json.loads((inputs / run / 'predictions.json').read_text())}
    first = min(r['step'] for r in obs)
    rows = []
    for r, a in zip(obs, aligned):
        step = r['step']
        if step in judged:
            continue
        p = preds.get(step)
        assert p is None or p.get('judge_skip'), f'{run} step {step}: in the judge input but not judged'
        empty = not (r.get('response_text') or '').strip()
        notice = A.FRAME_OMITTED_PROSE_RE.fullmatch(A.newest_frame_or_stub_message(r.get('actual_messages', [])) or '')
        if step == first:
            reason = 'first_observation'
        elif notice:
            reason = 'frame_not_presented'
        elif not r.get('prev_frame_present'):
            reason = 'previous_frame_not_presented'
        elif not a['aligned']:
            reason = 'not_aligned'
        elif r.get('overflow_flag'):
            reason = 'overflow'
        elif step in excluded:
            reason = excluded[step]
        elif empty:
            reason = 'empty_reasoning_log'
        else:
            raise AssertionError(f'{run} step {step}: not judged and no reason applies')
        assert not (p and reason != 'empty_reasoning_log' and step != first), f'{run} step {step}: {reason} in the judge input'
        rows.append((step, reason))
    return rows, len(obs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs-dir', type=Path, default=ROOT / 'logs/rq1',
                    help='folder with <run>/ledger.jsonl[.gz] and recording.jsonl[.gz]')
    ap.add_argument('--inputs', type=Path, default=ROOT / 'results/rq1/inputs')
    ap.add_argument('--judgments', type=Path, default=ROOT / 'results/rq1/judgments')
    ap.add_argument('--out', type=Path, default=ROOT / 'work/rq1/aggregate/outputs', help='output folder')
    a = ap.parse_args()
    manifest = list(csv.DictReader((a.judgments / 'judgments_manifest.csv').open()))
    judged = {}
    for m in manifest:
        steps = {int(s['step']) for s in json.loads((a.judgments / m['path']).read_text())['steps']}
        assert judged.setdefault(m['cell_id'], steps) == steps, f"{m['cell_id']}: the judges hold different observations"
    excluded = {}
    with open(a.inputs / 'excluded_observations.csv', newline='') as f:
        for r in csv.DictReader(f):
            assert r['reason'] in REASONS, r
            excluded.setdefault(r['run'], {})[int(r['step'])] = r['reason']
    out, n_obs, failed = [], 0, []
    runs = sorted(judged)
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        results = list(ex.map(unscored, [(run, a.runs_dir / run, a.inputs, judged[run], excluded.get(run, {}))
                                         for run in runs]))
    for run, (rows, n) in zip(runs, results):
        n_obs += n
        if n != len(judged[run]) + len(rows):
            failed.append(run)
        out += [(run, step, reason) for step, reason in rows]
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / 'unscored_observations.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['run', 'step', 'reason'])
        w.writerows(out)
    counts = Counter(r for _, _, r in out)
    print(json.dumps(dict(runs=len(judged), observations=n_obs, scored=sum(len(s) for s in judged.values()),
                          unscored=len(out), by_reason={k: counts[k] for k in REASONS}, runs_not_reconciled=failed)))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
