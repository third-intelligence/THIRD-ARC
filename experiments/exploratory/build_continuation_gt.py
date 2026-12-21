#!/usr/bin/env python3
"""Rebuild the GT of the continuations in results/exploratory/continuation_gt/ (the 15-action windows of the
comparisons of Table 62).

The GT of a continuation is built in the same way as the GT of an RQ1 run (pipeline/gt/REGENERATE.md): the actions of the
source RQ1 run up to the resumed observation, followed by the actions of the continuation, are replayed on the game
server of the source run's revision with the source run's builder and row layout (pipeline/gt/run_builders.csv). Every
replayed frame is checked against the recorded frame by hash, and the GT lines are read from the server's event log.
Row 0 is the reset; observation n of the continuation is judged against the GT lines of row n - 1.

The runs are those judged in the continuation window (results/exploratory/judgments/judged_observations.csv, scope
`continuation`). For each run the script writes the replay input of pipeline/gt/regenerate.py:
  - actions and frames of the source run (logs/rq1/<source_run>/) up to the resumed observation,
    checked against the frame hashes of results/rq1/inputs/<source_run>/gt.jsonl;
  - the actions of the continuation from its archive (results/exploratory/runs/run_index.csv gives its path).
    An archive with steps.jsonl gives the frame before the first action and after each action. An archive with run.jsonl gives
    the frame hash after each action and the frame presented at each observation; the frame after the last action,
    which no observation presents, is taken from a replay and checked against its saved hash.

No model calls; the game server runs on 127.0.0.1.

Usage (from the repository root):
  python experiments/exploratory/build_continuation_gt.py --out-dir work/continuation_gt \\
      --server-python pipeline/env/gameserver/.venv/bin/python

Output: <out-dir>/<run_id>/gt.jsonl and <out-dir>/regenerate_summary.tsv (the columns of pipeline/gt/regenerate.py). Each file
is compared byte for byte with results/exploratory/continuation_gt/<run_id>/gt.jsonl (--compare-dir); the exit status is 0 when every
file is identical and every replayed frame matches.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'pipeline/gt'))
sys.path.insert(0, str(ROOT / 'pipeline/gt/replay'))
import regenerate as RG  # noqa: E402
import build_gt as BUILD_GT  # noqa: E402

NAME2ID = {'RESET': 0, **{f'ACTION{i}': i for i in range(1, 7)}}


def canon_hash(frame):
    """sha1 of the canonical JSON of a frame (as pipeline/gt/replay/build_gt.py)."""
    return hashlib.sha1(json.dumps(frame, separators=(',', ':')).encode('utf-8')).hexdigest()


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def jsonl(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def read_archive(path):
    with tarfile.open(path) as tf:
        names = set(tf.getnames())
        return {n: tf.extractfile(n).read().decode('utf-8') for n in ('resume.json', 'steps.jsonl', 'run.jsonl')
                if n in names}


def action_text(name, x=None, y=None):
    d = {'action': name}
    if x is not None:
        d['x'], d['y'] = x, y
    return json.dumps(d)


def frame_from_prompt(text):
    """Grids of the '# Frame:' section of an observation request."""
    section = text.split('# Frame:', 1)[1].split('\n#', 1)[0]
    grids = []
    for line in section.splitlines():
        s = line.strip()
        if s.startswith('Grid ') and s.endswith(':'):
            grids.append([])
        elif s.startswith('['):
            grids[-1].append(json.loads(s))
    return grids


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read().decode('utf-8')
        return json.loads(raw) if raw else {}


def replay_last(port, game, ledger):
    """Frame, state and level count after the last action of a ledger, from a replay on a new card. The actions are
    read and sent as pipeline/gt/replay/build_gt.py reads and sends them."""
    with tempfile.TemporaryDirectory(prefix='replay_') as tmp:
        path = Path(tmp) / 'ledger.jsonl'
        path.write_text(''.join(json.dumps({k: x.get(k) for k in ('call_kind', 'step', 'response_text')}) + '\n'
                                for x in ledger))
        actions = BUILD_GT.parse_ledger_actions(path)
    base, card = f'http://127.0.0.1:{port}', f'cont_{uuid.uuid4().hex}'
    resp = post(f'{base}/api/cmd/RESET', {'game_id': '+' + game, 'card_id': card})
    guid = resp.get('guid')
    for a in actions:
        body = {'game_id': '+' + game, 'guid': guid, 'card_id': card}
        if a['x'] is not None:
            body['x'] = a['x']
        if a['y'] is not None:
            body['y'] = a['y']
        resp = post(f'{base}/api/cmd/{a["name"]}', body)
        guid = resp.get('guid') or guid
    return resp.get('frame'), resp.get('state'), resp.get('levels_completed')


class Source:
    """Actions and frames of a source RQ1 run, checked against the released GT."""

    def __init__(self, root, run):
        run_dir = root / 'logs/rq1' / run
        frames = [r for r in RG.read_jsonl(RG.find_input(run_dir, 'recording')) if 'frame' in (r.get('data') or {})]
        self.guid = frames[0]['data']['guid']
        ledger = RG.read_jsonl(RG.find_input(run_dir, 'ledger'))
        self.actions = sorted((r for r in ledger if r.get('call_kind') == 'action' and r.get('guid') == self.guid),
                              key=lambda r: r['step'])
        gt = RG.read_jsonl(root / 'results/rq1/inputs' / run / 'gt.jsonl')
        assert len(frames) == len(gt) == len(self.actions) + 1, run
        assert all(canon_hash(f['data']['frame']) == g['frame_hash'] for f, g in zip(frames, gt)), run
        self.frames = frames

    def prefix(self, step):
        """Ledger rows of actions 1..step-1 and recording rows of frames 0..step-1."""
        ledger = [dict(a) for a in self.actions[:step - 1]]
        assert [a['step'] for a in ledger] == list(range(1, step))
        return ledger, [json.loads(json.dumps(f)) for f in self.frames[:step]]


def continuation_input(run, files, src, port, game):
    """Ledger and recording rows of a continuation (source prefix followed by the continuation)."""
    resume = json.loads(files['resume.json'])
    step, n = int(resume['source_step']), int(resume['actions'])
    ledger, frames = src.prefix(step)
    if 'steps.jsonl' in files:
        steps = jsonl(files['steps.jsonl'])
        rec = [{'data': steps[0]['observation']}] + [{'data': s['after']} for s in steps]
        assert [int(s['step']) for s in steps] == list(range(step, step + n)) and len(rec) == n + 1, run
        assert canon_hash(rec[0]['data']['frame']) == canon_hash(frames[-1]['data']['frame']), (run, 'resumed frame')
        for i, s in enumerate(steps):
            a = s['action']
            assert canon_hash(s['observation']['frame']) == canon_hash(rec[i]['data']['frame']), (run, step + i)
            assert canon_hash(s['after']['frame']) == canon_hash(rec[i + 1]['data']['frame']), (run, step + i)
            assert rec[i + 1]['data']['action_input']['id'] == NAME2ID[a['name']], (run, step + i)
            ledger.append(dict(call_kind='action', step=step + i, guid=src.guid,
                               response_text=action_text(a['name'], a.get('x'), a.get('y'))))
            f = json.loads(json.dumps(rec[i + 1]))
            f['data']['guid'] = src.guid
            frames.append(f)
    else:
        records = jsonl(files['run.jsonl'])
        win = {int(r['window_step']['display_step']): r['window_step'] for r in records if r['record_type'] == 'window_step'}
        assert sorted(win) == list(range(step, step + n)) and all(w['executed'] for w in win.values()), run
        assert win[step]['observation_before_frame_hash'] == canon_hash(frames[-1]['data']['frame']), (run, 'resumed frame')
        for t in range(step, step + n):
            w = win[t]
            a = w['action']
            ledger.append(dict(call_kind='action', step=t, guid=src.guid,
                               response_text=action_text(a['action'], a.get('x'), a.get('y'))))
            if t + 1 in win:   # the frame presented at the next observation
                frame, state, levels = (frame_from_prompt(win[t + 1]['presented_prompt']), win[t + 1]['state_before'],
                                        int(win[t + 1]['levels_completed_before']))
                assert canon_hash(frame) == win[t + 1]['observation_before_frame_hash'], (run, t)
            else:              # after the last action: replayed
                frame, state, levels = replay_last(port, game, ledger)
                assert (state, levels) == (w['state_after'], int(w['levels_completed_after'])), (run, t)
            assert canon_hash(frame) == w['observation_after_frame_hash'], (run, t)
            f = json.loads(json.dumps(frames[-1]))
            f['data'].update(frame=frame, state=state, levels_completed=levels, action_input={'id': 0, 'data': {}})
            frames.append(f)
    assert len(ledger) == step - 1 + n and len(frames) == step + n, run
    return resume['source_run'], ledger, frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=ROOT, help='repository root, with logs/ and results/ (default: this repository)')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--compare-dir', type=Path, help='default: <root>/results/exploratory/continuation_gt')
    ap.add_argument('--runs', nargs='+', help='run ids (default: every run judged in the continuation window)')
    ap.add_argument('--gameserver', type=Path, default=RG.DEFAULT_GAMESERVER)
    ap.add_argument('--server-python', help='python with the game-server dependencies (default: <gameserver>/.venv/bin/python)')
    ap.add_argument('--port', type=int, default=8463)
    ap.add_argument('--keep-sessions', action='store_true', help='keep the game-server copy and its replay sessions')
    a = ap.parse_args()
    root, out = a.root.resolve(), a.out_dir.resolve()
    server_python = os.path.abspath(a.server_python or (a.gameserver / '.venv/bin/python'))
    a.compare_dir = a.compare_dir or root / 'results/exploratory/continuation_gt'
    runs = a.runs or sorted({r['run_id'] for r in read_csv(root / 'results/exploratory/judgments/judged_observations.csv')
                             if r['scope'] == 'continuation'})
    index = {r['run_id']: r for r in read_csv(root / 'results/exploratory/runs/run_index.csv')}
    builders = RG.read_run_builders()
    out.mkdir(parents=True, exist_ok=True)

    plans = {}
    for run in runs:
        cands = [index[run]['path']] if index.get(run, {}).get('path') else []
        cands += [f'logs/exploratory/{run}/run.tar.gz', f'logs/rq2/{run}/run.tar.gz']
        path = next(root / c for c in cands if (root / c).is_file())
        files = read_archive(path)
        source = json.loads(files['resume.json'])['source_run']
        plans[run] = dict(files=files, source=source, **builders[source])

    results, sources = [], {}
    for revision in sorted({p['revision'] for p in plans.values()}):
        gameserver = RG.build_gameserver(a.gameserver.resolve(), revision, out / f'gameserver_{RG.revision_label(revision)}')
        server = RG.start_server(gameserver, server_python, a.port, out / 'gameserver.log')
        args = argparse.Namespace(port=a.port, out_dir=out, keep_sessions=a.keep_sessions)
        try:
            with tempfile.TemporaryDirectory(prefix='work_', dir=out) as tmp:
                tmp = Path(tmp)
                for run in [r for r in runs if plans[r]['revision'] == revision]:
                    p = plans[run]
                    game = run.split('_')[0]
                    if p['source'] not in sources:
                        sources[p['source']] = Source(root, p['source'])
                    _, ledger, frames = continuation_input(run, p['files'], sources[p['source']], a.port, game)
                    d = tmp / 'inputs' / run
                    d.mkdir(parents=True)
                    (d / 'ledger.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in ledger))
                    (d / 'recording.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in frames))
                    ref = a.compare_dir / run / 'gt.jsonl'
                    plan = dict(run_id=run, game=game, layout=p['layout'], builder=RG.REPLAY / p['builder'],
                                ref=ref if ref.is_file() else None, expected_revision=revision)
                    r = dict(run_id=run, game=game, gameserver_revision=revision, expected_revision=revision,
                             builder=p['builder'], layout=p['layout'])
                    args.runs_dir = tmp / 'inputs'
                    try:
                        r.update(RG.regenerate_one(plan, args, tmp / 'work', gameserver))
                    except Exception as e:  # report and continue with the next run
                        r['error'] = f'{type(e).__name__}: {e}'
                    shutil.rmtree(d, ignore_errors=True)
                    results.append(r)
                    print(json.dumps(r, ensure_ascii=False), flush=True)
        finally:
            RG.stop_server(server)
            if not a.keep_sessions:
                shutil.rmtree(gameserver, ignore_errors=True)

    cols = ['run_id', 'game', 'gameserver_revision', 'expected_revision', 'builder', 'layout',
            'builder_rc', 'frame_hash_match', 'identity_ok', 'sha256', 'reference_sha256', 'match', 'error']
    with open(out / 'regenerate_summary.tsv', 'w', encoding='utf-8') as f:
        f.write('\t'.join(cols) + '\n')
        for r in results:
            f.write('\t'.join(str(r.get(c, '')) for c in cols) + '\n')
    frames_ok = sum(1 for r in results if r.get('frame_hash_match') and len(set(r['frame_hash_match'].split('/'))) == 1)
    compared = [r for r in results if 'match' in r]
    total = dict(runs=len(results), frames_all_matched=frames_ok, compared=len(compared),
                 identical=sum(r['match'] is True for r in compared), errors=sum('error' in r for r in results))
    print(json.dumps(total))
    ok = total['identical'] == total['compared'] == total['runs'] == frames_ok and not total['errors']
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
