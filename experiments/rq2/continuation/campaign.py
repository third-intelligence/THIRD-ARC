#!/usr/bin/env python3
"""Run RQ2 continuations (None, Target-only and Target+Change) for the cases of a campaign configuration.

For each case, the source RQ1 run is restored at the checkpoint observation from its saved ledger and recording
(harness/scripts/prepare_checkpoint.py), and each continuation then plays 15 new actions against its own local game
server (harness/code/runtime/run_one.py). In the Target-only and Target+Change arms the message of the case is supplied once, before
the first resumed observation report; the arms then continue autonomously. When the command is run again with the same --out, complete continuations are kept and the other
continuations reuse their saved model calls.

Configuration (JSON; make_campaign.py writes it from conditions.json):
  {"replicates": 10, "workers": 2, "port_base": 9600,
   "cases": [{"name": "su15_qwen38max_s1_step2", "cell": "su15_qwen38max_plain_s1", "step": 2, "event_id": 1,
              "cue": "<intervention message>", "source_dir": "<folder with ledger.jsonl and recording.jsonl>",
              "launch_settings": {<source run identifiers>},
              "gameserver": "<optional game server for this case>"}]}
Relative paths are resolved against the folder of the configuration file.

Environment:
  OPENROUTER_API_KEY     required, except with --prepare-only (OPENROUTER_BASE_URL optionally changes the endpoint)
  RQ2_GAMESERVER_SOURCE  the game server (pipeline/env/gameserver) with its Python environment in .venv

Output (--out):
  <case>/target/targets.json   the prepared checkpoint
  <case>/runs/<run_id>/        one folder per continuation (see run_one.py); run IDs are
                               <game>_<model>_trial<seed>_obs<step>_<none|target_only|target_change>_r<NN>
  <case>/logs/                 output of the game server set-up and of run_one.py per continuation
  results.json                 per case and arm, the first action of each complete continuation that reached a new
                               level within the 15 actions (Section 3.4, Appendix I.5)
"""
import argparse
import concurrent.futures
import fcntl
import json
import os
import queue
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / 'harness/code/runtime'
sys.path.insert(0, str(HERE / 'harness/scripts'))
import runs as R  # noqa: E402
from prepare_checkpoint import prepare  # noqa: E402  (also puts harness/code/runtime on the path)
from protocol_binding import ARMS, WINDOW_STEPS as WINDOW, run_id  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--prepare-only', action='store_true',
                    help='only prepare and check the checkpoints (no model call, no game server)')
    ap.add_argument('--replicates', type=int, help='continuations per arm (default: the configuration)')
    ap.add_argument('--workers', type=int, help='continuations run in parallel (default: the configuration)')
    ap.add_argument('--only-case', help='run only this case')
    ap.add_argument('--arm', choices=ARMS, help='run only this arm')
    ap.add_argument('--jobs', default='', help='run only these continuations: comma-separated <case>:<arm>:<replicate>')
    return ap.parse_args()


def prepare_case(c, root, out):
    """Prepare the checkpoint of case `c` once; later calls check that the prepared target matches the case."""
    path = out / c['name'] / 'target' / 'targets.json'
    if not path.exists():
        prepare(path.parent, c['cell'], c['step'], c['cue'], root / c['source_dir'], c['launch_settings'])
    t = R.read(path)['rows'][0]
    e = t['entry']
    if (e['cell'], e['step'], e['cue'], t['launch_settings']) != \
            (c['cell'], c['step'], c['cue'].strip(), c['launch_settings']):
        raise SystemExit(f"{c['name']}: {path} was prepared with other settings; use a new --out")
    return path, t


def wait_for_server(port, seconds=120):
    for _ in range(seconds):
        try:
            with urlopen(f'http://127.0.0.1:{port}/api/healthcheck', timeout=2) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f'game server on port {port} is not ready')


def main():
    a = parse_args()
    root = a.config.resolve().parent
    cfg = json.loads(a.config.read_text())
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / 'campaign.lock', 'a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'another campaign is running in {out}')
    n = a.replicates or cfg['replicates']
    workers = a.workers or cfg['workers']
    port_base = cfg.get('port_base', 9600)
    cases = [c for c in cfg['cases'] if not a.only_case or c['name'] == a.only_case]
    targets = {c['name']: prepare_case(c, root, out) for c in cases}
    if a.prepare_only:
        print(json.dumps({'prepared': sorted(targets)}))
        return
    if not os.environ.get('OPENROUTER_API_KEY'):
        raise SystemExit('OPENROUTER_API_KEY is not set')
    os.environ.update(RQ2_SERVER_ROOT=str(out / 'servers'), RQ2_PORT_BASE=str(port_base), PYTHONDONTWRITEBYTECODE='1')

    jobs = [(c, r, arm) for r in range(1, n + 1) for c in cases for arm in ((a.arm,) if a.arm else ('target_change', 'none'))
            if arm != 'target_only' or c['cell'].split('_')[1] == 'qwen38max']
    if a.jobs:
        selected = set(a.jobs.split(','))
        jobs = [j for j in jobs if f"{j[0]['name']}:{j[2]}:{j[1]}" in selected]

    def run(job, slot):
        c, rep, arm = job
        path, t = targets[c['name']]
        case_dir = out / c['name']
        run_dir = case_dir / 'runs' / run_id(t['entry'], arm, rep)
        result = {'case': c['name'], 'arm': arm, 'replicate': rep, 'run_id': run_dir.name}
        if (run_dir / 'done.json').exists():
            done = R.read(run_dir / 'done.json')
            if done.get('valid_complete') and R.digest(run_dir / 'steps.jsonl') == done['steps_sha256']:
                return {**result, 'status': 'complete'}
        env = dict(os.environ)
        if c.get('gameserver'):
            env['RQ2_GAMESERVER_SOURCE'] = str(root / c['gameserver'])
        log_path = case_dir / 'logs' / f'{arm}_r{rep:02d}.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as log:
            subprocess.run([sys.executable, '-B', str(RUNTIME / 'setup_gameserver.py'), '--worker', str(slot)],
                           stdout=log, stderr=log, env=env)
            wait_for_server(port_base + slot - 1)
            rc = subprocess.run([sys.executable, '-B', str(RUNTIME / 'run_one.py'), '--targets', str(path),
                                 '--target-id', t['target_id'], '--arm', arm, '--replicate', str(rep),
                                 '--worker', str(slot), '--out-root', str(case_dir)],
                                stdout=log, stderr=log, env=env).returncode
        return {**result, 'status': 'complete' if rc == 0 else 'failed', 'log': str(log_path)}

    slots = queue.Queue()
    for slot in range(1, workers + 1):
        slots.put(slot)

    def run_in_slot(job):
        slot = slots.get()
        try:
            return run(job, slot)
        except Exception as ex:
            return {'case': job[0]['name'], 'arm': job[2], 'replicate': job[1], 'status': 'failed',
                    'error': f'{type(ex).__name__}: {ex}'}
        finally:
            with open(os.devnull, 'w') as null:
                subprocess.run([sys.executable, '-B', str(RUNTIME / 'setup_gameserver.py'), '--worker', str(slot), '--stop'],
                               stdout=null, stderr=null)
            # Wait until the server has released its port before the slot is used again.
            port = port_base + slot - 1
            for _ in range(100):
                with socket.socket() as sock:
                    if sock.connect_ex(('127.0.0.1', port)) != 0:
                        break
                time.sleep(.1)
            slots.put(slot)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run_in_slot, j) for j in jobs]):
            results.append(f.result())
            print(json.dumps(results[-1]), flush=True)
    summarize(cases, targets, out, n)
    failed = [r for r in results if r['status'] != 'complete']
    print(json.dumps({'continuations': len(results), 'failed': len(failed)}))
    sys.exit(1 if failed else 0)


def summarize(cases, targets, out, n):
    """Write results.json: per case and arm, the first attainment of each complete continuation (the first action
    whose state after the action has more completed levels than at resumption, within the 15 actions; a run that later
    resets is counted at its first attainment)."""
    path = out / 'results.json'
    summary = R.read(path) if path.exists() else {}
    for c in cases:
        t = targets[c['name']][1]
        summary[c['name']] = {}
        for arm in ARMS:
            if arm == 'target_only' and t['entry']['model'] != 'qwen38max':
                continue
            rows = []
            for done, steps in R.completed(out / c['name'] / 'runs', t, arm):
                if R.replicate(done['run_id']) > n:
                    continue
                if arm in ('target_only', 'target_change'):
                    assert steps[0]['injection_text'] == t['entry']['cue'] and all(not s.get('injection_text') for s in steps[1:])
                start = steps[0]['observation']['levels_completed']
                first = next((i for i, s in enumerate(steps[:WINDOW], 1) if s['after']['levels_completed'] > start), None)
                rows.append({'run_id': done['run_id'], 'steps_sha256': done['steps_sha256'],
                             'first_level_gain_action': first, 'attained': int(first is not None)})
            summary[c['name']][arm] = {'complete': len(rows), 'replicates': n,
                                       'runs_attained': sum(r['attained'] for r in rows), 'runs': rows}
    R.write(path, summary)


if __name__ == '__main__':
    main()
