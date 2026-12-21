#!/usr/bin/env python3
"""Run one RQ1 episode (one model, one game, one original trial) with the settings in configs/rq1_models.json.

A game server must already be listening on --port. Credentials are read from the
environment only:
  OPENAI_API_KEY   key for the model endpoint (OpenRouter key for opus5 / qwen38max)
  OPENAI_BASE_URL  endpoint URL (defaults to https://openrouter.ai/api/v1 for OpenRouter models;
                   required for self-hosted models)
Self-hosted models (gemma, qwen27b) set AGENT_SELF_HOSTED_ENDPOINT=1 in configs/rq1_models.json,
so an explicitly configured thinking switch can be sent in chat_template_kwargs.enable_thinking.
The original trial number (--replicate) is a label only; it is not passed to the model.

The ledger of the model calls is written to <out>/ledger.jsonl and the game recording to <out>/recording.jsonl.

Example:
  python run_rq1.py --model opus5 --game ls20 --replicate 2 --port 8001 --out runs/ls20_opus5_plain_s2
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build_env(model, port, out, max_actions=None):
    """(agent, env, missing): missing names a variable that the run needs and that is not set."""
    cfg = json.loads((HERE / 'configs/rq1_models.json').read_text())
    m = cfg['models'][model]
    env = dict(os.environ)
    env.update(cfg['common']['env'])
    env.update(m['env'])
    if max_actions is not None:
        env['AGENT_MAX_ACTIONS'] = str(max_actions)
    missing = None
    if m['access'] == 'openrouter':
        env.setdefault('OPENAI_BASE_URL', 'https://openrouter.ai/api/v1')
    elif not env.get('OPENAI_BASE_URL'):
        missing = 'OPENAI_BASE_URL must point to the self-hosted endpoint for ' + model
    out = Path(out).resolve()
    env.update({
        'SCHEME': 'http', 'HOST': '127.0.0.1', 'PORT': str(port),
        'ARC_BASE_URL': f'http://127.0.0.1:{port}', 'GAMESERVER_URL': f'http://127.0.0.1:{port}',
        'RECORDINGS_DIR': str(out / 'recordings'),
        'AGENT_LEDGER_PATH': str(out / 'ledger.jsonl'),
        'ARC_API_KEY': env.get('ARC_API_KEY', 'local'),
    })
    return m['agent'], env, missing


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, choices=['opus5', 'qwen38max', 'qwen27b', 'gemma'])
    p.add_argument('--game', required=True, help='game id, e.g. ls20')
    p.add_argument('--replicate', type=int, required=True, choices=range(1, 6),
                   help='original trial 1-5; a label only, not passed to the model')
    p.add_argument('--port', type=int, default=8001)
    p.add_argument('--out', required=True)
    p.add_argument('--dry-run', action='store_true', help='print the settings without running')
    p.add_argument('--max-actions', type=int, help='stop after this many actions (default: configs value, 50); '
                   'used for short replay checks')
    a = p.parse_args()
    agent, env, missing = build_env(a.model, a.port, a.out, a.max_actions)
    cmd = [sys.executable, str(HERE / 'main.py'), '-a', agent, '-g', '+' + a.game]
    if a.dry_run:
        shown = {k: v for k, v in env.items() if k.startswith(('AGENT_', 'OPENAI_BASE_URL', 'PORT'))}
        settings = {'command': cmd, 'env': shown}
        if missing:
            settings['note'] = missing
        print(json.dumps(settings, indent=2))
        return
    if missing:
        sys.exit(missing)
    if not env.get('OPENAI_API_KEY'):
        sys.exit('OPENAI_API_KEY is not set')
    rec_dir = Path(env['RECORDINGS_DIR'])
    rec_dir.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(cmd, env=env, cwd=HERE).returncode
    # keep the recording under the name used in logs/rq1/
    recordings = sorted(rec_dir.glob('*.recording.jsonl'))
    if len(recordings) == 1:
        recordings[0].replace(rec_dir.parent / 'recording.jsonl')
        if not any(rec_dir.iterdir()):
            rec_dir.rmdir()
    sys.exit(rc)


if __name__ == '__main__':
    main()
