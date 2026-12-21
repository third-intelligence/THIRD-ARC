#!/usr/bin/env python3
"""Write the campaign configuration of RQ2 conditions listed in conditions.json, and optionally run it.

For the selected conditions this script writes, under --out:

  campaign.json        configuration for campaign.py, one case per condition: source run, checkpoint observation,
                       intervention message
  sources/<run>/       the decompressed ledger.jsonl and recording.jsonl of a source run, when --source-root holds
                       gzip-compressed files (ledger.jsonl.gz, recording.jsonl.gz)
  gameserver/<case>/   only for a condition with game_server_files: a view of the game server (--gameserver) in which
                       each listed path holds the given file of the game server (pipeline/env/gameserver/variants/, the game
                       file of the source run's revision); all other entries are links to the game server

and checks the SHA-256 of each source run's ledger.jsonl and recording.jsonl against conditions.json. The source runs
are read from --source-root, which holds one folder per source run, <source-root>/<source_cell>/ (for example
logs/rq1/).

Modes:
  (default)       print the campaign.py command
  --prepare-only  run campaign.py --prepare-only: each checkpoint is restored from the saved responses of the source
                  run without model calls or game server, and the rebuilt history is compared with the source run's
                  observation request at the checkpoint
  --run           run campaign.py (needs OPENROUTER_API_KEY and the game server with its Python environment in .venv,
                  see campaign.py)
The continuations are written to <out>/continuations/.

Usage:
  python experiments/rq2/continuation/make_campaign.py --source-root logs/rq1 --out work/rq2_continuation
  python experiments/rq2/continuation/make_campaign.py --source-root logs/rq1 --out work/rq2_continuation \\
      --cases su15_qwen38max_s1_step2,sb26_opus5_s2_step3 --replicates 1 --prepare-only
"""
import argparse
import gzip
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def source_dir(cond, root, out):
    """Folder with the decompressed ledger.jsonl and recording.jsonl of the source run, checked by SHA-256."""
    src = root / cond['source_cell']
    names = list(cond['source_run_files'])
    if all((src / n).is_file() for n in names):
        folder = src
    else:
        folder = out / 'sources' / cond['source_cell']
        for n in names:
            dest = folder / n
            if dest.is_file():
                continue
            gz = src / (n + '.gz')
            if not gz.is_file():
                raise SystemExit(f'{cond["case"]}: neither {src / n} nor {gz} exists')
            folder.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + '.tmp')
            with gzip.open(gz, 'rb') as f, open(tmp, 'wb') as g:
                shutil.copyfileobj(f, g)
            os.replace(tmp, dest)
    for n, expected in cond['source_run_files'].items():
        got = sha256(folder / n)
        if got != expected:
            raise SystemExit(f'{cond["case"]}: {folder / n} has SHA-256 {got}, expected {expected}')
    return folder.resolve()


def gameserver_view(source, dest, files):
    """Links to every entry of the game server `source`, except the listed paths, which hold copies of the listed files
    of the game server (checked by SHA-256)."""
    source = source.resolve()
    targets = {Path(f['path']) for f in files}
    dirs = {d for t in targets for d in t.parents if d != Path('.')}

    def fill(rel):
        (dest / rel).mkdir(parents=True, exist_ok=True)
        for child in sorted((source / rel).iterdir()):
            r = rel / child.name
            if r in dirs:
                fill(r)
            elif r not in targets and child.name not in ('__pycache__', 'recordings'):
                link = dest / r
                if link.is_symlink():
                    if link.resolve() != child.resolve():
                        raise SystemExit(f'{link} points elsewhere; use a new --out')
                else:
                    link.symlink_to(child, target_is_directory=child.is_dir())
    fill(Path('.'))
    for f in files:
        data = (source / f['file']).read_bytes()
        if hashlib.sha256(data).hexdigest() != f['sha256']:
            raise SystemExit(f"{source / f['file']} has an unexpected SHA-256")
        path = dest / f['path']
        if not path.exists():
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise SystemExit(f'{path} exists with different content; use a new --out')
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source-root', type=Path, required=True, help='folder with one sub-folder per source run')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cases', default='all', help='comma-separated case names from conditions.json, or "all"')
    ap.add_argument('--arm', choices=['none', 'target_only', 'target_change'], help='message condition; target_only uses conditions_target_only.json')
    ap.add_argument('--conditions', type=Path, default=HERE / 'conditions.json')
    ap.add_argument('--replicates', type=int, default=10, help='continuations per arm (1 to 10)')
    ap.add_argument('--workers', type=int, default=2, help='continuations run in parallel, each with its own game server')
    ap.add_argument('--port-base', type=int, default=9600, help='first local port of the game-server workers')
    ap.add_argument('--python', default=sys.executable, help='interpreter for the continuations (default: this python)')
    ap.add_argument('--gameserver', type=Path, default=os.environ.get('RQ2_GAMESERVER_SOURCE') or REPO / 'pipeline' / 'env' / 'gameserver',
                    help='game server (default: RQ2_GAMESERVER_SOURCE, else pipeline/env/gameserver)')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    a = ap.parse_args()
    if not 1 <= a.replicates <= 10:
        raise SystemExit('--replicates must be 1 to 10')
    if a.arm == 'target_only' and a.conditions == HERE / 'conditions.json':
        a.conditions = HERE / 'conditions_target_only.json'
    if a.conditions.name == 'conditions_target_only.json' and a.arm is None:
        a.arm = 'target_only'
    if a.arm == 'target_change' and a.conditions.name == 'conditions_target_only.json':
        raise SystemExit('target_change requires conditions.json')
    doc = json.loads(a.conditions.read_text(encoding='utf-8'))
    conds = {c['case']: c for c in doc['conditions']}
    wanted = list(conds) if a.cases == 'all' else a.cases.split(',')
    unknown = [c for c in wanted if c not in conds]
    if unknown:
        raise SystemExit(f'unknown cases: {unknown}; see {a.conditions}')
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for name in wanted:
        cond = conds[name]
        case = {'name': name, 'cell': cond['source_cell'], 'step': cond['step'], 'event_id': cond['event_id'],
                'cue': cond['cue'], 'source_dir': str(source_dir(cond, a.source_root.resolve(), out)),
                'launch_settings': cond['source_launch_settings']}
        if cond.get('game_server_files'):
            if a.gameserver:
                case['gameserver'] = str(gameserver_view(Path(a.gameserver), out / 'gameserver' / name,
                                                         cond['game_server_files']))
            elif not a.prepare_only:
                raise SystemExit(f'{name}: --gameserver (or RQ2_GAMESERVER_SOURCE) is needed to build its game-server view')
        cases.append(case)
    config = out / 'campaign.json'
    config.write_text(json.dumps({'replicates': a.replicates, 'workers': a.workers, 'port_base': a.port_base,
                                  'cases': cases}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    argv = [a.python, '-B', str(HERE / 'campaign.py'), '--config', str(config), '--out', str(out / 'continuations')]
    if a.arm:
        argv += ['--arm', a.arm]
    if not (a.prepare_only or a.run):
        print(' '.join(shlex.quote(x) for x in argv))
        return
    env = dict(os.environ)
    if a.gameserver:
        env['RQ2_GAMESERVER_SOURCE'] = str(Path(a.gameserver).resolve())
    rc = subprocess.run(argv + (['--prepare-only'] if a.prepare_only else []), env=env, cwd=REPO).returncode
    sys.exit(rc)


if __name__ == '__main__':
    main()
