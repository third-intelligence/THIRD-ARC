#!/usr/bin/env python3
"""Prepare the checkpoint of one case: the target file read by run_one.py, checked by a preflight.

The target holds the source run's ledger.jsonl and recording.jsonl (path and SHA-256), the
source run, the checkpoint observation and the intervention message. The preflight restores
the source run at the checkpoint from its saved responses (no model call, no game server) and checks that the
rebuilt history equals the source run's observation request at the checkpoint and that the request settings equal
those of the source run.

Usage (campaign.py calls prepare() directly):
  python prepare_checkpoint.py --cell su15_qwen38max_plain_s1 --step 2 --source-dir <run folder> \\
      --launch-settings launch.json --cue-file cue.txt --out <folder>
"""
import argparse, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code/runtime'))
from source_loader import dump  # noqa: E402
from run_one import preflight  # noqa: E402

def spec(p):
    p = Path(p).resolve()
    return {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}


def target_id(cell, step):
    return f'{cell}__step{step}'


def prepare(dest, cell, step, cue, source_dir, launch_settings):
    """Write <dest>/targets.json and run the preflight; returns the path of targets.json."""
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / 'targets.json'
    if out.exists():
        raise ValueError(f'{out} exists; use a new output folder')
    if not 2 <= step <= 50:
        raise ValueError('the checkpoint observation must be 2 to 50')
    text = cue.strip()
    if not text:
        raise ValueError('empty intervention message')
    source = {'io': spec(Path(source_dir) / 'ledger.jsonl'), 'recording': spec(Path(source_dir) / 'recording.jsonl')}
    game, model = cell.split('_')[:2]
    entry = {'game': game, 'model': model, 'cell': cell, 'seed': launch_settings['seed'], 'step': step,
             'window_steps': 15, 'cue': text}
    tid = target_id(cell, step)
    dump(out, {'rows': [{'target_id': tid, 'entry': entry, 'source': source, 'launch_settings': launch_settings}]})
    try:
        preflight(argparse.Namespace(targets=str(out), target_id=tid))
    except Exception:
        out.unlink()
        raise
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cell', required=True, help='source RQ1 run, <game>_<model>_plain_s<seed>')
    ap.add_argument('--step', type=int, required=True, help='checkpoint observation')
    ap.add_argument('--source-dir', required=True, help='folder with the source run\'s ledger.jsonl and recording.jsonl')
    ap.add_argument('--launch-settings', type=Path, required=True, help='JSON file: source run identifiers')
    ap.add_argument('--cue-file', type=Path, required=True, help='intervention message')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    print(prepare(a.out, a.cell, a.step, a.cue_file.read_text(), a.source_dir,
                  json.loads(a.launch_settings.read_text())))


if __name__ == '__main__':
    main()
