"""JSON helpers and the lookup of completed continuations, used by campaign.py."""
import hashlib, json, os
from pathlib import Path


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, p)


def lines(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def replicate(run_id):
    return int(run_id.rsplit('_r', 1)[1])


def completed(runs, target, condition):
    """Complete continuations of `condition` ('none', 'target_only' or 'target_change') of `target` under the folder `runs`.

    Returns a list of (done, steps); raises ValueError if a run folder marked complete does not check out.
    """
    entry = target['entry']
    results = []
    for p in sorted(Path(runs).glob('*/done.json')):
        d = read(p)
        if d.get('valid_complete') is not True or d['target_id'] != target['target_id'] or d['condition'] != condition:
            continue
        steps_path = p.with_name('steps.jsonl')
        if digest(steps_path) != d['steps_sha256']:
            raise ValueError(f'{steps_path}: SHA-256 differs from done.json')
        ss = lines(steps_path)
        if not ss or len(ss) != d['window_steps']:
            raise ValueError(f'{steps_path}: number of steps differs from done.json')
        if [s['step'] for s in ss] != list(range(entry['step'], entry['step'] + len(ss))):
            raise ValueError(f'{steps_path}: steps are not consecutive from the checkpoint')
        if sum(s.get('injected') is True for s in ss) != (1 if condition in ('target_only', 'target_change') else 0):
            raise ValueError(f'{steps_path}: number of injections differs from the arm')
        results.append((d, ss))
    return results
