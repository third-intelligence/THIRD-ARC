"""Run ID, length and conditions of a continuation.

protocol_binding.json records the source run (SHA-256 of its ledger and recording) and the settings of the run
(settings.json) that a continuation is bound to. A saved continuation is resumed, or kept when complete, only when
these are the same; the message is bound by the prepared target (campaign.py) and by
the SHA-256 of each saved request (run_one.py).
"""

import json

WINDOW_STEPS = 15
ARMS = ('none', 'target_only', 'target_change')


def run_id(entry, arm, replicate):
    """<game>_<model>_trial<source seed>_obs<checkpoint observation>_<none|target_only|target_change>_r<NN>."""
    if arm not in ARMS:
        raise ValueError(f'unknown arm {arm!r}')
    if arm == 'target_only' and entry['model'] != 'qwen38max':
        raise ValueError('target_only is defined only for qwen38max')
    return f"{entry['game']}_{entry['model']}_trial{entry['seed']}_obs{entry['step']}_{arm}_r{replicate:02d}"


def fingerprint(t, settings, arm, replicate):
    e = t['entry']
    source = {k: {'sha256': v['sha256']} for k, v in t['source'].items()}
    return {
        'target_id': t['target_id'],
        'arm': arm,
        'replicate': replicate,
        'source': source,
        'source_conditions': settings,
        'source_cell': e['cell'],
        'source_step': e['step'],
        'window_steps': WINDOW_STEPS,
    }


def check(d, expected):
    path = d / 'protocol_binding.json'
    if path.exists() and json.loads(path.read_text()) != expected:
        raise ValueError(f'{d} holds a continuation with other conditions; use a new output folder')


def window_steps(entry):
    if entry.get('window_steps', WINDOW_STEPS) != WINDOW_STEPS:
        raise ValueError('a continuation has 15 actions')
    return WINDOW_STEPS
