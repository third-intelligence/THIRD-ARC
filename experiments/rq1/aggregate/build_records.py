"""Flatten the RQ1 judgments into analysis tables restricted to the RQ1 evaluation scope.

Standard library only; no model calls. Reads the judgments in results/rq1/judgments/ and
../scope/, writes work/rq1/aggregate/derived/ (or --out).
With --own-runs, --judgments may hold any set of runs (for example your own runs, written by
pipeline/judging/collect_judgments.py) instead of the 800 judgment files of the paper.

Outputs (one row per judge unless stated otherwise):
  events.csv           GT events in scope with reported/entity/content/hedge and derived variables
  claims.csv           change claims in scope with their classification
  steps.csv            scored observation steps with per-step summaries
  event_agreement.csv  events matched across the two judges (same run, step, GT event ID and GT text)
  counts.json          row counts and SHA-256 of every judgment file read
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'experiments'))
from claim_linking import reconcile_claims
ap = argparse.ArgumentParser()
ap.add_argument('--judgments', type=Path, default=REPO / 'results/rq1/judgments')
ap.add_argument('--scope', type=Path, default=HERE.parent / 'scope')
ap.add_argument('--out', type=Path, default=REPO / 'work/rq1/aggregate/derived')
ap.add_argument('--own-runs', action='store_true',
                help='aggregate the runs listed in the judgments_manifest.csv of --judgments, whatever their number')
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

# Scope: drop judge labels of codebook mechanics outside the RQ1 scope and pairs not aggregated.
codebook = {(r['game'], r['mechanic']): int(r['rq1_scope']) for r in csv.DictReader((args.scope / 'codebook_mechanics.csv').open())}
pairs = {(r['game'], r['mechanic']): r for r in csv.DictReader((args.scope / 'rq1_scope_pairs.csv').open())}
assert len(pairs) == 99


def in_scope(game, mech):
    key = (game, mech)
    if key in pairs:
        return pairs[key]['rq1_aggregated'] == '1'
    return codebook.get(key, 1) == 1  # labels outside the codebook (e.g. empty, out-of-scope) are kept


def routine(game, mech):
    p = pairs.get((game, mech))
    return int(bool(p) and p['resource_counter_display'] == '1')


LEVEL = re.compile(r'level\((\d+)\)')
manifest = list(csv.DictReader((args.judgments / 'judgments_manifest.csv').open()))
assert args.own_runs or len(manifest) == 800, 'expected the 800 judgment files of the paper (use --own-runs)'

ev_rows, cl_rows, st_rows = [], [], []
gt_text = {}
file_sha = {}
dropped = Counter()
for m in manifest:
    path = args.judgments / m['path']
    raw = path.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    assert h == m['sha256'], path
    file_sha[m['path']] = h
    obj = json.loads(raw)
    judge, cell, game, model, seed = m['judge'], m['cell_id'], m['game'], m['model'], int(m['seed'])
    base = dict(judge=judge, cell=cell, game=game, model=model, seed=seed)
    steps = sorted(obj['steps'], key=lambda s: int(s['step']))
    mentioned_before = set()
    occurrence = Counter()
    for s in steps:
        step = int(s['step'])
        gt = s.get('gt') or []
        events = [e for e in s.get('events', []) if in_scope(game, e.get('gimmick'))]
        claims = [c for c in s.get('claims', []) if in_scope(game, c.get('gimmick'))]
        claims = reconcile_claims(events, claims)
        dropped['events'] += len(s.get('events', [])) - len(events)
        dropped['claims'] += len(s.get('claims', [])) - len(claims)
        for e in sorted(events, key=lambda e: int(e['gt_event_id'])):
            g = e['gimmick']
            eid = int(e['gt_event_id'])
            text = gt[eid - 1] if 0 < eid <= len(gt) else ''
            lv = LEVEL.search(text)
            occurrence[g] += 1
            rep, ent, con, hed = e.get('reported'), e.get('entity'), e.get('content'), e.get('hedge')
            full = int(rep == 1 and ent == 1 and con == 1)
            ev_rows.append(dict(base, step=step, gt_event_id=eid, gimmick=g, reported=rep,
                                entity='' if ent is None else ent, content='' if con is None else con,
                                hedge='' if hed is None else hed, full=full, unreported=int(rep == 0),
                                prior=int(g in mentioned_before), occurrence=occurrence[g], routine=routine(game, g),
                                level=int(lv.group(1)) if lv else '',
                                gt_sha=hashlib.sha256(text.encode()).hexdigest()[:16]))
        reported = [e for e in events if e.get('reported') == 1]
        hedge_known = any(e.get('hedge') in (0, 1) for e in reported)
        has_hedge = any(e.get('hedge') == 1 for e in reported)
        unsupported = sorted({c.get('gimmick') or '' for c in claims if c.get('classification') == 'unsupported'})
        for i, c in enumerate(claims, 1):
            cl_rows.append(dict(base, step=step, claim_index=i, classification=c.get('classification'),
                                gimmick=c.get('gimmick') or '', gt_event_id='' if c.get('gt_event_id') is None else c.get('gt_event_id'),
                                step_hedge_known=hedge_known, step_has_hedge=has_hedge))
        st_rows.append(dict(base, step=step, n_events=len(events), n_claims=len(claims),
                            unsupported=bool(unsupported), hedge_known=hedge_known, has_hedge=has_hedge,
                            event_gimmicks=json.dumps(sorted({e['gimmick'] for e in events})),
                            unsupported_gimmicks=json.dumps(unsupported)))
        mentioned_before |= set(s.get('gimmicks_mentioned') or [])


def write(name, rows):
    if not rows:
        raise SystemExit(f'{name}: no rows (score every run with both judges)')
    tmp = args.out / (name + '.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    dst = args.out / name
    if dst.exists():
        dst.unlink()
    tmp.rename(dst)


write('events.csv', ev_rows)
write('claims.csv', cl_rows)
write('steps.csv', st_rows)

# Cross-judge matching: same run, step, GT event ID and identical GT text.
by = {j: {(r['cell'], r['step'], r['gt_event_id']): r for r in ev_rows if r['judge'] == j} for j in ['sol', 'glm']}
agree = []
text_mismatch = 0
for k, s in by['sol'].items():
    g = by['glm'].get(k)
    if g is None:
        continue
    if s['gt_sha'] != g['gt_sha']:
        text_mismatch += 1
        continue
    agree.append(dict(cell=k[0], game=s['game'], model=s['model'], seed=s['seed'], step=k[1], gt_event_id=k[2],
                      sol_gimmick=s['gimmick'], glm_gimmick=g['gimmick'],
                      sol_reported=s['reported'], sol_entity=s['entity'], sol_content=s['content'], sol_full=s['full'],
                      glm_reported=g['reported'], glm_entity=g['entity'], glm_content=g['content'], glm_full=g['full']))
write('event_agreement.csv', agree)
counts = dict(
    events={j: sum(r['judge'] == j for r in ev_rows) for j in ['sol', 'glm']},
    claims={j: sum(r['judge'] == j for r in cl_rows) for j in ['sol', 'glm']},
    steps={j: sum(r['judge'] == j for r in st_rows) for j in ['sol', 'glm']},
    runs={j: len({r['cell'] for r in st_rows if r['judge'] == j}) for j in ['sol', 'glm']},
    matched_events=len(agree), gt_text_mismatch=text_mismatch,
    sol_only=len(set(by['sol']) - set(by['glm'])), glm_only=len(set(by['glm']) - set(by['sol'])),
    dropped_outside_scope=dict(dropped), judgment_files=len(file_sha),
    judgment_files_sha256=hashlib.sha256(json.dumps(file_sha, sort_keys=True).encode()).hexdigest(),
)
(args.out / 'counts.json').write_text(json.dumps(counts, indent=2) + '\n')
print(json.dumps(counts, indent=2))
