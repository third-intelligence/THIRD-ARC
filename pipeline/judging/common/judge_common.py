"""Codebook mapping of GT lines and the structural check of a judge output, for games with a codebook mapping."""
from __future__ import annotations
import csv, re
from pathlib import Path
CLASSES = {'linked', 'unsupported', 'out_of_scope', 'indeterminate'}
GT_RE = re.compile('^\\[([^]]+)\\]:\\[([^]]+)\\]:\\[([^]]*)\\]:')

def param_ok(rule: str, details: str) -> bool:
    if rule == 'ANY':
        return True
    if rule == 'HAS_EDGES':
        return 'edges(' in details
    if rule == 'NO_EDGES':
        return 'edges(' not in details
    if rule.startswith('SNAME='):
        m = re.search('(?:^|;)sname\\(([^)]+)\\)', details)
        return bool(m and m.group(1) == rule.split('=', 1)[1])
    raise ValueError(f'unsupported param_rule {rule}')

def load_mapping(path: Path, variant: str):
    rows = list(csv.DictReader(path.open(), delimiter='\t'))
    needed = {f'canonical_{variant}', f'status_{variant}', f'scope_{variant}'}
    if not rows or not needed <= set(rows[0]):
        raise ValueError(f'mapping missing columns {sorted(needed)}')
    return rows

def resolve_gt(gt: list, rows: list, variant: str) -> tuple[list[dict], list[dict]]:
    """Map each GT line to its mechanic. Returns (evaluated rows, all rows)."""
    evaluated = []
    audit = []
    for gid, line in enumerate(gt, 1):
        if not isinstance(line, str):
            raise ValueError(f'gt_event_id {gid}: GT line not string')
        m = GT_RE.match(line)
        if not m:
            raise ValueError(f'gt_event_id {gid}: malformed GT line')
        verb, target, details = m.groups()
        hits = [r for r in rows if r['verb'] == verb and r['raw_target'] == target and param_ok(r['param_rule'], details)]
        if len(hits) != 1:
            raise ValueError(f'gt_event_id {gid}: mapping matches={len(hits)} verb={verb} target={target}')
        r = hits[0]
        status = r[f'status_{variant}']
        scope = r[f'scope_{variant}']
        category = r[f'canonical_{variant}']
        inst = []
        for key in ('sname', 'position', 'level'):
            z = re.search(f'(?:^|;){key}\\(([^)]+)\\)', details)
            if z:
                inst.append(f'{key}={z.group(1)}')
        rec = {'gt_event_id': gid, 'category': category, 'source_category': r['source_category'], 'raw_target': target, 'instance': ';'.join(inst) or target, 'scope': scope, 'status': status, 'mapping_source_order': int(r['source_order'])}
        audit.append(rec)
        if status == 'active' and scope in {'MAIN', 'AUX', 'HUD'}:
            evaluated.append(rec)
    return (evaluated, audit)

def validate_step(parsed: dict, expected: list[dict], declared: list[str]) -> list[str]:
    """Errors of one judge output (empty list if valid): event IDs and mechanics, label values, null conditions, claims."""
    errs = []
    evs = parsed.get('events')
    if not isinstance(evs, list):
        errs.append('events not list')
        evs = []
    exp_ids = [x['gt_event_id'] for x in expected]
    ids = []
    for i, ev in enumerate(evs):
        if not isinstance(ev, dict):
            errs.append(f'event[{i}] not object')
            continue
        gid = ev.get('gt_event_id')
        ids.append(gid)
        if i < len(expected) and gid == expected[i]['gt_event_id']:
            if ev.get('gimmick') != expected[i]['category']:
                errs.append(f'event {gid} gimmick mismatch')
        if ev.get('gimmick') not in declared:
            errs.append(f'event {gid} gimmick enum')
        for k in ('reported', 'entity', 'content', 'hedge'):
            if k not in ev:
                errs.append(f'event {gid} missing required label {k}')
        r = ev.get('reported')
        if type(r) is not int or r not in (0, 1):
            errs.append(f'event {gid} reported type/value')
        for k in ('entity', 'content', 'hedge'):
            v = ev.get(k)
            if r == 0 and v is not None:
                errs.append(f'event {gid} {k} must be null')
            if r == 1 and (type(v) is not int or v not in (0, 1)):
                errs.append(f'event {gid} {k} type/value')
        evidence = ev.get('evidence')
        if r == 0 and evidence is not None:
            errs.append(f'event {gid} evidence must be null')
        if r == 1 and (not isinstance(evidence, str)):
            errs.append(f'event {gid} evidence type')
    if len(evs) != len(expected):
        errs.append(f'events count={len(evs)} expected={len(expected)}')
    if ids != exp_ids:
        errs.append(f'event order/coverage actual={ids} expected={exp_ids}')
    if len(ids) != len(set(map(str, ids))):
        errs.append('duplicate gt_event_id')
    claims = parsed.get('claims')
    if not isinstance(claims, list):
        errs.append('claims not list')
        claims = []
    for i, q in enumerate(claims):
        if not isinstance(q, dict):
            errs.append(f'claim[{i}] not object')
            continue
        cls = q.get('classification')
        gid = q.get('gt_event_id')
        gimmick = q.get('gimmick')
        if cls not in CLASSES:
            errs.append(f'claim[{i}] classification')
        if not isinstance(q.get('claim'), str):
            errs.append(f'claim[{i}] claim type')
        if cls == 'linked':
            if gid not in exp_ids:
                errs.append(f'claim[{i}] linked gt_event_id')
            if gimmick not in declared:
                errs.append(f'claim[{i}] linked gimmick')
            elif gid in exp_ids and gimmick != expected[exp_ids.index(gid)]['category']:
                errs.append(f'claim[{i}] linked category mismatch')
        elif gid is not None:
            errs.append(f'claim[{i}] non-linked gt_event_id must be null')
        if gimmick is not None and gimmick not in declared:
            errs.append(f'claim[{i}] gimmick enum')
    if type(parsed.get('generic_report')) is not bool:
        errs.append('generic_report type')
    if parsed.get('generic_report') is True and claims:
        errs.append('generic_report exclusive with claims')
    gm = parsed.get('gimmicks_mentioned')
    if not isinstance(gm, list) or any((not isinstance(x, str) or x not in declared for x in (gm if isinstance(gm, list) else []))):
        errs.append('gimmicks_mentioned type/enum')
    return errs
