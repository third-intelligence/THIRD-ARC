"""Structural check of a judge output for CD82 (declared mechanics, GT event IDs, label values, null conditions)."""
DECLARED = {'energy_bar', 'container_tilt', 'reservoir_recolor', 'selection_marker', 'stack_fill'}
CLASSES = {'linked', 'unsupported', 'out_of_scope', 'indeterminate'}

def validate(parsed, n_gt):
    errs = []
    evs = parsed.get('events')
    if not isinstance(evs, list):
        errs.append('events not list')
    else:
        seen_ids = set()
        for ev in evs:
            gid = ev.get('gt_event_id')
            if not isinstance(gid, int) or not 1 <= gid <= n_gt:
                errs.append(f'bad gt_event_id {gid}')
            if gid in seen_ids:
                errs.append(f'dup gt_event_id {gid}')
            seen_ids.add(gid)
            if ev.get('gimmick') not in DECLARED:
                errs.append(f"gimmick {ev.get('gimmick')}")
            for k in ('reported', 'entity', 'content', 'hedge'):
                if k not in ev:
                    errs.append(f'missing required label {k}')
            r = ev.get('reported')
            if r not in (0, 1):
                errs.append(f'reported {r}')
            for k in ('entity', 'content', 'hedge'):
                v = ev.get(k)
                if r == 0 and v is not None:
                    errs.append(f'{k} must be null when reported=0')
                if r == 1 and v not in (0, 1):
                    errs.append(f'{k} {v}')
    cls = parsed.get('claims')
    if not isinstance(cls, list):
        errs.append('claims not list')
    else:
        for q in cls:
            if q.get('classification') not in CLASSES:
                errs.append(f"classification {q.get('classification')}")
            g = q.get('gimmick')
            if g is not None and g not in DECLARED:
                errs.append(f'claim gimmick {g}')
    if not isinstance(parsed.get('generic_report'), bool):
        errs.append('generic_report not bool')
    if not isinstance(parsed.get('gimmicks_mentioned'), list):
        errs.append('gimmicks_mentioned not list')
    return errs
