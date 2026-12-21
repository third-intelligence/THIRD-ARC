#!/usr/bin/env python3
"""Score the first resumed report of the RQ2 runs with both judges (Section 4.3, Appendix I.2, Table 13).

The first report generated after resuming from the checkpoint is scored against the GT events of the checkpoint
observation with the evaluation prompt of the game as the system message. pipeline/judging/judge_adapter.py builds the user
message (the numbered GT events and the report) as for an RQ1 observation and checks the judge output, and
pipeline/judging/game_config.json gives the codebook mapping or validator of each game. For Sol on the ten games with a codebook
mapping, the JSON schema of the output (judge_adapter.schema_for_step) is appended to the user message after the
instruction in SCHEMA_NOTE. A judgment is accepted only if it passes the check and contains the target GT event of the
condition.

Inputs (paths relative to the repository root):
  results/rq2/judgments/first_resumed_reports.csv first resumed report and checkpoint GT events of each run (--reports
                                           gives another file with the same columns: model, game, arm, replicate,
                                           run_key, step, first_resumed_report, gt_events_json; for a continuation
                                           of experiments/rq2/continuation/campaign.py, the first line of its steps.jsonl gives
                                           step and report, and the GT events of the resumed observation are the
                                           action_log of row step-1 of results/rq1/inputs/<source_cell>/gt.jsonl)
  experiments/rq2/continuation/checkpoints.csv         RQ1 run and observation each condition resumes from
  experiments/rq2/selection/selected_conditions.csv    target mechanic and GT event ID of each condition
  results/rq1/inputs/<run>/predictions.json       GT events of the checkpoint observation (cross-check)
  pipeline/judging/game_config.json                 mapping / validator of each game
  pipeline/prompts/judge/rq1_prompts.csv            evaluation prompt of each game

Judges (Table 13), both through OpenRouter; the key is read from OPENROUTER_API_KEY, OPENROUTER_BASE_URL changes
the endpoint. Responses are received as a stream.

Phases: `plan` writes the job list (PLAN.json), `smoke` scores the first planned run of each model with both judges,
`all` scores every planned run after a complete smoke. --models/--games/--arms/--runs/--judges restrict the plan.
A rerun with the same --out keeps the saved judgments and sends only the missing ones.

Output (--out):
  jobs/<run_key>/<judge>/result.json   judgement (the judge output) and request hash
  judgments/                           run_judgments.csv and raw/<model>/<game>/<arm>/rNN.<judge>.json, the layout
                                       of results/rq2/judgments/ (experiments/rq2/judging/tables.py turns it into Table 2 and Tables 54-60).
                                       A raw file holds step, judge and the judgement with the fields in
                                       JUDGEMENT_FIELDS (events, claims, generic_report, gimmicks_mentioned);
                                       the constants that the Sol schema repeats (step, n_gt, n_mapped, gt,
                                       expected_mapping, mapping_audit) are not written.

Example:
  python experiments/rq2/judging/score_rq2.py --out work/rq2_judging --phase plan
  python experiments/rq2/judging/score_rq2.py --out work/rq2_judging --phase smoke
  python experiments/rq2/judging/score_rq2.py --out work/rq2_judging --phase all
"""
from pathlib import Path
import argparse
import concurrent.futures as cf
import csv
import fcntl
import hashlib
import json
import os
import sys
import threading

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'pipeline/judging'))
import judge_adapter as J  # noqa: E402
from build_manifest import game_prompts  # noqa: E402
from openrouter_stream import completion as stream_completion  # noqa: E402

JUDGES = ('Sol', 'GLM')
MODEL_ID = {'Sol': 'openai/gpt-5.6-sol', 'GLM': 'z-ai/glm-5.2'}
EFFORT = {'Sol': 'xhigh', 'GLM': 'high'}
SCHEMA_NOTE = ('\n\nReturn the evaluated JSON INSTANCE, not this schema. Retain all metadata constants. '
               'Do not copy schema declaration keys ($schema/type/properties/required) into the result. '
               'Exact output schema:\n')
# fields of a judgement in judgments/raw/ (the files in results/rq2/judgments/raw/ hold the same fields in this order)
JUDGEMENT_FIELDS = ('events', 'claims', 'generic_report', 'gimmicks_mentioned')
EVENT_FIELDS = ('gt_event_id', 'gimmick', 'reported', 'entity', 'content', 'hedge', 'evidence')
CLAIM_FIELDS = ('claim', 'gimmick', 'classification', 'gt_event_id')


# ------------------------------------------------------------------ small helpers
def digest(b):
    return hashlib.sha256(b).hexdigest()


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def read_json(p):
    return json.loads(Path(p).read_bytes())


def write_json(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_bytes(json.dumps(x, ensure_ascii=False, indent=1).encode())
    os.replace(tmp, p)


def rows(rel):
    with open(ROOT / rel, newline='') as f:   # an absolute path is used as it is
        return list(csv.DictReader(f))


def parse_response(raw):
    text = (raw['choices'][0]['message'].get('content') or '').strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    return json.loads(text)


# ------------------------------------------------------------------ inputs
def prompt_files(overrides):
    """game -> path of the evaluation prompt of the game (pipeline/judging/build_manifest.py), with --prompt overrides."""
    out = {game: ROOT / rel for game, rel in game_prompts(ROOT).items()}
    for item in overrides or []:
        game, path = item.split('=', 1)
        p = Path(path)
        out[game] = p if p.is_absolute() else (ROOT / p)
    return out


def game_cells():
    """game -> judge_adapter cell fields (mapping / validator), from pipeline/judging/game_config.json."""
    config = json.loads((ROOT / 'pipeline/judging/game_config.json').read_text())
    cells = {}
    for game, g in config.items():
        cell = dict(scope_variant=g['scope_variant'], declared=g['declared'])
        for k in ('mapping', 'validator'):
            if g.get(k):
                cell[k] = str(ROOT / g[k])
        cells[game] = cell
    return cells


def plan_runs(args):
    """One entry per run: first resumed report, checkpoint GT events, target GT event."""
    checkpoints = {(r['model'], r['game']): r for r in rows('experiments/rq2/continuation/checkpoints.csv')}
    selected = {(r['model'], r['game']): r for r in rows('experiments/rq2/selection/selected_conditions.csv')}
    pick = lambda value: set(value.split(',')) if value else None  # noqa: E731
    models, games, arms, runs = pick(args.models), pick(args.games), pick(args.arms), pick(args.runs)
    out = []
    for r in rows(args.reports or 'results/rq2/judgments/first_resumed_reports.csv'):
        if (models and r['model'] not in models) or (games and r['game'] not in games) or \
           (arms and r['arm'] not in arms) or (runs and r['run_key'] not in runs):
            continue
        cp, sel = checkpoints[(r['model'], r['game'])], selected[(r['model'], r['game'])]
        step = int(r['step'])
        assert step == int(cp['step']) == int(sel['step']) and cp['source_run'] == sel['source_run'], r['run_key']
        gt = json.loads(r['gt_events_json'])
        rq1 = ROOT / 'results/rq1/inputs' / cp['source_cell'] / 'predictions.json'
        if rq1.exists():  # the checkpoint GT must be the GT of the same RQ1 observation
            same = [p for p in json.loads(rq1.read_text()) if p.get('step') == step]
            assert len(same) == 1 and same[0]['actual_action_log'] == gt, ('checkpoint GT differs from RQ1 input', r['run_key'])
        out.append(dict(run_key=r['run_key'], model=r['model'], game=r['game'], arm=r['arm'],
                        replicate=int(r['replicate']), source_run_id=r.get('source_run_id'),
                        seed=int(cp['source_run']), step=step,
                        source_cell=cp['source_cell'], report=r['first_resumed_report'], gt=gt,
                        target_gt_event_id=int(sel['gt_event_id']), target_mechanic=sel['mechanic']))
    assert out, 'no matching runs'
    return out


def judge_input(run, cell, prompt_path, workdir):
    """Build the judge messages exactly as for an RQ1 observation (pipeline/judging/judge_adapter.py)."""
    pred = {'step': run['step'], 'actual_action_log': run['gt'], 'raw_response': run['report'],
            'predicted_action_log': run['report']}
    folder = workdir / 'inputs' / run['run_key']
    pp = folder / 'predictions.json'
    data = json.dumps([pred], ensure_ascii=False).encode()
    if not pp.exists() or pp.read_bytes() != data:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f'.{os.getpid()}.{threading.get_ident()}.tmp'
        tmp.write_bytes(data)
        os.replace(tmp, pp)
    cell = dict(cell, predictions=str(pp))
    items = J.prepare_steps(cell)
    assert len(items) == 1, run['run_key']
    return cell, pred, prompt_path.read_text(), items[0]['user']


def payload(judge, system, user, schema):
    """Request body of one judge call (Table 13)."""
    messages = [dict(role='system', content=system), dict(role='user', content=user)]
    if judge == 'Sol' and schema:
        messages[-1]['content'] += SCHEMA_NOTE + json.dumps(schema, ensure_ascii=False)
    body = dict(model=MODEL_ID[judge])
    if judge == 'GLM':
        body['temperature'] = 0.0
    body.update(seed=0, response_format={'type': 'json_object'},
                messages=messages, reasoning={'effort': EFFORT[judge]},
                provider={'order': ['openai' if judge == 'Sol' else 'z-ai'], 'allow_fallbacks': False})
    limit = os.environ.get(f'JUDGE_{judge.upper()}_MAX_TOKENS')
    if limit:
        if int(limit) <= 0:
            raise ValueError('Judge output token limit must be positive')
        body['max_tokens'] = int(limit)
    if judge == 'Sol':
        body['provider']['require_parameters'] = True
    body['stream'] = True
    return body


def check(judge, rec, cell, pred, target_id):
    """Errors of one judge output (empty list if valid): validator of the game and presence of the target GT event."""
    errors = J.validate(cell, rec, pred, judge=judge.lower())
    if isinstance(rec, dict) and target_id not in {e.get('gt_event_id') for e in rec.get('events', []) if isinstance(e, dict)}:
        errors = list(errors) + ['target GT event missing']
    return errors


def build_jobs(args, workdir):
    prompts, cells = prompt_files(args.prompt), game_cells()
    run_ids = {r['run_key']: r['run_id'] for r in rows('results/rq2/aggregate/inputs/rq2_runs.csv')}
    jobs = []
    for run in plan_runs(args):
        prompt_path = prompts[run['game']]
        cell, pred, system, user = judge_input(run, cells[run['game']], prompt_path, workdir)
        schema = J.schema_for_step(cell, pred)
        for judge in args.judges.split(','):
            first = payload(judge, system, user, schema)
            meta = dict(run_key=run['run_key'], model=run['model'], game=run['game'], arm=run['arm'],
                        replicate=run['replicate'], source_run_id=run.get('source_run_id') or run_ids.get(run['run_key'], ''),
                        seed=run['seed'], step=run['step'], judge=judge,
                        target_gt_event_id=run['target_gt_event_id'], target_mechanic=run['target_mechanic'],
                        prompt_file=str(prompt_path.relative_to(ROOT)) if prompt_path.is_relative_to(ROOT) else str(prompt_path),
                        prompt_sha256=digest(system.encode()),
                        input_sha256=digest(canonical(dict(judge=judge, messages=first['messages'], seed=0)).encode()))
            jobs.append(dict(meta=meta, system=system, user=user, schema=schema, cell=cell, pred=pred))
    return jobs


# ------------------------------------------------------------------ scoring
class Scorer:
    def __init__(self, workdir):
        from openai import OpenAI
        self.w = workdir
        self.client = OpenAI(api_key=os.environ['OPENROUTER_API_KEY'],
                             base_url=os.environ.get('OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1'),
                             timeout=900)

    def run(self, job):
        meta, cell, pred = job['meta'], job['cell'], job['pred']
        result = self.w / 'jobs' / meta['run_key'] / meta['judge'] / 'result.json'
        if result.exists():
            saved = read_json(result)
            assert saved['input_sha256'] == meta['input_sha256'], 'saved result was made from a different input'
            errors = check(meta['judge'], saved['judgement'], cell, pred, meta['target_gt_event_id'])
            assert not errors, errors
            return dict(meta, status='valid')
        body = payload(meta['judge'], job['system'], job['user'], job['schema'])
        try:
            raw = stream_completion(self.client, body)
        except Exception as exc:
            return dict(meta, status='request_failed', error=type(exc).__name__)
        try:
            rec = parse_response(raw)
            errors = check(meta['judge'], rec, cell, pred, meta['target_gt_event_id'])
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            errors = [f'output is not a JSON object ({type(exc).__name__})']
        if errors:
            return dict(meta, status='invalid_output', errors=[str(e)[:200] for e in errors[:5]])
        write_json(result, dict(meta, status='VALID', judgement=rec, model_id=body['model'],
                                request_sha256=digest(canonical(body).encode())))
        return dict(meta, status='valid')


def saved_judgement(rec):
    """The judgement as written to judgments/raw/: the fields in JUDGEMENT_FIELDS in this order, events and claims
    with the fields of the Sol schema."""
    out = {k: rec[k] for k in JUDGEMENT_FIELDS if k in rec}
    out['events'] = [{k: e[k] for k in EVENT_FIELDS if k in e} for e in rec['events']]
    out['claims'] = [{k: c[k] for k in CLAIM_FIELDS if k in c} for c in rec['claims']]
    return out


def export(workdir, jobs):
    """Write judgments/ in the layout of results/rq2/judgments/ for every run with both judges valid."""
    out = workdir / 'judgments'
    by_run = {}
    for job in jobs:
        m = job['meta']
        by_run.setdefault(m['run_key'], dict(m))
    lines = []
    for run_key, m in by_run.items():  # order of first_resumed_reports.csv
        row = dict(model=m['model'], game=m['game'], arm=m['arm'], replicate=m['replicate'], run_key=run_key,
                   source_run_id=m['source_run_id'], seed=m['seed'], step=m['step'])
        for judge in JUDGES:
            result = workdir / 'jobs' / run_key / judge / 'result.json'
            if not result.exists():
                break
            r = read_json(result)
            rel = f"raw/{m['model']}/{m['game']}/{m['arm']}/r{m['replicate']:02d}.{judge}.json"
            body = json.dumps(dict(step=m['step'], judge=judge, judgement=saved_judgement(r['judgement'])),
                              ensure_ascii=False, indent=1).encode()
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / rel).write_bytes(body)
            row[judge + '_file'], row[judge + '_sha256'] = rel, digest(body)
        else:
            lines.append(row)
    lines.sort(key=lambda r: (r['model'], r['game'], {'none': 0, 'target_only': 1, 'target_change': 2}[r['arm']], int(r['replicate'])))
    out.mkdir(parents=True, exist_ok=True)
    fields = ['model', 'game', 'arm', 'replicate', 'run_key', 'source_run_id', 'seed', 'step', 'Sol_file', 'Sol_sha256', 'GLM_file', 'GLM_sha256']
    with open(out / 'run_judgments.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(lines)
    return len(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--phase', choices=['plan', 'smoke', 'all'], default='plan')
    ap.add_argument('--workers', type=int, default=24, help='parallel requests')
    ap.add_argument('--judges', default='Sol,GLM')
    ap.add_argument('--models', help='comma-separated: qwen38max, opus5')
    ap.add_argument('--games', help='comma-separated game IDs')
    ap.add_argument('--arms', help='comma-separated: none, target_only (qwen38max only), target_change')
    ap.add_argument('--runs', help='comma-separated run keys (e.g. opus5_ar25_none_r01)')
    ap.add_argument('--prompt', action='append', metavar='GAME=PATH', help='use another prompt file for a game')
    ap.add_argument('--reports', type=Path, help='CSV of first resumed reports (default: results/rq2/judgments/first_resumed_reports.csv)')
    args = ap.parse_args()
    if args.reports:
        args.reports = args.reports.resolve()
    assert set(args.judges.split(',')) <= set(JUDGES), args.judges
    w = args.out.resolve()
    w.mkdir(parents=True, exist_ok=True)
    lock = (w / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = all_jobs = build_jobs(args, w)
    smoke_runs = {}
    for job in jobs:
        smoke_runs.setdefault(job['meta']['model'], job['meta']['run_key'])
    plan = dict(runs=len({j['meta']['run_key'] for j in jobs}), judgments=len(jobs),
                prompts={j['meta']['game']: dict(file=j['meta']['prompt_file'], sha256=j['meta']['prompt_sha256']) for j in jobs},
                smoke=sorted(smoke_runs.values()), jobs=[j['meta'] for j in jobs])
    if (w / 'PLAN.json').exists():
        assert read_json(w / 'PLAN.json') == plan, 'the plan differs from PLAN.json (use a new --out)'
    else:
        write_json(w / 'PLAN.json', plan)
    if args.phase == 'plan':
        print(json.dumps({k: v for k, v in plan.items() if k != 'jobs'}, ensure_ascii=False))
        return
    if args.phase == 'smoke':
        jobs = [j for j in jobs if j['meta']['run_key'] in plan['smoke']]
    else:
        pilot = read_json(w / 'SMOKE_RESULTS.json') if (w / 'SMOKE_RESULTS.json').exists() else []
        assert pilot and all(r['status'] == 'valid' for r in pilot), 'run a complete smoke first'
    if not os.environ.get('OPENROUTER_API_KEY'):
        sys.exit('OPENROUTER_API_KEY is not set')
    scorer = Scorer(w)
    results = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(scorer.run, j): j for j in jobs}
        for future in cf.as_completed(futures):
            try:
                r = future.result()
            except Exception as exc:
                r = dict(futures[future]['meta'], status=type(exc).__name__, error=str(exc)[:300])
            results.append(r)
    write_json(w / f'{args.phase.upper()}_RESULTS.json', results)
    n = export(w, all_jobs)
    print(json.dumps(dict(phase=args.phase, planned=len(jobs), valid=sum(r['status'] == 'valid' for r in results),
                          runs_with_both_judges=n)))
    if not all(r.get('status') == 'valid' for r in results):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
