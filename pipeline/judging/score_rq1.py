"""Score the RQ1 runs of one game with both judges (Section 3.3, Appendix D.1, Table 13).

For every observation of the selected runs, the evaluation prompt of the game is the system message, and the user
message holds the numbered GT events and the Reasoning Log of the observation from the run's predictions.json
(pipeline/judging/judge_adapter.py; results/rq1/inputs/<run>/ for the runs of the paper).
Every output is checked by the game's validator, and only valid judgments are saved. No agent or game run is made.

Judges, both through OpenRouter (key from OPENROUTER_API_KEY; OPENROUTER_BASE_URL changes the endpoint):

Phases: `plan` writes the job list (PLAN.json), `smoke` scores one observation per model, `all` scores every
planned observation after a complete smoke. --cells / --steps restrict the plan. A rerun with the same --out keeps
the saved judgments and sends only the missing ones.

An observation with judge_skip in predictions.json (an empty Reasoning Log) is not planned and not sent. For the runs
of the paper, `plan` checks that the judgments in results/rq1/judgments/ hold every planned observation and prints per
judge the planned observations with a judgment in the manifest (saved) and without one (not_saved), and the judgments
in the manifest of observations that are not planned (saved_not_planned).

Runs are read from a manifest (default: the 400 runs of the paper, pipeline/judging/build_manifest.py). A new run is
scored with --manifest pointing at a JSON file {"cells": [{"cell_id", "game", "model", "seed", "predictions",
"gt"}]}; the evaluation prompt, scope and validator of the game are filled in from this repository. Paths may be
absolute or relative to the manifest file.

Output (--out): jobs/<run>/<judge>/<step>/result.json (judgement, request hash), PLAN.json, SMOKE_RESULTS.json,
ALL_RESULTS.json.

Example:
  python pipeline/judging/score_rq1.py --game ar25 --out work/ar25 --phase smoke
"""

from pathlib import Path
import argparse, concurrent.futures as cf, fcntl, hashlib, json, os, re, sys, threading
from openai import OpenAI

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_adapter as J
from build_manifest import build as build_manifest, game_prompts
from openrouter_stream import completion as stream_completion

def read(p):
    return json.loads(Path(p).read_text())


def digest(b):
    return hashlib.sha256(b).hexdigest()


def encoded(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True).encode()


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{threading.get_ident()}.tmp')
    tmp.write_bytes(encoded(x))
    os.replace(tmp, p)


def parse_response(raw):
    text = raw['choices'][0]['message'].get('content') or ''
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    return json.loads(text)


def ar25_evaluated_ids(gt):
    """AR25: IDs of the GT lines of the evaluated mechanics, identified by the kind and target of the line.

    General rule (ROW COMPLETENESS of the evaluation prompts): the events of a judgment cover exactly the evaluated
    GT lines, one event per line and no other line."""
    result = set()
    for i, line in enumerate(gt, 1):
        parts = re.findall(r'\[([^\]]*)\]', line)
        if len(parts) < 2:
            continue
        kind, target = parts[:2]
        if (
            (kind == 'move' and target in {'piece', 'mirror_axis'})
            or (kind in {'appear', 'disappear'} and target == 'piece' and '(reflection)' in line)
            or (kind == 'bright' and target in {'piece', 'mirror_axis'})
            or (kind == 'change' and target == 'steps')
        ):
            result.add(i)
    return result


def check(game, cell, rec, pred, judge):
    errors = J.validate(cell, rec, pred, judge=judge)
    if game == 'ar25' and isinstance(rec, dict):
        ids = {e.get('gt_event_id') for e in rec.get('events') or [] if isinstance(e, dict)}
        if ids != ar25_evaluated_ids(pred['actual_action_log']):
            errors = list(errors) + ['events differ from the evaluated GT lines']
    return errors


def request_body(judge, messages, stream=False):
    """Request of one judge call (Table 13)."""
    sol = judge == 'sol'
    effort = 'xhigh' if sol else 'high'
    payload = dict(
        model='openai/gpt-5.6-sol' if sol else 'z-ai/glm-5.2',
        messages=messages,
        seed=0,
        response_format={'type': 'json_object'},
        reasoning={'effort': effort},
        provider={'order': ['openai' if sol else 'z-ai'], 'allow_fallbacks': False},
    )
    limit = os.environ.get(f'JUDGE_{judge.upper()}_MAX_TOKENS')
    if limit:
        if int(limit) <= 0:
            raise ValueError('Judge output token limit must be positive')
        payload['max_tokens'] = int(limit)
    if sol:
        payload['provider']['require_parameters'] = True
    if not sol:
        payload['temperature'] = 0
    if stream:
        payload['stream'] = True
    return payload


def send(client, payload):
    if payload.get('stream'):
        return stream_completion(client, payload)
    extra = {k: payload[k] for k in ['reasoning', 'provider']}
    core = {k: v for k, v in payload.items() if k not in extra}
    return client.chat.completions.create(**core, extra_body=extra).model_dump()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--game', required=True)
    ap.add_argument(
        '--prompt',
        type=Path,
        help='evaluation prompt (default: the prompt of the game in pipeline/prompts/judge/rq1_prompts.csv)',
    )
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--phase', choices=['plan', 'smoke', 'all'], default='plan')
    ap.add_argument('--workers', type=int, default=24, help='parallel requests')
    ap.add_argument('--stream', action='store_true', help='receive each response as a stream (same request settings)')
    ap.add_argument(
        '--manifest', type=Path, help='scoring manifest (default: built from this repository, see build_manifest.py)'
    )
    ap.add_argument('--cells', help='comma-separated run ids to include (default: all runs of the game)')
    ap.add_argument('--steps', help='comma-separated step numbers to include (default: all)')
    args = ap.parse_args()
    W = args.out.resolve()
    W.mkdir(parents=True, exist_ok=True)
    lock = (W / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = read(args.manifest) if args.manifest else build_manifest()
    base = args.manifest.resolve().parent if args.manifest else R

    def path_of(v):
        p = Path(v)
        if p.is_absolute():
            return p
        return base / p if (base / p).exists() else R / p

    config = read(R / 'pipeline/judging/game_config.json')
    prompts = game_prompts(R)
    cells = [
        x
        for x in manifest['cells']
        if x['game'] == args.game and (not args.cells or x['cell_id'] in args.cells.split(','))
    ]
    for x in cells:  # game-level settings of a run given without them (a new run)
        x.setdefault('prompt', prompts[x['game']])
        for k in ('scope_variant', 'declared', 'mapping', 'validator'):
            if k not in x and config[x['game']].get(k) is not None:
                x[k] = config[x['game']][k]
    only_steps = {int(s) for s in args.steps.split(',')} if args.steps else None
    assert cells, 'no matching cells'
    prompt = (args.prompt or path_of(cells[0]['prompt'])).read_text()
    ph = digest(prompt.encode())
    jobs = []
    smoke = []
    counts = {k: {'glm': 0, 'sol': 0} for k in ('saved', 'not_saved', 'saved_not_planned')}

    def n_selected(steps):
        return len(steps if only_steps is None else steps & only_steps)

    for row in cells:
        cell = dict(row)
        for k in ['predictions', 'gt', 'prompt', 'mapping', 'validator']:
            if cell.get(k):
                p = path_of(cell[k])
                if cell.get(k + '_sha256'):
                    assert digest(p.read_bytes()) == cell[k + '_sha256'], (row['cell_id'], k)
                cell[k] = str(p)
        items = J.prepare_steps(cell)
        expected_steps = {int(x['pred']['step']) for x in items}
        run_steps = {int(p['step']) for p in read(cell['predictions'])}
        for judge in ['glm', 'sol']:  # runs of this repository: the saved judgments hold every planned observation
            if row.get(judge):
                saved_steps = {int(x['step']) for x in read(path_of(row[judge]))['steps']}
                assert expected_steps <= saved_steps <= run_steps, (row['cell_id'], judge)
                counts['saved'][judge] += n_selected(expected_steps)
                counts['saved_not_planned'][judge] += n_selected(saved_steps - expected_steps)
            else:
                counts['not_saved'][judge] += n_selected(expected_steps)
        if only_steps is not None:
            items = [x for x in items if int(x['pred']['step']) in only_steps]
        pick = next((x for x in items if x['pred']['actual_action_log']), items[0]) if items else None
        if pick and row['model'] not in {x[0] for x in smoke}:
            smoke.append((row['model'], row['cell_id'], int(pick['pred']['step'])))
        for item in items:
            for judge in ['glm', 'sol']:
                messages = [dict(role='system', content=prompt), dict(role='user', content=item['user'])]
                schema = J.schema_for_step(cell, item['pred']) if judge == 'sol' else None
                if schema:
                    messages[-1]['content'] += (
                        '\nReturn the evaluated JSON instance matching this schema:\n' + json.dumps(schema)
                    )
                identity = digest(encoded(dict(messages=messages, judge=judge, seed=0)))
                meta = dict(
                    cell=row['cell_id'],
                    model=row['model'],
                    seed=row.get('seed'),
                    step=int(item['pred']['step']),
                    judge=judge,
                    input_sha256=identity,
                    prompt_sha256=ph,
                    predictions_sha256=row.get('predictions_sha256') or digest(Path(cell['predictions']).read_bytes()),
                    gt_sha256=row.get('gt_sha256') or digest(Path(cell['gt']).read_bytes()),
                )
                jobs.append((meta, messages, cell, item['pred']))
    smoke_keys = {(cell, step) for _, cell, step in smoke}
    plan = dict(
        game=args.game,
        cells=[x['cell_id'] for x in cells],
        prompt_sha256=ph,
        judgments=len(jobs),
        observations=len(jobs) // 2,
        smoke=[x[0] for x in jobs if (x[0]['cell'], x[0]['step']) in smoke_keys],
        jobs=[x[0] for x in jobs],
    )
    if (W / 'PLAN.json').exists():
        assert read(W / 'PLAN.json') == plan, 'the plan differs from PLAN.json (use a new --out)'
    else:
        write(W / 'PLAN.json', plan)
    if args.phase == 'plan':
        print(json.dumps(dict({k: v for k, v in plan.items() if k not in ['jobs', 'smoke']}, **counts)))
        return
    if args.phase == 'smoke':
        jobs = [x for x in jobs if (x[0]['cell'], x[0]['step']) in smoke_keys]
    else:
        pilot = read(W / 'SMOKE_RESULTS.json') if (W / 'SMOKE_RESULTS.json').exists() else []
        assert pilot and all(x['status'] == 'valid' for x in pilot), 'run a complete smoke first'
    if not os.environ.get('OPENROUTER_API_KEY'):
        sys.exit('OPENROUTER_API_KEY is not set')
    client = OpenAI(
        api_key=os.environ['OPENROUTER_API_KEY'],
        base_url=os.environ.get('OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1'),
        timeout=900,
    )

    def work(job):
        meta, messages, cell, pred = job
        d = W / 'jobs' / meta['cell'] / meta['judge'] / f"{meta['step']:03d}"
        if (d / 'result.json').exists():
            saved = read(d / 'result.json')
            assert saved['input_sha256'] == meta['input_sha256']
            assert not check(args.game, cell, saved['judgement'], pred, meta['judge'])
            return dict(meta, status='valid')
        payload = request_body(meta['judge'], messages, args.stream)
        try:
            raw = send(client, payload)
        except Exception as exc:
            return dict(meta, status='request_failed', error=type(exc).__name__)
        try:
            rec = parse_response(raw)
            errors = check(args.game, cell, rec, pred, meta['judge'])
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            errors = [f'output is not a JSON object ({type(exc).__name__})']
        if errors:
            return dict(meta, status='invalid_output', errors=[str(e)[:200] for e in errors[:5]])
        write(
            d / 'result.json',
            dict(
                meta, status='VALID', judgement=rec, model_id=payload['model'], request_sha256=digest(encoded(payload))
            ),
        )
        return dict(meta, status='valid')

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, j): j for j in jobs}
        for future in cf.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(dict(futures[future][0], status=type(exc).__name__))
    write(W / (args.phase.upper() + '_RESULTS.json'), results)
    print(json.dumps(dict(phase=args.phase, planned=len(jobs), valid=sum(x.get('status') == 'valid' for x in results))))
    if not all(x.get('status') == 'valid' for x in results):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
