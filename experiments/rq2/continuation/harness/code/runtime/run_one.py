#!/usr/bin/env python3
"""Run one RQ2 continuation.

The source RQ1 run is restored at the checkpoint observation by replaying its saved model responses through the
agent of the RQ1 harness (rq1_agent.py; no model call). The rebuilt history must equal the source run's
observation request at the checkpoint. The actions of the prefix are then sent to a local game server, whose frames
must equal the recorded ones, and the run continues for 15 new actions with new model calls. In the Target-only and Target+Change
arms (--arm target_only or --arm target_change) the intervention message is added once, to the first resumed observation request; the
arms then continue autonomously.

The request settings (model, base output limits, sampling, provider routing, reasoning effort) are the same for all
arms and are read from pipeline/harness/configs/rq1_models.json.
For Opus5, when no recognized action is obtained, ACTION5 is used and the continuation proceeds through all 15 actions.

Every model call is saved under calls/ before its response is used. When the command is run again on the same
folder, the saved calls are reused and a complete continuation is skipped. Files of the run folder:
  settings.json, protocol_binding.json  the source run, model and harness settings of the run, and the conditions
                                        it is bound to
  environment_init_check.json           the initial RESET of the game server
  prefix_check.json                     the replayed prefix and its frame checks
  steps.jsonl                           one record per new action
  actor_io.jsonl                        the model calls whose responses were used (one per step and call kind):
                                        model, messages and response format of each request, and the response
  recording.jsonl                       the frames of the continuation
  sessions/                             game-server session records (the game event lines of each action)
  done.json                             written when the continuation is complete
In logs/rq2/, each continuation is one archive (run.tar.gz) with resume.json (the source run, the observation it
resumes from, arm, replicate, number of actions, and the intervention message with the place where it was inserted),
steps.jsonl and responses.jsonl (the response of each step and call kind, in call order).
"""

from __future__ import annotations
import argparse, copy, fcntl, gzip, json, os, shutil, sys, re, uuid
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen
from source_loader import dump, encoded, digest
from rq1_agent import RQ1Agent, rq1_env
from frame_events import extract_frame_events as EXTRACT
import protocol_binding
from session_record import clean_session_lines

ROOT = Path(__file__).resolve().parent
# SHA-256 of the RQ1 agent file (pipeline/harness/agents/templates/) and agent name of each model.
SOURCES = {
    'opus5': ('f79c2eb9a79da24781965d68aa0e0781d1ccee08f4113b1dd473cebe362ea982', 'perceptionofficialtext'),
    'qwen38max': ('c36e9dcc5c7e0d97ce62cb0675f882fb901f8ccc11a4c5b9d58ca356a5642132', 'perceptionqwenmaxtext'),
}
HTTP_TIMEOUT_SECONDS = 1800
# Settings and the variables of pipeline/harness/configs/rq1_models.json that must hold the same value.
RQ1_SETTINGS = {
    'model': 'AGENT_MODEL',
    'max_actions': 'AGENT_MAX_ACTIONS',
    'message_limit': 'AGENT_MESSAGE_LIMIT',
    'ctx': 'AGENT_CONTEXT_BUDGET',
    'action_vocab': 'AGENT_ACTION_VOCAB',
    'observation_max_tokens': 'AGENT_OBSERVATION_MAX_TOKENS',
    'action_max_tokens': 'AGENT_ACTION_MAX_TOKENS',
    'action_reasoning_effort': 'AGENT_ACTION_REASONING_EFFORT',
    'observation_enable_thinking': 'AGENT_OBSERVATION_ENABLE_THINKING',
    'action_enable_thinking': 'AGENT_ACTION_ENABLE_THINKING',
}
# Fields of settings.json: the run conditions written, and the request fields written to actor_io.jsonl.
CONDITION_FIELDS = (
    'cell',
    'game',
    'model',
    'mode',
    'seed',
    'max_actions',
    'message_limit',
    'ctx',
    'action_vocab',
    'serving_name',
    'source_model',
    'execution_model',
)
REQUEST_FIELDS = ('model', 'messages', 'response_format')
# Fields of the responses in actor_io.jsonl that are not written: the reasoning text, and fields without content.
RESPONSE_MESSAGE_DROP = {
    'reasoning',
    'reasoning_content',
    'reasoning_details',
    'thinking',
    'annotations',
    'audio',
    'function_call',
    'refusal',
    'tool_calls',
}
RESPONSE_CHOICE_DROP = {'logprobs'}
# Fields of the game server's response to an action that are kept in the observation (steps.jsonl, recording.jsonl);
# the reasoning field of action_input is not kept. The fields written to sessions/ are listed in session_record.py.
OBSERVATION_FIELDS = (
    'game_id',
    'frame',
    'state',
    'levels_completed',
    'win_levels',
    'action_input',
    'guid',
    'full_reset',
    'available_actions',
    'action_log',
    'frame_image_b64',
    'state_value',
)


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def pinned(spec):
    p = Path(spec['path'])
    b = p.read_bytes()
    if digest(b) != spec['sha256']:
        raise ValueError('source SHA-256 mismatch: ' + str(p))
    return p


def frame_obj(f):
    return SimpleNamespace(
        frame=f['frame'], state=SimpleNamespace(name=f['state']), levels_completed=f['levels_completed']
    )


def action_dict(a):
    return {'name': a.name, **getattr(a, 'data', {})}


def response_obj(r):
    raw_choice = ((r.get('raw_response') or {}).get('choices') or [{}])[0]
    raw_message = raw_choice.get('message') or {}
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=r['response_text'], refusal=raw_message.get('refusal')),
                finish_reason=r.get('finish_reason', 'stop'),
                native_finish_reason=raw_choice.get('native_finish_reason'),
            )
        ],
        usage=SimpleNamespace(total_tokens=r.get('total_tokens') or 0),
    )


def conditions(row, io, *, rq2=True):
    """Agent settings from pipeline/harness/configs/rq1_models.json."""
    m = {k: v for k, v in row['launch_settings'].items() if k in ('cell', 'game', 'seed', 'mode', 'model')}
    e = row['entry']
    family = e['model']
    env = rq1_env(family)
    numeric = {'max_actions', 'message_limit', 'ctx', 'action_vocab', 'observation_max_tokens', 'action_max_tokens'}
    for key, var in RQ1_SETTINGS.items():
        if var in env:
            m.setdefault(key, int(env[var]) if key in numeric else env[var])
    source, agent = SOURCES[family]
    m.update(source_sha256=source, agent=agent)
    if family == 'opus5':
        if m.get('action_max_tokens', 512) != 512:
            raise ValueError('Opus5 action recovery requires its base output limit')
        m['action_max_tokens'] = 512
    if rq2:
        m['ctx'] = 1000000
        if family == 'qwen38max':
            m['observation_max_tokens'] = 32768
    for key, var in RQ1_SETTINGS.items():
        if key == 'ctx' or (key == 'observation_max_tokens' and family == 'qwen38max'):
            continue
        if var in env and str(m.get(key)) != env[var]:
            raise ValueError(f'source run setting {key} differs from pipeline/harness/configs/rq1_models.json')
    if 'AGENT_EXTRA_BODY_JSON' in env:
        extra = json.loads(env['AGENT_EXTRA_BODY_JSON'])
        m['temperature'] = extra.get('temperature')
        m['top_p'] = extra.get('top_p')
        m['observation_reasoning_effort'] = (extra.get('reasoning') or {}).get('effort')
        m['extra_body_json'] = env['AGENT_EXTRA_BODY_JSON']
    models = {
        r.get('model')
        for r in io
        if r.get('step', 999) <= e['step'] and r.get('call_kind') in ('observation', 'action')
    }
    if models != {m['model']}:
        raise ValueError('the model of the source prefix differs from the launch settings')
    m['endpoint_kind'] = 'openrouter'
    m['serving_name'] = m['model']
    m['source_model'] = m['serving_name']
    m['execution_model'] = m['serving_name']
    return m


class SavedPrefix:
    """Answers the agent's model calls of the prefix with the saved responses of the source run."""

    def __init__(self, io, target):
        self.io = [r for r in io if r.get('step', target) < target and r.get('call_kind') in ('observation', 'action')]
        self.i = 0
        self.settings = {}

    def __call__(self, **kw):
        if self.i >= len(self.io):
            raise ValueError('a response after the checkpoint was requested')
        r = self.io[self.i]
        self.i += 1
        kind = 'action' if 'response_format' in kw else 'observation'
        if r['call_kind'] != kind or kw['messages'] != r['actual_messages']:
            raise ValueError('prefix messages differ from the source run at call ' + str(self.i))
        if kw['model'] != r['model']:
            raise ValueError('source model mismatch')
        self.settings[kind] = {k: copy.deepcopy(v) for k, v in kw.items() if k != 'messages'}
        return response_obj(r)


def load_target(args):
    ts = json.loads(Path(args.targets).read_text())['rows']
    hit = [t for t in ts if t['target_id'] == args.target_id]
    if len(hit) != 1:
        raise ValueError('target not unique')
    t = hit[0]
    io = []
    for row in rows(pinned(t['source']['io'])):
        if row.get('step', 999) > t['entry']['step']:
            continue
        if row.get('step') == t['entry']['step']:
            # The observation request at the checkpoint is compared with the rebuilt history; its response is not used.
            if row.get('call_kind') != 'observation':
                continue
            row = {
                k: v
                for k, v in row.items()
                if k
                not in (
                    'response_text',
                    'finish_reason',
                    'prompt_tokens',
                    'completion_tokens',
                    'total_tokens',
                )
            }
        io.append(row)
    rec = rows(pinned(t['source']['recording']))
    frames = [r['data'] for r in rec if 'frame' in r.get('data', {})]
    if len(frames) < t['entry']['step']:
        raise ValueError('recording prefix missing')
    m = conditions(t, io)
    return t, io, frames, m


def restore(t, io, frames, m, transport):
    """Rebuild the agent at the checkpoint and switch it to `transport` for the new calls."""
    n = t['entry']['step']
    saved = SavedPrefix(io, n)
    ch = RQ1Agent(conditions(t, io, rq2=False), [{}], saved)
    if ch.choose(frame_obj(frames[0])).name != 'RESET':
        raise ValueError('initial RESET mismatch')
    ch.prefix_actions = [{'name': 'RESET'}]
    for step in range(1, n):
        a = ch.choose(frame_obj(frames[step - 1]))
        ch.prefix_actions.append(action_dict(a))
    if saved.i != len(saved.io):
        raise ValueError('unused prefix calls')
    boundary = [r for r in io if r.get('step') == n and r.get('call_kind') == 'observation']
    if len(boundary) != 1:
        raise ValueError('one source observation request at the checkpoint is required')
    # Compare the next complete request with the source run's request, without reading its response.
    expected = copy.deepcopy(ch.agent.messages)
    ch.agent.push_message({'role': 'user', 'content': ch.plain_prompt(frame_obj(frames[n - 1]))})
    ch.agent._stub_oversized_frames()
    if ch.agent.messages != boundary[0]['actual_messages']:
        raise ValueError('history at the checkpoint differs from the source run')
    ch.agent.messages = expected
    ch.source_call_settings = saved.settings
    ch.env['AGENT_CONTEXT_BUDGET'] = str(m['ctx'])
    if m.get('observation_max_tokens') is not None:
        ch.env['AGENT_OBSERVATION_MAX_TOKENS'] = str(m['observation_max_tokens'])
    else:
        ch.env.pop('AGENT_OBSERVATION_MAX_TOKENS', None)
    ch.manifest = copy.deepcopy(m)
    ch.source_ns['OpenAIClient'] = lambda **unused: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: wrap(ch, transport, kw)))
    )
    return ch


def wrap(ch, transport, kw):
    ch.source_ns['_maybe_inject_thinking'](kw)
    return transport(**kw)


def source_settings(m):
    """Request settings from the RQ1 settings of the model."""
    out = {}
    for kind in ('observation', 'action'):
        value = {'model': m['source_model']}
        if m.get(kind + '_max_tokens') is not None:
            value['max_tokens'] = m[kind + '_max_tokens']
        if m['agent'] == 'perceptionqwenmaxtext':
            extra = json.loads(m['extra_body_json'])
            value.update({k: v for k, v in extra.items() if k in ('temperature', 'top_p', 'seed', 'provider')})
            if m.get(kind + '_reasoning_effort') is not None:
                value['reasoning'] = {'effort': m[kind + '_reasoning_effort']}
        out[kind] = value
    return out


def validate_call_settings(expected, actual):
    for kind, values in expected.items():
        call = actual[kind]
        extra = call.get('extra_body', {})
        for key, value in values.items():
            observed = extra.get(key) if key in ('provider', 'reasoning') else call.get(key, extra.get(key))
            if observed != value:
                raise ValueError(
                    f'{kind} request setting differs from the source run: {key}: {observed!r} != {value!r}'
                )


def preflight(args):
    """Restore the checkpoint without model calls, check the request settings of the restored agent and return the
    record of the run (settings.json)."""
    t, io, f, m = load_target(args)
    ch = restore(t, io, f, m, lambda **kw: (_ for _ in ()).throw(ValueError('no model call during the preflight')))
    validate_call_settings(source_settings(conditions(t, io, rq2=False)), ch.source_call_settings)
    return {
        'target_id': args.target_id,
        'source_model': m['source_model'],
        'execution_model': m['execution_model'],
        'conditions': {k: m[k] for k in CONDITION_FIELDS if k in m},
        'source_io_sha256': t['source']['io']['sha256'],
        'source_recording_sha256': t['source']['recording']['sha256'],
        'prefix_response_calls': (t['entry']['step'] - 1) * 2,
    }


class Server:
    """Client of one local game-server worker (port RQ2_PORT_BASE + worker - 1)."""

    def __init__(self, worker, game, run_dir):
        self.url = f'http://127.0.0.1:{int(os.environ.get("RQ2_PORT_BASE", "8250")) + worker - 1}'
        self.game = '+' + game
        self.card = 'rq2_' + uuid.uuid4().hex
        self.guid = None
        self.run_dir = run_dir
        self.sequence = 0
        self.session_path = None

    def post(self, path, data):
        req = Request(self.url + path, data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=120) as r:
            v = json.load(r)
        if v.get('error'):
            raise ValueError('game server: ' + str(v['error']))
        return v

    def act(self, a):
        """Send one action; return the observation and the game's event lines of the action (from the session record).

        The observation is the server's response with the fields in OBSERVATION_FIELDS, without action_input.reasoning."""
        data = {'game_id': self.game, 'card_id': self.card, **{k: v for k, v in a.items() if k in ('x', 'y')}}
        if self.guid is not None:
            data['guid'] = self.guid
        o = self.post('/api/cmd/' + a['name'], data)
        self.guid = o['guid']
        o = {k: v for k, v in o.items() if k in OBSERVATION_FIELDS}
        if isinstance(o.get('action_input'), dict):
            o['action_input'].pop('reasoning', None)
        saved = self.post(
            '/recording/save',
            {'card_id': self.card, 'export_options': {'png': False, 'jpeg': False, 'mp4': False, 'gif': False}},
        )
        p = Path(saved['path']) / 'session.json'
        b = p.read_bytes()
        s = json.loads(b)
        fs = s['frames']
        idx = fs[-1]['action_index']
        first = next(f for f in fs if f.get('action_index') == idx)
        # The event lines of the action are the GT input of the judges.
        if 'action_log' not in first:
            raise ValueError('session record has no action_log')
        logs = first['action_log']
        if not isinstance(logs, list) or any(not isinstance(v, str) for v in logs):
            raise ValueError('session action_log is not a list of strings')
        snap = self.run_dir / 'sessions' / f'{self.sequence:04d}_{digest(b)[:16]}.json.gz'
        snap.parent.mkdir(exist_ok=True)
        record = session_record(b)
        temporary = snap.with_suffix('.gz.tmp')
        with open(temporary, 'wb') as g:
            g.write(gzip.compress(record, mtime=0))
            g.flush()
            os.fsync(g.fileno())
        os.replace(temporary, snap)
        # The server's own export is removed once the record in the run folder is written.
        server_root = Path(os.environ.get('RQ2_SERVER_ROOT', str(ROOT.parent / 'servers'))).resolve()
        if p.resolve().is_relative_to(server_root) and gzip.decompress(snap.read_bytes()) == record:
            p.unlink(missing_ok=True)
        self.sequence += 1
        self.session_path = str(snap)
        return o, {
            'action_log': logs,
            'action_index': idx,
            'session_sha256': digest(b),
            'source': 'live_branch_session',
            'session_compression': 'gzip',
        }


def session_record(b):
    """The game server's session record as written to sessions/: the fields listed in session_record.py, with the
    server's layout of the lines kept byte for byte."""
    return clean_session_lines(b.decode('utf-8')).encode('utf-8')


class CachedTransport:
    """Model transport of the continuation: a call already saved under calls/ is answered from its file; any other call
    is sent through the OpenAI client with its default settings and saved."""

    def __init__(self, d, m, *, replay_only=False):
        self.d = d
        self.m = m
        self.step = 0
        self.last = {}
        self.client = None
        self.ordinals = {}
        self.required_cue = None
        self.replay_only = replay_only
        self.accepted_text = {}

    def __call__(self, **kw):
        from action_recovery import action_completion
        result = action_completion(self._one, kw)
        kind = 'action' if 'response_format' in kw else 'observation'
        text = result.choices[0].message.content or ''
        self.accepted_text[(self.step, kind)] = text
        self.last[kind] = dict(self.last[kind], response_text=text)
        return result

    def _one(self, **kw):
        kw = copy.deepcopy(kw)
        if 'response_format' not in kw and self.required_cue is not None:
            if EXTRACT(kw['messages'][-1]['content']) != tuple(self.required_cue.splitlines()):
                raise ValueError('the intervention message is missing from the observation request')
        kind = 'action' if 'response_format' in kw else 'observation'
        ordinal = self.ordinals.get((self.step, kind), 0) + 1
        call = f'{self.step:04d}_{kind}_{ordinal:02d}'
        p = self.d / 'calls' / (call + '.json')
        p.parent.mkdir(exist_ok=True)
        h = digest(encoded(kw))
        if p.exists():
            r = json.loads(p.read_text())
            if r['request_sha256'] != h:
                raise ValueError('saved call ' + call + ' was made with a different request')
        else:
            if self.replay_only:
                raise RuntimeError('saved-response replay cache miss; network dispatch disabled')
            import openai

            if self.client is None:
                key = os.environ.get('OPENROUTER_API_KEY')
                base = os.environ.get('OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1')
                if not key:
                    raise ValueError('OPENROUTER_API_KEY is not set')
                self.client = openai.OpenAI(api_key=key, base_url=base, timeout=HTTP_TIMEOUT_SECONDS)
            result = self.client.chat.completions.create(**kw)
            raw = result.model_dump()
            msg = raw['choices'][0]['message']
            r = {
                'step': self.step,
                'call_kind': kind,
                'request_sha256': h,
                'request_kwargs': kw,
                'actual_messages': kw['messages'],
                'response_text': msg.get('content') or '',
                'raw_response': raw,
                'finish_reason': raw['choices'][0].get('finish_reason'),
            }
            # Saved before the response is used.
            dump(p, r)
        raw = r.get('raw_response', {})
        choice = (raw.get('choices') or [{}])[0]
        message = choice.get('message') or {}
        if kw.get('model') == 'anthropic/claude-opus-5' and (
            message.get('refusal')
            or choice.get('finish_reason') in ('refusal', 'content_filter')
            or choice.get('native_finish_reason') in ('refusal', 'content_filter')
        ):
            r = dict(r, response_text='')
        self.ordinals[(self.step, kind)] = ordinal
        self.last[kind] = r
        return response_obj(r)

    def used_calls(self):
        """The call used at each step (one per call kind), in file-name order, as written to actor_io.jsonl."""
        records = []
        for (step, kind), ordinal in sorted(self.ordinals.items()):
            record = json.loads((self.d / 'calls' / f'{step:04d}_{kind}_{ordinal:02d}.json').read_text())
            record['response_text'] = self.accepted_text.get((step, kind), record['response_text'])
            records.append(io_record(record))
        return records


def io_record(r):
    """One line of actor_io.jsonl: the request (model, messages, response format) and the response of a saved call
    (choices and model, without RESPONSE_CHOICE_DROP and RESPONSE_MESSAGE_DROP)."""
    kw = {k: v for k, v in r['request_kwargs'].items() if k in REQUEST_FIELDS}
    raw = {k: copy.deepcopy(v) for k, v in (r.get('raw_response') or {}).items() if k in ('choices', 'model')}
    for i, choice in enumerate(raw.get('choices') or []):
        if not isinstance(choice, dict):
            continue
        choice = {k: v for k, v in choice.items() if k not in RESPONSE_CHOICE_DROP}
        if isinstance(choice.get('message'), dict):
            choice['message'] = {k: v for k, v in choice['message'].items() if k not in RESPONSE_MESSAGE_DROP}
        raw['choices'][i] = choice
    return {
        'step': r['step'],
        'call_kind': r['call_kind'],
        'request_sha256': digest(encoded(kw)),
        'request_kwargs': kw,
        'actual_messages': r['actual_messages'],
        'response_text': r['response_text'],
        'raw_response': raw,
        'finish_reason': r['finish_reason'],
    }


def redact(error):
    text = str(error)
    value = os.environ.get('OPENROUTER_API_KEY')
    if value:
        text = text.replace(value, '[REDACTED]')
    text = re.sub(r'(?i)(bearer\s+)[^\s\"\']+', r'\1[REDACTED]', text)
    return text


def same_branch_step(saved, new):
    if any(saved.get(k) != new.get(k) for k in ('step', 'report', 'action')):
        return False
    for side in ('observation', 'after'):
        if any(
            saved[side].get(k) != new[side].get(k)
            for k in ('frame', 'state', 'levels_completed', 'win_levels', 'available_actions')
        ):
            return False
    return saved['gt']['action_log'] == new['gt']['action_log']


def main():
    ap = argparse.ArgumentParser(description='Run one RQ2 continuation (see the module docstring).')
    ap.add_argument('--targets', required=True, help='targets.json written by prepare_checkpoint.py')
    ap.add_argument('--target-id', required=True)
    ap.add_argument(
        '--arm', choices=['none', 'target_only', 'target_change'], default='target_change', help='arm of the continuation'
    )
    ap.add_argument('--replicate', type=int, default=1, help='continuation number of the arm (1 to 10)')
    ap.add_argument('--worker', type=int, default=1, help='game-server worker (port RQ2_PORT_BASE + worker - 1)')
    ap.add_argument('--out-root', default='rq2_runs', help='the run is written to <out-root>/runs/<run_id>/')
    ap.add_argument('--preflight', action='store_true', help='only restore the checkpoint and print the settings')
    a = ap.parse_args()
    if a.preflight:
        print(json.dumps(preflight(a), ensure_ascii=False))
        return
    if a.worker < 1 or not 1 <= a.replicate <= 10:
        raise ValueError('worker must be at least 1 and replicate 1 to 10')
    t, io, frames, m = load_target(a)
    e = t['entry']
    run_id = protocol_binding.run_id(e, a.arm, a.replicate)
    d = Path(a.out_root).resolve() / 'runs' / run_id
    d.mkdir(parents=True, exist_ok=True)
    worker_path = (
        Path(os.environ.get('RQ2_SERVER_ROOT', str(ROOT.parent / 'servers')))
        / ('w' + str(a.worker))
        / 'rq2_worker.lock'
    )
    worker_path.parent.mkdir(parents=True, exist_ok=True)
    with open(worker_path, 'a') as worker_lock, open(d / 'run.lock', 'a') as lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = preflight(a)
        text = e['cue']
        n = protocol_binding.window_steps(e)
        binding = protocol_binding.fingerprint(t, settings, a.arm, a.replicate)
        protocol_binding.check(d, binding)
        if (d / 'done.json').exists():
            done = json.loads((d / 'done.json').read_text())
            if (
                done.get('run_id') != run_id
                or done.get('valid_complete') is not True
                or done.get('steps_sha256') != digest((d / 'steps.jsonl').read_bytes())
            ):
                raise ValueError(f'{d}/done.json does not match the run folder')
            if done.get('planned_window_steps') != n or (
                done.get('window_steps') != n and done.get('stop_reason') != 'WIN'
            ):
                raise ValueError(f'{d} does not hold a 15-action continuation')
            print(json.dumps({'run_id': run_id, 'status': 'complete'}))
            return
        srv = None
        try:
            shutil.rmtree(d / 'sessions', ignore_errors=True)
            dump(d / 'protocol_binding.json', binding)
            dump(d / 'settings.json', settings)
            transport = CachedTransport(d, m)
            ch = restore(t, io, frames, m, transport)
            srv = Server(a.worker, e['game'], d)
            prefix = []
            # The environment wrapper of the RQ1 harness sends a RESET when it is created, before the agent's first RESET.
            initial, initial_gt = srv.act({'name': 'RESET'})
            init_checks = {'state_not_played': initial.get('state') == 'NOT_PLAYED'}
            # The game starts from the state of the source run: the reset frame equals the first recorded frame.
            same_start = (
                initial.get('frame') == frames[0]['frame']
                and initial.get('levels_completed') == frames[0]['levels_completed']
            )
            dump(
                d / 'environment_init_check.json',
                {'action': 'RESET', 'checks': init_checks, 'observation': initial, 'gt': initial_gt},
            )
            if not all(init_checks.values()) or not same_start:
                raise ValueError('initial game state differs from the source run')
            for f, pa in zip(frames[: e['step']], ch.prefix_actions):
                o, g = srv.act(pa)
                checks = {k: o.get(k) == f.get(k) for k in ('frame', 'state', 'levels_completed')}
                prefix.append({'checks': checks, 'gt': g})
                if not all(checks.values()):
                    raise ValueError(
                        f'game state after prefix action {len(prefix)} ({pa}) differs from the source run: {checks}'
                    )
            dump(
                d / 'prefix_check.json',
                {
                    'source_recording_sha256': t['source']['recording']['sha256'],
                    'prefix': prefix,
                    'same_run_seed': e['seed'],
                    'boundary_observation_step': e['step'],
                },
            )
            prior = rows(d / 'steps.jsonl') if (d / 'steps.jsonl').exists() else []
            steps = []
            for offset in range(n):
                if o['state'] == 'WIN':
                    break
                step = e['step'] + offset
                transport.step = step
                ch.agent.action_counter = step
                before = copy.deepcopy(o)
                beforegt = copy.deepcopy(g)
                cue = text if a.arm in ('target_only', 'target_change') and offset == 0 else None
                transport.required_cue = cue
                action = ch.choose(frame_obj(o), cue)
                ad = action_dict(action)
                o, g = srv.act(ad)
                obs_call = transport.last['observation']
                actual = obs_call['actual_messages']
                injected = bool(EXTRACT(actual[-1]['content']))
                if cue is not None and not injected:
                    raise ValueError('the intervention message is missing from the observation request')
                s = {
                    'step': step,
                    'report': obs_call['response_text'],
                    'action': ad,
                    'observation': before,
                    'after': o,
                    'gt': beforegt,
                    'injected': injected,
                    'injection_text': cue,
                    'frame_omitted': '[FRAME OMITTED:' in actual[-1]['content'],
                    'target_id': a.target_id,
                    'run_id': run_id,
                    'condition': a.arm,
                }
                if offset < len(prior) and not same_branch_step(prior[offset], s):
                    raise ValueError(f'step {step} differs from the saved step of this run')
                steps.append(s)
                with open(d / 'steps.jsonl.tmp', 'w') as f:
                    for row in steps:
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(d / 'steps.jsonl.tmp', d / 'steps.jsonl')
            if not steps:
                raise ValueError('no continuation action')
            if sum(step['injected'] for step in steps) != (1 if a.arm in ('target_only', 'target_change') else 0):
                raise ValueError('number of injections differs from the arm')
            if len(steps) != n and o['state'] != 'WIN':
                raise ValueError('continuation incomplete')
            io_path = d / 'actor_io.jsonl'
            with open(io_path, 'w') as f:
                for call in transport.used_calls():
                    f.write(json.dumps(call, ensure_ascii=False) + '\n')
                f.flush()
                os.fsync(f.fileno())
            with open(d / 'recording.jsonl', 'w') as f:
                for s in steps:
                    f.write(json.dumps({'data': s['observation']}, ensure_ascii=False) + '\n')
                f.write(json.dumps({'data': o}, ensure_ascii=False) + '\n')
                f.flush()
                os.fsync(f.fileno())
            done = {
                'run_id': run_id,
                'target_id': a.target_id,
                'condition': a.arm,
                'source_model': m['source_model'],
                'execution_model': m['execution_model'],
                'valid_complete': True,
                'window_steps': len(steps),
                'planned_window_steps': n,
                'stop_reason': 'WIN' if o['state'] == 'WIN' else 'window_complete',
                'injections': sum(s['injected'] for s in steps),
                'steps_sha256': digest((d / 'steps.jsonl').read_bytes()),
                'steps_path': str(d / 'steps.jsonl'),
                'io_path': str(io_path),
                'recording_path': str(d / 'recording.jsonl'),
                'branch_session_path': srv.session_path,
            }
            srv.post(
                '/api/scorecard/close',
                {
                    'card_id': srv.card,
                    'save': True,
                    'export_options': {'png': False, 'jpeg': False, 'mp4': False, 'gif': False},
                },
            )
            dump(d / 'done.json', done)
            print(json.dumps(done, ensure_ascii=False))
        except BaseException:
            if srv is not None:
                try:
                    srv.post(
                        '/api/scorecard/close',
                        {
                            'card_id': srv.card,
                            'save': True,
                            'export_options': {'png': False, 'jpeg': False, 'mp4': False, 'gif': False},
                        },
                    )
                except Exception:
                    pass
            raise


if __name__ == '__main__':
    try:
        main()
    except BaseException as ex:
        if isinstance(ex, SystemExit):
            raise
        print(type(ex).__name__ + ': ' + redact(ex), file=sys.stderr)
        sys.exit(1)
