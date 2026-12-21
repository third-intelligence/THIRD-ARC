"""The agent of the RQ1 harness, run with a supplied model transport.

The agent class and its helper functions are loaded unchanged from the RQ1 harness (pipeline/harness/agents/templates/ of
this repository): prompt construction, history handling, request settings and the action parser are those of the RQ1
runs. Only the model client, the environment variables and the game-action type are supplied here.
"""

from __future__ import annotations
import copy, hashlib, json, logging, re, textwrap, threading, datetime, os
from types import SimpleNamespace
from enum import Enum
from pathlib import Path
from source_loader import definitions, methods

REPO = Path(__file__).resolve().parents[6]
TEMPLATES = REPO / 'pipeline/harness/agents/templates'
CONFIG = REPO / 'pipeline/harness/configs/rq1_models.json'
FILES = {'perceptionofficialtext': 'perception_official_text.py', 'perceptionqwenmaxtext': 'perception_qwenmax_text.py'}


class ReplayAction(Enum):
    RESET = 0
    ACTION1 = 1
    ACTION2 = 2
    ACTION3 = 3
    ACTION4 = 4
    ACTION5 = 5
    ACTION6 = 6
    ACTION7 = 7

    @classmethod
    def from_name(cls, name):
        return cls[name]

    def set_data(self, data):
        self.data = data


def rq1_env(family):
    """Environment of the RQ1 runs of `family` (pipeline/harness/configs/rq1_models.json: common settings, then the model's)."""
    cfg = json.loads(CONFIG.read_text())
    if family not in cfg['models']:
        raise ValueError(f'{family} is not a model of {CONFIG}')
    optional = {key: os.environ[key] for key in (
        'AGENT_OBSERVATION_MAX_TOKENS', 'AGENT_ACTION_MAX_TOKENS',
        'AGENT_ACTION_REASONING_EFFORT', 'AGENT_EXTRA_BODY_JSON',
        'AGENT_OBSERVATION_ENABLE_THINKING', 'AGENT_ACTION_ENABLE_THINKING',
    ) if key in os.environ}
    return {**optional, **cfg['common']['env'], **cfg['models'][family]['env']}


class RQ1Agent:
    """Chooses actions with the RQ1 agent; `transport(**kwargs)` answers its model calls."""

    def __init__(self, manifest, messages, transport, *, game_action=ReplayAction):
        self.manifest = copy.deepcopy(manifest)
        self.transport = transport
        self.injections = 0
        if game_action is ReplayAction:
            game_action = Enum('IsolatedReplayAction', {v.name: v.value for v in ReplayAction})
            game_action.from_name = classmethod(lambda cls, name: cls[name])
            game_action.set_data = lambda obj, data: setattr(obj, 'data', data)
        ismax = manifest.get('agent') == 'perceptionqwenmaxtext'
        source = TEMPLATES / FILES[manifest['agent']]
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['source_sha256']:
            raise ValueError(
                f"{source} differs from the agent file of the RQ1 runs (SHA-256 {manifest['source_sha256']})"
            )
        env = {
            'AGENT_MODEL': manifest.get('serving_name', manifest.get('model')),
            'AGENT_MAX_ACTIONS': str(manifest['max_actions']),
            'AGENT_MESSAGE_LIMIT': str(manifest['message_limit']),
            'AGENT_CONTEXT_BUDGET': str(manifest['ctx']),
            'AGENT_ACTION_VOCAB': str(manifest['action_vocab']),
        }
        for field, variable in (
            ('observation_max_tokens', 'AGENT_OBSERVATION_MAX_TOKENS'),
            ('action_max_tokens', 'AGENT_ACTION_MAX_TOKENS'),
            ('action_reasoning_effort', 'AGENT_ACTION_REASONING_EFFORT'),
            ('observation_enable_thinking', 'AGENT_OBSERVATION_ENABLE_THINKING'),
            ('action_enable_thinking', 'AGENT_ACTION_ENABLE_THINKING'),
        ):
            if manifest.get(field) is not None:
                env[variable] = str(manifest[field])
        if ismax:
            # Extra request fields of the RQ1 runs (provider routing, sampling, reasoning): AGENT_EXTRA_BODY_JSON of the model.
            env['AGENT_EXTRA_BODY_JSON'] = manifest['extra_body_json']
        self.env = env
        logger = logging.getLogger('rq1_agent')
        logger.addHandler(logging.NullHandler())
        base_methods = methods(
            TEMPLATES / 'llm_agents.py',
            'LLM',
            ['push_message', 'build_user_prompt', 'build_func_resp_prompt', 'pretty_print_3d', 'track_tokens'],
            {'textwrap': textwrap, 'logger': logger},
        )
        Base = type('SourceLLM', (), base_methods)
        Agent = type('SourceAgent', (), {})
        namespace = {
            'copy': copy,
            'hashlib': hashlib,
            'json': json,
            'logging': logging,
            'logger': logger,
            're': re,
            'textwrap': textwrap,
            'threading': threading,
            '_TLS': threading.local(),
            'datetime': datetime,
            '_write_ledger_entry': lambda e: None,
            'os': SimpleNamespace(environ=env, getpid=os.getpid),
            'OpenAIClient': lambda **kw: SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=transport))
            ),
            'LLM': Base,
            'Agent': Agent,
            'GameAction': game_action,
        }
        import ast

        tree = ast.parse(source.read_text())
        names = []
        needed = {'_ACTION_SCHEMA', '_ACTION_VOCAB_BLOCK'}
        for n in tree.body:
            if isinstance(n, ast.FunctionDef) and (
                n.name.startswith('_qwenmax_')
                or n.name
                in [
                    '_enable_thinking',
                    '_context_budget',
                    '_frame_message_text',
                    'est_sent_tokens',
                    '_is_self_hosted_endpoint',
                    '_action_vocab_enabled',
                    '_observation_max_tokens',
                    '_create_request',
                    '_maybe_inject_thinking',
                ]
            ):
                names.append(n.name)
            if isinstance(n, ast.Assign):
                names.extend(t.id for t in n.targets if isinstance(t, ast.Name) and t.id in needed)
        class_name = 'PerceptionQwenMaxText' if ismax else 'PerceptionOfficialText'
        names.append(class_name)
        ns = definitions(source, names, namespace)
        # The thinking switch is sent only to a self-hosted endpoint; the RQ2 runs use OpenRouter (endpoint_kind, run_one.py).
        ns['_is_self_hosted_endpoint'] = lambda: manifest.get('endpoint_kind', 'self_hosted') == 'self_hosted'
        outer_transport = transport

        def with_thinking(**kwargs):
            ns['_maybe_inject_thinking'](kwargs)
            return outer_transport(**kwargs)

        ns['OpenAIClient'] = lambda **kw: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=with_thinking))
        )
        cls = ns[class_name]
        obj = object.__new__(cls)
        obj.MODEL = env['AGENT_MODEL']
        obj.MAX_ACTIONS = manifest['max_actions']
        obj.MESSAGE_LIMIT = manifest['message_limit']
        obj.MODEL_REQUIRES_TOOLS = True
        # Attributes that the agent's constructor would set: empty history, no recorder.
        obj.messages = copy.deepcopy(messages[:-1])
        obj.token_counter = 0
        obj.is_playback = True
        self.agent = obj
        self.source_ns = ns
        self.plain_builder = obj.build_func_resp_prompt

    def choose(self, frame, injection=None):
        """Choose the next action; `injection` (the intervention message) is added to this observation prompt."""

        def build(frame):
            plain = self.plain_builder(frame)
            if injection is None:
                return plain
            from frame_events import inject_frame_events

            return inject_frame_events(plain, injection)

        if injection is not None:
            if self.injections:
                raise ValueError('the intervention message is supplied only once')
            self.injections += 1
        self.agent.build_func_resp_prompt = build
        return self.agent.choose_action([], frame)

    def plain_prompt(self, frame):
        return self.plain_builder(frame)
