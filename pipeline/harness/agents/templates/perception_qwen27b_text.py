"""perception_qwen27b_text.py: Qwen3.8-27B variant of perception_official_text.py.

Identical to perception_official_text.py except:
  1. The agent class is PerceptionQwen27bText (agent name
     `perceptionqwen27btext`).
  2. The output limit of the action request is AGENT_ACTION_MAX_TOKENS
     when explicitly configured.
  3. Sampling settings per request kind: the observation and action requests
     send the settings in AGENT_OBSERVATION_SAMPLING_JSON and
     AGENT_ACTION_SAMPLING_JSON. temperature, top_p, presence_penalty and seed
     are sent as top-level parameters, top_k and min_p in extra_body; on a
     self-hosted endpoint enable_thinking is sent in
     extra_body.chat_template_kwargs (observation:
     AGENT_OBSERVATION_ENABLE_THINKING, action: AGENT_ACTION_ENABLE_THINKING,
     when explicitly configured).
  4. Values set for a request win over AGENT_EXTRA_BODY_JSON.

AGENT NAME FOR main.py
======================
    main.py -a perceptionqwen27btext   (class: PerceptionQwen27bText)

See perception_official_text.py for the IO ledger and the other environment
variables.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import itertools
import json
import logging
import os
import re
import threading
from typing import Any

from arcengine import GameAction
from openai import OpenAI as OpenAIClient
from openai.resources.chat.completions import Completions as _OpenAICompletions

from ..agent import Agent
from .llm_agents import LLM

logger = logging.getLogger()


def _enable_thinking() -> bool | None:
    value = os.environ.get("AGENT_OBSERVATION_ENABLE_THINKING")
    return bool(int(value)) if value is not None else None


def _context_budget() -> int:
    try:
        return int(os.environ.get("AGENT_CONTEXT_BUDGET", "32000"))
    except (TypeError, ValueError):
        return 32000


# ---------------------------------------------------------------------------
# Request timeout: a reasoning call can take several minutes. Every
# OpenAIClient() gets a finite default timeout (AGENT_TIMEOUT_SECONDS). The
# constructor is patched once.
# ---------------------------------------------------------------------------
try:
    _OPENAI_TIMEOUT_SECONDS = float(os.environ.get("AGENT_TIMEOUT_SECONDS", "300"))
except (TypeError, ValueError):
    _OPENAI_TIMEOUT_SECONDS = 300.0
if not getattr(OpenAIClient, "_pe_official_timeout_patched", False):
    _orig_openai_init = OpenAIClient.__init__

    def _patched_openai_init(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[no-untyped-def]
        kwargs.setdefault("timeout", _OPENAI_TIMEOUT_SECONDS)
        _orig_openai_init(self, *args, **kwargs)

    OpenAIClient.__init__ = _patched_openai_init  # type: ignore[method-assign]
    OpenAIClient._pe_official_timeout_patched = True  # type: ignore[attr-defined]


# ===========================================================================
# IO LEDGER
# ===========================================================================
# Thread-local handle on the agent currently inside choose_action(). The
# official Swarm runs each game in its own thread (swarm.py), so attribution
# does not rely on a module global. The agent stores `self` here before each
# request; the patched create reads it to key the ledger on the agent's
# action_counter and game_id.
_TLS = threading.local()

# Fallback per-process counter, used only when no agent is in TLS (a create()
# outside choose_action). Normal keying uses agent.action_counter.
_STEP_COUNTER = itertools.count(0)
_CURRENT_STEP: dict[str, int] = {"step": -1}
_LEDGER_LOCK = threading.Lock()

# A call whose prompt uses more than this share of the context budget is
# flagged (overflow_flag).
OVERFLOW_RATIO = 0.9

# The unpatched create, captured once so that the patch never wraps itself.
if not getattr(_OpenAICompletions, "_ledger_orig_create", None):
    _OpenAICompletions._ledger_orig_create = _OpenAICompletions.create  # type: ignore[attr-defined]
_ORIG_CREATE = _OpenAICompletions._ledger_orig_create  # type: ignore[attr-defined]


def _current_agent() -> Any:
    return getattr(_TLS, "agent", None)


def _ledger_path() -> str:
    """Ledger file path: AGENT_LEDGER_PATH, else one file per (pid, game_id)."""
    p = os.environ.get("AGENT_LEDGER_PATH")
    if p:
        return p
    agent = _current_agent()
    gid = getattr(agent, "game_id", None) if agent is not None else None
    suffix = f"{os.getpid()}" + (f"_{gid}" if gid else "")
    return os.path.join("io_ledger", f"ledger_{suffix}.jsonl")


def _frame_message_text(content: Any) -> str:
    """Flatten a message's content to a string for frame detection and hashing.

    Messages are plain strings; the multimodal list form is handled as well so
    that the ledger never fails on another shape.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for chunk in content:
            if isinstance(chunk, dict):
                # text chunk
                if isinstance(chunk.get("text"), str):
                    parts.append(chunk["text"])
            elif isinstance(chunk, str):
                parts.append(chunk)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _serialize_message(msg: Any) -> Any:
    """Copy one message for the ledger.

    Messages are dicts; message objects are converted with model_dump when
    available. Never raises.
    """
    try:
        if isinstance(msg, dict):
            return copy.deepcopy(msg)
        if hasattr(msg, "model_dump"):
            return msg.model_dump()
        if hasattr(msg, "dict"):
            return msg.dict()
        return copy.deepcopy(msg)
    except Exception:
        try:
            return str(msg)
        except Exception:
            return "<unserializable message>"


def _extract_response_text(response: Any) -> Any:
    """Return the assistant content, or the tool/function call if there is no content."""
    try:
        choice0 = response.choices[0]
        m = choice0.message
        if getattr(m, "content", None):
            return m.content
        if getattr(m, "tool_calls", None):
            return [
                {
                    "id": getattr(tc, "id", None),
                    "name": getattr(getattr(tc, "function", None), "name", None),
                    "arguments": getattr(getattr(tc, "function", None), "arguments", None),
                }
                for tc in m.tool_calls
            ]
        fc = getattr(m, "function_call", None)
        if fc is not None:
            return {"name": getattr(fc, "name", None), "arguments": getattr(fc, "arguments", None)}
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Ledger fields. Each is derived only from the arguments passed (the messages
# and kwargs actually sent), never from agent state.
# ---------------------------------------------------------------------------
def classify_call(kwargs: dict[str, Any]) -> str:
    """'action' if the request carries action-selection parameters, else 'observation'.

    The action request of this agent uses response_format=json_schema."""
    if any(k in kwargs for k in
           ("tools", "functions", "tool_choice", "function_call", "response_format")):
        return "action"
    return "observation"


def frame_msg_hashes(messages: Any) -> list[str]:
    """Ordered sha1 of every frame message (content contains 'Grid 0:'),
    duplicates kept (positions, not a set)."""
    out: list[str] = []
    for m in messages or []:
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
        text = _frame_message_text(content)
        if "Grid 0:" in text:
            out.append(hashlib.sha1(text.encode("utf-8")).hexdigest())
    return out


def overflow_flag(prompt_tokens: Any, ctx: int) -> bool:
    return prompt_tokens is not None and prompt_tokens > ctx * OVERFLOW_RATIO


def est_sent_tokens(messages: Any) -> int:
    """Client-side estimate of the tokens sent. Grid text (digits and commas)
    is about 1 token per character, prose about 1 token per 4 characters."""
    total = 0
    for m in messages or []:
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
        text = _frame_message_text(content)
        total += len(text) if "Grid 0:" in text else max(1, len(text) // 4)
    return total


def _write_ledger_entry(entry: dict[str, Any]) -> None:
    """Append one JSON line. A write failure never stops the run."""
    try:
        path = _ledger_path()
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with _LEDGER_LOCK:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[io_ledger] failed to write ledger entry: {type(e).__name__}: {e}")


def build_record(
    create_kwargs: dict[str, Any] | None = None,
    response: Any = None,
    step: int | None = None,
    ctx_window: int | None = None,
) -> dict[str, Any]:
    """Build one ledger record from the create() kwargs and the response.

    Every frame field is derived from the `messages` passed to create() (the
    context sent after history clipping).

    Step: an explicit `step` wins; else the agent's action_counter (the same
    for the observation and the action request of a step); else a
    per-process counter. `ctx_window` defaults to AGENT_CONTEXT_BUDGET.
    """
    kwargs = create_kwargs or {}
    messages = kwargs.get("messages") or []
    call_kind = classify_call(kwargs)

    agent = _current_agent()
    if step is not None:
        step = int(step)
    elif agent is not None and hasattr(agent, "action_counter"):
        step = int(agent.action_counter)
    elif call_kind == "observation":
        step = next(_STEP_COUNTER)
        _CURRENT_STEP["step"] = step
    else:
        step = _CURRENT_STEP["step"]

    ctx = ctx_window if ctx_window is not None else _context_budget()
    hashes = frame_msg_hashes(messages)

    prompt_tokens = completion_tokens = total_tokens = None
    usage = getattr(response, "usage", None)
    if usage is not None:
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        total_tokens = getattr(usage, "total_tokens", None)

    est = est_sent_tokens(messages)

    # finish_reason shows output-side truncation (e.g. reasoning used the whole
    # output limit and the observation or action came back empty).
    finish_reason = None
    try:
        finish_reason = getattr(response.choices[0], "finish_reason", None)
    except Exception:  # noqa: BLE001
        finish_reason = None

    return {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pid": os.getpid(),
        "thread": threading.get_ident(),
        "game_id": getattr(agent, "game_id", None) if agent is not None else None,
        "guid": getattr(agent, "guid", None) if agent is not None else None,
        "step": step,
        "call_kind": call_kind,
        "model": kwargs.get("model"),
        "actual_messages": [_serialize_message(m) for m in messages],
        "n_messages": len(messages),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "est_sent_tokens": est,
        "response_text": _extract_response_text(response),
        "frame_msg_hashes": hashes,
        "n_frame_msgs": len(hashes),
        "prev_frame_present": len(hashes) >= 2,
        "prev_frame_changed": (len(hashes) >= 2 and hashes[-1] != hashes[-2]),
        "overflow_flag": overflow_flag(prompt_tokens, ctx),
        "finish_reason": finish_reason,
    }


# ---------------------------------------------------------------------------
# Patch for Completions.create, applied once when the agent is instantiated.
# It (1) sends the thinking switch explicitly to a self-hosted endpoint and
# (2) writes a ledger entry. The request is otherwise unchanged.
# ---------------------------------------------------------------------------
def _is_self_hosted_endpoint() -> bool:
    """True for a self-hosted OpenAI-compatible server that accepts
    `chat_template_kwargs` (AGENT_SELF_HOSTED_ENDPOINT=1). Hosted APIs reject
    unknown chat_template_kwargs, so they are never sent there."""
    try:
        return bool(int(os.environ.get("AGENT_SELF_HOSTED_ENDPOINT", "0")))
    except (TypeError, ValueError):
        return False


def _maybe_inject_thinking(kwargs: dict[str, Any]) -> None:
    """Set enable_thinking explicitly for a self-hosted endpoint.

    An explicitly configured observation switch is sent. A value already
    set by the caller is kept."""
    if _enable_thinking() is None:
        return
    if not _is_self_hosted_endpoint():
        return
    extra_body = dict(kwargs.get("extra_body") or {})
    ctk = dict(extra_body.get("chat_template_kwargs") or {})
    ctk.setdefault("enable_thinking", _enable_thinking())
    extra_body["chat_template_kwargs"] = ctk
    kwargs["extra_body"] = extra_body


def install_ledger() -> None:
    """Apply the Completions.create patch once (idempotent).

    The patched create sends the thinking switch (self-hosted endpoint only)
    and writes a ledger entry from the kwargs actually sent. A ledger failure
    never stops the run."""
    if getattr(_OpenAICompletions, "_ledger_wrapped", False):
        return

    def _patched_create(self, *args: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
        _maybe_inject_thinking(kwargs)
        response = _ORIG_CREATE(self, *args, **kwargs)
        try:
            _write_ledger_entry(build_record(kwargs, response))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[io_ledger] entry build failed: {type(e).__name__}: {e}")
        return response

    _OpenAICompletions.create = _patched_create  # type: ignore[method-assign]
    _OpenAICompletions._ledger_wrapped = True  # type: ignore[attr-defined]


# The patch is applied in the agent's __init__, not at import, so
# that importing this module for agent registration leaves create() unchanged.


# ===========================================================================
# Local game server
# ===========================================================================
def _ensure_step_sends_card_id(arc_env: Any) -> None:
    """Add card_id (= scorecard_id) to every /api/cmd/* POST; the local game
    server requires it. Patches the wrapper's session.post once."""
    session = getattr(arc_env, "_session", None)
    scorecard_id = getattr(arc_env, "scorecard_id", None)
    if session is None or scorecard_id is None:
        return
    if getattr(session, "_card_id_patched", False):
        return
    original_post = session.post

    def post_with_card_id(url: str, *args: Any, **kwargs: Any) -> Any:
        if "/api/cmd/" in str(url):
            payload = kwargs.get("json")
            if isinstance(payload, dict) and not payload.get("card_id"):
                payload = dict(payload)
                payload["card_id"] = scorecard_id
                kwargs["json"] = payload
        return original_post(url, *args, **kwargs)

    session.post = post_with_card_id  # type: ignore[method-assign]
    session._card_id_patched = True  # type: ignore[attr-defined]


# Action schema for json_schema structured output. x and y are used only for
# ACTION6 (click) and ignored otherwise.
_ACTION_SCHEMA = {
    "name": "game_action",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["ACTION1", "ACTION2", "ACTION3", "ACTION4",
                         "ACTION5", "ACTION6", "RESET"],
            },
            "x": {"type": "integer"},
            "y": {"type": "integer"},
        },
        "required": ["action", "x", "y"],
        "additionalProperties": False,
    },
}


def _create_request(client: Any, **kwargs: Any) -> Any:
    """Send one chat-completions request.

    AGENT_EXTRA_BODY_JSON adds `provider` and `reasoning` to extra_body and
    `temperature`, `seed` and `top_p` to the request, unless the call
    already sets them. The request is sent through the OpenAI client with its
    default settings."""
    _eb = os.environ.get("AGENT_EXTRA_BODY_JSON")
    if _eb:
        try:
            _ebd = json.loads(_eb)
            kwargs = dict(kwargs)
            kwargs.setdefault("extra_body", {})
            if isinstance(kwargs["extra_body"], dict):
                kwargs["extra_body"].update({k: v for k, v in _ebd.items() if k in ("provider", "reasoning") and k not in kwargs["extra_body"]})  # a value set for this call wins
            for k in ("temperature", "seed", "top_p"):
                if k in _ebd: kwargs.setdefault(k, _ebd[k])  # a value set for this call wins
        except Exception:
            pass
    if kwargs.get("max_tokens") is None:
        kwargs.pop("max_tokens", None)
    return client.chat.completions.create(**kwargs)


# Official action descriptions, verbatim from LLM.build_functions(). The
# official agent passes them as tool definitions; this agent selects the action
# with json_schema instead, so the same descriptions are appended to the action
# request (AGENT_ACTION_VOCAB=1).
_ACTION_VOCAB_BLOCK = """
# AVAILABLE ACTIONS:
- RESET: Start or restart a game. Must be called first when NOT_PLAYED or after GAME_OVER to play again.
- ACTION1: Send this simple input action (1, W, Up).
- ACTION2: Send this simple input action (2, S, Down).
- ACTION3: Send this simple input action (3, A, Left).
- ACTION4: Send this simple input action (4, D, Right).
- ACTION5: Send this simple input action (5, Enter, Spacebar, Delete).
- ACTION6: Send this complex input action (6, Click, Point). Requires x, y coordinates, each Int<0,63>.
"""


def _action_vocab_enabled() -> bool:
    try:
        return bool(int(os.environ.get("AGENT_ACTION_VOCAB", "0")))
    except (TypeError, ValueError):
        return False


def _observation_max_tokens() -> int | None:
    value = os.environ.get("AGENT_OBSERVATION_MAX_TOKENS")
    if value is None:
        return None
    limit = int(value)
    if limit <= 0:
        raise ValueError("AGENT_OBSERVATION_MAX_TOKENS must be positive")
    return limit

def _qwen27b_action_call_max_tokens() -> int | None:
    value = os.environ.get("AGENT_ACTION_MAX_TOKENS")
    if value is None:
        return None
    limit = int(value)
    if limit <= 0:
        raise ValueError("AGENT_ACTION_MAX_TOKENS must be positive")
    return limit

# ---------------------------------------------------------------------------
# Sampling settings per request kind. The observation and action requests send
# different sampling settings, each read from its own JSON variable
# (AGENT_OBSERVATION_SAMPLING_JSON, AGENT_ACTION_SAMPLING_JSON). When a
# variable is unset the request is sent as in the base agent.
# ---------------------------------------------------------------------------
_QWEN27B_TOP_LEVEL_SAMPLING = ("temperature", "top_p", "presence_penalty", "seed")
_QWEN27B_EXTRA_BODY_SAMPLING = ("top_k", "min_p")


def _qwen27b_action_enable_thinking() -> bool | None:
    value = os.environ.get("AGENT_ACTION_ENABLE_THINKING")
    return bool(int(value)) if value is not None else None

def _qwen27b_sampling_json(kind: str) -> dict[str, Any]:
    """Read the sampling settings of one request kind. Returns {} when the
    variable is unset or not a JSON object (never raises; the ledger records
    what was sent)."""
    n = "AGENT_OBSERVATION_SAMPLING_JSON" if kind == "observation" else "AGENT_ACTION_SAMPLING_JSON"
    raw = os.environ.get(n)
    if raw:
        try:
            d = json.loads(raw)
            if isinstance(d, dict):
                return d
            logger.warning(f"[qwen27b] {n} is not a JSON object; ignored")
        except Exception:  # noqa: BLE001
            logger.warning(f"[qwen27b] {n} is not valid JSON; ignored")
    return {}


def _qwen27b_apply_call_sampling(kind: str, kwargs: dict[str, Any]) -> None:
    """Add the sampling settings and the thinking switch of one request kind
    to the create() kwargs.

    - temperature, top_p, presence_penalty, seed: top-level parameters.
    - top_k, min_p: not OpenAI parameters, sent in extra_body.
    - enable_thinking: extra_body.chat_template_kwargs, self-hosted endpoint
      only (hosted endpoints reject chat_template_kwargs). The observation
      request follows AGENT_OBSERVATION_ENABLE_THINKING, the action request
      AGENT_ACTION_ENABLE_THINKING when explicitly configured; an `enable_thinking` key
      in the sampling JSON overrides these.
    Changes `kwargs` in place; these values win over AGENT_EXTRA_BODY_JSON (see
    _create_request) and over _maybe_inject_thinking.
    """
    d = _qwen27b_sampling_json(kind)
    for k in _QWEN27B_TOP_LEVEL_SAMPLING:
        if k in d:
            kwargs[k] = d[k]
    eb_extra = {k: d[k] for k in _QWEN27B_EXTRA_BODY_SAMPLING if k in d}
    thinking = d.get("enable_thinking")
    if thinking is None:
        thinking = _enable_thinking() if kind == "observation" else _qwen27b_action_enable_thinking()
    if eb_extra or (_is_self_hosted_endpoint() and thinking is not None):
        extra_body = dict(kwargs.get("extra_body") or {})
        extra_body.update(eb_extra)
        if _is_self_hosted_endpoint() and thinking is not None:
            ctk = dict(extra_body.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = bool(thinking)
            extra_body["chat_template_kwargs"] = ctk
        kwargs["extra_body"] = extra_body


# ===========================================================================
# AGENT
# ===========================================================================
class PerceptionQwen27bText(LLM, Agent):
    """Official text-grid LLM agent, configured from the environment.

    Input construction is the official one: text grids (pretty_print_3d),
    MESSAGE_LIMIT retained messages, no images, the official observation
    prompt (LLM.build_func_resp_prompt) and action prompt
    (LLM.build_user_prompt). The ledger above records the input at the API
    boundary.

    Subclasses (LLM, Agent) so that it is registered through
    Agent.__subclasses__(), as the official templates are.
    """

    DO_OBSERVATION = True
    # Messages use plain user/assistant roles (see choose_action). This flag
    # only selects the tools format for the action list that LLM.cleanup
    # writes to the recording.
    MODEL_REQUIRES_TOOLS = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Apply the IO-ledger patch when the agent is instantiated.
        install_ledger()
        # Settings from the environment (read per instance).
        self.MODEL = os.environ.get("AGENT_MODEL", self.MODEL)
        try:
            self.MAX_ACTIONS = int(os.environ.get("AGENT_MAX_ACTIONS", "50"))
        except (TypeError, ValueError):
            self.MAX_ACTIONS = 50
        try:
            self.MESSAGE_LIMIT = int(os.environ.get("AGENT_MESSAGE_LIMIT", "10"))
        except (TypeError, ValueError):
            self.MESSAGE_LIMIT = 10

    def choose_action(self, frames: Any, latest_frame: Any) -> Any:
        """One step: an observation request, then an action request.

        The frame is added as a user message built by the official
        build_func_resp_prompt; the observation request returns free text (the
        Reasoning Log), which is added to the history. The action request adds
        the official build_user_prompt (with the action descriptions when
        AGENT_ACTION_VOCAB=1) and asks for one action as JSON through
        response_format=json_schema. Messages use plain user/assistant roles;
        each step adds four messages to the history, as in the official agent,
        and the history keeps the last MESSAGE_LIMIT messages.
        """
        _TLS.agent = self
        client = OpenAIClient(api_key=os.environ.get("OPENAI_API_KEY", ""))

        # First turn: RESET without an API call, as in the official agent.
        if len(self.messages) == 0:
            self.push_message({"role": "user", "content": self.build_user_prompt(latest_frame)})
            self.push_message({"role": "assistant", "content": '{"action": "RESET"}'})
            return GameAction.RESET

        # (1) The frame as a user message: the official observation prompt
        #     (State, Score, Frame and the observation request).
        self.push_message({"role": "user", "content": self.build_func_resp_prompt(latest_frame)})

        # (1b) A multi-grid frame that does not fit the context budget is
        #      replaced with a short notice before the request; the step is
        #      then not measurable and the run continues.
        self._stub_oversized_frames()

        # (2) Observation request (free text), with the observation sampling
        #     settings and the thinking switch (_qwen27b_apply_call_sampling).
        if self.DO_OBSERVATION:
            obs_kwargs: dict[str, Any] = {
                "model": self.MODEL,
                "messages": self.messages,
                "max_tokens": _observation_max_tokens(),
            }
            _qwen27b_apply_call_sampling("observation", obs_kwargs)
            oresp = _create_request(client, **obs_kwargs)
            obs = oresp.choices[0].message.content or ""
            if not obs.strip():
                logger.warning(
                    "[official_text] empty observation (finish_reason=%s)",
                    getattr(oresp.choices[0], "finish_reason", None),
                )
            self.track_tokens(getattr(oresp.usage, "total_tokens", 0) or 0, obs)
            self.push_message({"role": "assistant", "content": obs})

        # (3) Action request: the official user prompt, plus the official
        #     action descriptions when AGENT_ACTION_VOCAB=1.
        action_req = self.build_user_prompt(latest_frame)
        if _action_vocab_enabled():
            action_req = action_req.rstrip() + "\n" + _ACTION_VOCAB_BLOCK
        self.push_message({"role": "user", "content": action_req})

        # (4) Action call via json_schema, with the action sampling settings.
        #     Thinking is configured only when explicitly supplied
        #     (AGENT_ACTION_ENABLE_THINKING=0) so that the enum is respected;
        #     chat_template_kwargs is never sent to hosted endpoints. The output
        #     limit is AGENT_ACTION_MAX_TOKENS.
        action_kwargs: dict[str, Any] = {
            "model": self.MODEL,
            "messages": self.messages,
            "response_format": {"type": "json_schema", "json_schema": _ACTION_SCHEMA},
            "max_tokens": _qwen27b_action_call_max_tokens(),
        }
        _qwen27b_apply_call_sampling("action", action_kwargs)
        aresp = _create_request(client, **action_kwargs)
        content = aresp.choices[0].message.content or ""
        self.track_tokens(getattr(aresp.usage, "total_tokens", 0) or 0, "")
        # The action message added to the history is trimmed, so that
        # whitespace padding does not take up the history.
        self.push_message({"role": "assistant",
                           "content": content.strip()[:300] or '{"action": "ACTION5"}'})

        return self._parse_action(content)

    def _stub_oversized_frames(self) -> None:
        """Replace frame messages that do not fit the context budget with a
        short notice (such steps are not measurable; the run continues).

        Applies only when the estimated total exceeds 95% of
        AGENT_CONTEXT_BUDGET, and only to frame messages longer than 40k
        characters (multi-grid frames; a single-grid frame message has about
        13-17k characters). The notice keeps the frame's sha1.
        """
        try:
            if est_sent_tokens(self.messages) <= int(_context_budget() * 0.95):
                return
            for m in self.messages:
                if not isinstance(m, dict):
                    continue
                text = _frame_message_text(m.get("content"))
                if "Grid 0:" in text and len(text) > 40000:
                    n_grids = text.count("Grid ")
                    h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
                    m["content"] = (
                        f"[FRAME OMITTED: a {n_grids}-grid frame exceeded the context "
                        f"budget and was not sent; this step is not measurable in the "
                        f"text arm. frame_text_sha1={h}]"
                    )
                    logger.warning(
                        f"[official_text] replaced an oversized frame ({n_grids} grids); step not measurable"
                    )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[official_text] _stub_oversized_frames failed: {e}")

    @staticmethod
    def _parse_action(content: str) -> Any:
        """Parse the json_schema action; recover it from malformed JSON; default ACTION5.

        Under guided decoding a model may emit '{"action": "RESET"' followed by
        whitespace up to the limit without closing the JSON. json.loads then
        fails, but the action can be read with a regular expression."""
        def _clamp(v: Any) -> int:
            # Coordinates outside the grid are clamped to 0-63 (GameAction
            # requires this range).
            try:
                return max(0, min(63, int(v)))
            except (TypeError, ValueError):
                return 0

        name, data = "ACTION5", {}
        try:
            d = json.loads(content)
            name = d.get("action") or "ACTION5"
            if name == "ACTION6":
                data = {"x": _clamp(d.get("x", 0)), "y": _clamp(d.get("y", 0))}
        except Exception:  # noqa: BLE001
            m = re.search(r'"action"\s*:\s*"(RESET|ACTION[1-6])"', content or "")
            if m:
                name = m.group(1)
                if name == "ACTION6":
                    mx = re.search(r'"x"\s*:\s*(-?\d+)', content)
                    my = re.search(r'"y"\s*:\s*(-?\d+)', content)
                    data = {"x": _clamp(mx.group(1) if mx else 0),
                            "y": _clamp(my.group(1) if my else 0)}
                logger.warning(f"[official_text] action read from malformed JSON: {name}")
            else:
                logger.warning(
                    f"[official_text] action JSON not parsed; default ACTION5; "
                    f"raw={(content or '')[:120]!r}"
                )
        action = GameAction.from_name(name)
        action.set_data(data)
        return action

    def do_action_request(self, action: Any) -> Any:
        """Send the action to the local game server (model input and ledger
        are not affected).

        The local game server requires card_id on every /api/cmd/* POST. RESET
        goes through arc_env.reset(), which carries card_id; card_id is added
        to every other /api/cmd/* POST."""
        if action == GameAction.RESET:
            return self._convert_raw_frame_data(self.arc_env.reset())
        _ensure_step_sends_card_id(self.arc_env)
        return super().do_action_request(action)
