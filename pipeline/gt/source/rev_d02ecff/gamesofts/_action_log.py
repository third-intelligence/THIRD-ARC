"""Per-action event log shared by the games.

Each game holds `self._log_state: ActionLogState` and uses it as follows:

- start of an action: `reset()` clears all buffers (called by the wrapper through `reset_logs()`)
- during step():
    - per-frame visual changes: `log(line)` appends to the step log
    - semantic events: `set_event(key, value)` stores flags and states
- end of step(): `snapshot_step()` moves the step log into the frame list
- end of the action (called by the wrapper):
    - per-frame log: `get_frame_logs()` returns the frame list
    - action log: `get_action_log()` aggregates the frames with `aggregator` and then
      appends summary lines from the events with `post_process`

`default_aggregator` merges move chains and colour/shape chains, keeps the last
extend/shrink line and suppresses redundant bright/appear/disappear lines. Most games
use `ActionLogState(aggregator=default_aggregator)`.
"""

import re
from typing import Any, Callable


class ActionLogState:
    """Buffers of the per-frame log, the frame list and the event flags of one action."""

    def __init__(
        self,
        aggregator:   Callable[[list[list[str]]], list[str]] | None = None,
        post_process: Callable[[list[str], dict[str, Any]], list[str]] | None = None,
    ) -> None:
        """
        Args:
            aggregator:   frame logs -> aggregated lines. None: concatenation with
                          duplicates removed.
            post_process: (aggregated lines, events) -> lines. Adds summary lines
                          built from the event flags. None: events are not reported.
        """
        self._aggregator   = aggregator
        self._post_process = post_process
        self._step_log:    list[str] = []
        self._frames:      list[list[str]] = []
        self._events:      dict[str, Any] = {}

    def reset(self) -> None:
        """Clear all buffers at the start of an action."""
        self._step_log    = []
        self._frames      = []
        self._events      = {}

    def log(self, line: str) -> None:
        """Append one per-frame visual change."""
        self._step_log.append(line)

    def set_event(self, key: str, value: Any) -> None:
        """Set a semantic event flag, read by post_process in get_action_log()."""
        self._events[key] = value

    def get_event(self, key: str, default: Any = None) -> Any:
        return self._events.get(key, default)

    def has_event(self, key: str) -> bool:
        return key in self._events

    def snapshot_step(self) -> None:
        """Called at the end of step(): move the step log into the frame list."""
        self._frames.append(list(self._step_log))
        self._step_log    = []

    def get_frame_logs(self) -> list[list[str]]:
        """Per-frame log of the action."""
        return self._frames

    def get_action_log(self) -> list[str]:
        """Aggregated log of the action (aggregation, then post_process)."""
        if self._aggregator is not None:
            agg = list(self._aggregator(self._frames))
        else:
            seen: set[str] = set()
            agg: list[str] = []
            for fr in self._frames:
                for line in fr:
                    if line not in seen:
                        seen.add(line)
                        agg.append(line)
        if self._post_process is not None:
            agg = self._post_process(agg, self._events)
        return agg


# Standard aggregator: move chains, colour/shape chains, last extend/shrink, bright suppression.

_RE_MOVE_LINE = re.compile(
    r'(\[.+?\]):\[(.+?)\]:\[[^\]]*?position\((-?\d+)_(-?\d+)\)_\((-?\d+)_(-?\d+)\)[^\]]*\]:(.*)'
)
_RE_POS_SUB = re.compile(
    r'(position)\((-?\d+)_(-?\d+)\)_\((-?\d+)_(-?\d+)\)'
)
_RE_CHANGE_COLOR = re.compile(
    r'^(\[change\]):\[(.+?)\]:\[(.*?)color\((\w+)\)_\((\w+)\)(.*?)\]:(.*)$'
)
_RE_CHANGE_SHAPE = re.compile(
    r'^(\[change\]):\[(.+?)\]:\[(.*?)shape\((\w+)\)_\((\w+)\)(.*?)\]:(.*)$'
)
_RE_POS_IN_PARAMS = re.compile(r'position\(([^)]+)\)')
_RE_SNAME_IN_PARAMS = re.compile(r'sname\(([^);]+)\)')
_RE_BRIGHT_FULL = re.compile(r'^\[bright\]:\[(.+?)\]:\[([^\]]*)\]:.*$')
_RE_EXT_SHR     = re.compile(r'(\[(?:extend|shrink)\]):\[(.+?)\]:')
_BRIGHT_RE      = re.compile(r'^\[bright\]:\[([^\]]+)\]:')
_APP_DIS_RE     = re.compile(r'^\[(?:appear|disappear)\]:\[([^\]]+)\]:')

_DIR_EN = {( 1,  0): "right",      (-1,  0): "left",
           ( 0,  1): "down",       ( 0, -1): "up",
           ( 1,  1): "down-right", (-1,  1): "down-left",
           ( 1, -1): "up-right",   (-1, -1): "up-left"}

_NON_CHAIN_VERBS = {"[extend]", "[shrink]"}


def _sign(n: int) -> int:
    return 0 if n == 0 else (1 if n > 0 else -1)


class _OpenSegment:
    """State of one move segment being merged."""
    __slots__ = ("name", "x1", "y1", "x2", "y2",
                 "prev_dx", "prev_dy", "prev_axis", "orig", "count")

    def __init__(self, name, x1, y1, x2, y2, orig):
        self.name = name
        self.x1, self.y1 = x1, y1
        self.x2, self.y2 = x2, y2
        self.prev_dx = x2 - x1
        self.prev_dy = y2 - y1
        self.prev_axis = None
        self.orig = orig
        self.count = 1


def _axis_of(dx_: int, dy_: int) -> str | None:
    if dx_ != 0 and dy_ == 0: return "x"
    if dy_ != 0 and dx_ == 0: return "y"
    return None


def _make_move(name: str, x1: int, y1: int, x2: int, y2: int,
               template: str | None) -> str:
    """Line of a merged move. With a template, only the positions are replaced and the
    description keeps the subject written by the game; `name` is used only when no
    subject can be taken from the template.
    """
    dx, dy = x2 - x1, y2 - y1
    dk = (_sign(dx), _sign(dy))
    if template is not None:
        m = _RE_MOVE_LINE.fullmatch(template)
        if m is not None:
            head, _, rest      = template.partition(":")
            rest_subj, _, rest = rest.partition(":")
            params_with_brackets, _, _ = rest.partition(":")
            new_params = _RE_POS_SUB.sub(
                lambda mm: f"{mm.group(1)}({x1}_{y1})_({x2}_{y2})",
                params_with_brackets,
            )
            orig_desc = m.group(7) or ""
            # "desc|anonymized desc": both parts are handled separately.
            _orig_normal, _sep, _orig_secret = orig_desc.partition('|')
            _em = re.match(r"^(.+?) moves\b", _orig_normal)
            if _em is not None and not re.search(
                    r" to \(-?\d+,\s*-?\d+\)\.\s*$", _orig_normal):
                _em = None  # a move sentence with an extra clause keeps its wording
            if _em is None:
                # Other sentences keep their wording; only the coordinates are replaced.
                def _sub_en(text: str) -> str:
                    return re.sub(r"from \(-?\d+,\s*-?\d+\) to \(-?\d+,\s*-?\d+\)",
                                  f"from ({x1},{y1}) to ({x2},{y2})", text, count=1)
                desc = _sub_en(_orig_normal)
                if _sep:
                    desc += "|" + _sub_en(_orig_secret)
            else:
                dir_str = _DIR_EN.get(dk, f"({dx:+d},{dy:+d})")
                subj = _em.group(1)
                desc = f"{subj} moves {dir_str} from ({x1},{y1}) to ({x2},{y2})."
                if _sep:
                    _sm = re.match(r"^(.+?) moves\b", _orig_secret)
                    s_subj = _sm.group(1) if _sm else "Object"
                    desc += f"|{s_subj} moves {dir_str} from ({x1},{y1}) to ({x2},{y2})."
            return f"{head}:{rest_subj}:{new_params}:{desc}"
    dir_str = _DIR_EN.get(dk, f"({dx:+d},{dy:+d})")
    return (f"[move]:[{name}]:[position({x1}_{y1})_({x2}_{y2})]:"
            f"{name} moves {dir_str} from ({x1},{y1}) to ({x2},{y2}).")



def _merge_chain_desc(prev_line: str, new_desc: str) -> str | None:
    """Description of a merged chain: the part of the first line before " to " joined with
    the part of the latest line from " to " on ("→" as an alternative separator), for each
    "|"-separated part. Returns None when the text does not fit (the caller keeps new_desc).
    """
    try:
        prev_desc = prev_line.split("]:", 3)[3]
    except IndexError:
        return None
    seps = (" to ", "→")
    p_parts = prev_desc.split("|")
    n_parts = new_desc.split("|")
    if len(p_parts) != len(n_parts):
        return None
    out = []
    for pd, nd in zip(p_parts, n_parts):
        joined = None
        for sep in seps:
            i, j = pd.find(sep), nd.find(sep)
            if i >= 0 and j >= 0:
                joined = pd[:i] + nd[j:]
                break
        if joined is None:
            return None
        out.append(joined)
    return "|".join(out)


def default_aggregator(frame_logs: list[list[str]]) -> list[str]:
    """Aggregate the frame logs of one action ([verb]:[target]:[params]:description lines).

    - move lines with position(x1_y1)_(x2_y2): moves of the same sprite in the same
      direction are merged; a reversal or a 90-degree turn starts a new segment.
    - [extend]/[shrink]: the last line per (verb, target) is kept.
    - consecutive [change] colour lines are merged into one chain; a change back to the
      first colour starts a new chain.
    - [bright] lines of a (target, position) with an active colour chain are dropped.
    - [appear]/[disappear] lines of a target with a [bright] line at the same position
      are dropped.
    - other lines: duplicates removed, first occurrence kept.
    """
    open_segments: dict[tuple[str, str], list[_OpenSegment]] = {}
    all_segments: list[_OpenSegment] = []
    misc_seen:    set[str]  = set()
    misc_order:   list[str] = []
    _extent_key_idx: dict[tuple[str, str], int] = {}

    for frame in frame_logs:
        for entry in frame:
            m = _RE_MOVE_LINE.fullmatch(entry)
            if not m or m.group(1) in _NON_CHAIN_VERBS:
                _es_match = _RE_EXT_SHR.match(entry)
                if _es_match:
                    _key = (_es_match.group(1), _es_match.group(2))
                    if _key in _extent_key_idx:
                        misc_order[_extent_key_idx[_key]] = entry
                    else:
                        _extent_key_idx[_key] = len(misc_order)
                        misc_order.append(entry)
                elif entry not in misc_seen:
                    misc_seen.add(entry)
                    misc_order.append(entry)
                continue
            name = m.group(2)
            x1, y1 = int(m.group(3)), int(m.group(4))
            x2, y2 = int(m.group(5)), int(m.group(6))
            dx, dy = x2 - x1, y2 - y1
            cur_axis = _axis_of(dx, dy)

            # Chains are keyed by (target, sname) so that different sprites sharing a
            # target are not merged; lines without sname use the target only.
            _snm = _RE_SNAME_IN_PARAMS.search(entry)
            _chain_key = (name, _snm.group(1) if _snm else "")
            bucket = open_segments.setdefault(_chain_key, [])
            match: _OpenSegment | None = None
            match_idx = -1
            for i, seg in enumerate(bucket):
                if (seg.x2, seg.y2) == (x1, y1):
                    match = seg
                    match_idx = i
                    break

            if match is None:
                new_seg = _OpenSegment(name, x1, y1, x2, y2, entry)
                new_seg.prev_axis = cur_axis
                bucket.append(new_seg)
                all_segments.append(new_seg)
                continue

            prev_dir = (_sign(match.prev_dx), _sign(match.prev_dy))
            cur_dir  = (_sign(dx), _sign(dy))
            # A chain breaks on a sign reversal of an axis or on a 90-degree turn (an axis
            # that did not move starts moving); an axis that stops moving keeps the chain.
            def _component_break(p, c):
                if p > 0 and c < 0: return True   # sign reversal
                if p < 0 and c > 0: return True
                if p == 0 and c != 0: return True # 90-degree turn
                return False
            dir_change = (
                cur_dir != (0, 0)
                and prev_dir != (0, 0)
                and (_component_break(prev_dir[0], cur_dir[0])
                     or _component_break(prev_dir[1], cur_dir[1]))
            )
            if dir_change:
                bucket.pop(match_idx)
                new_seg = _OpenSegment(name, x1, y1, x2, y2, entry)
                new_seg.prev_axis = cur_axis
                bucket.append(new_seg)
                all_segments.append(new_seg)
            else:
                match.x2, match.y2 = x2, y2
                if dx != 0: match.prev_dx = dx
                if dy != 0: match.prev_dy = dy
                if cur_axis is not None: match.prev_axis = cur_axis
                match.count += 1

    result: list[str] = []
    for seg in all_segments:
        # An unmerged line is kept as written; only merged lines are rebuilt.
        if seg.count == 1:
            result.append(seg.orig)
        else:
            result.append(_make_move(seg.name, seg.x1, seg.y1, seg.x2, seg.y2,
                                     template=seg.orig))

    # colour chains
    color_chain_idx:   dict[tuple[str, str], int] = {}
    color_chain_last:  dict[tuple[str, str], str] = {}
    color_chain_first: dict[tuple[str, str], str] = {}
    last_pair_per_key: dict[tuple[str, str], tuple[str, str]] = {}
    _suppress_idx: set[int] = set()

    for idx, entry in enumerate(misc_order):
        m = _RE_CHANGE_COLOR.match(entry)
        if not m:
            continue
        verb, target, params_pre, from_c, to_c, params_post, _desc = m.groups()
        params_full = params_pre + f"color({from_c})_({to_c})" + params_post
        pos_match = _RE_POS_IN_PARAMS.search(params_full)
        pos_key = pos_match.group(1) if pos_match else ""
        key = (target, pos_key)

        if last_pair_per_key.get(key) == (from_c, to_c):
            color_chain_idx.pop(key, None)
            color_chain_first.pop(key, None)
            color_chain_last.pop(key, None)
            continue

        if (key in color_chain_idx and color_chain_last.get(key) == from_c
                and to_c == color_chain_first.get(key)):
            # A change back to the first colour is not merged: the chain is closed and
            # the line starts a new chain, so both changes are kept.
            color_chain_idx[key]   = idx
            color_chain_first[key] = from_c
            color_chain_last[key]  = to_c
            last_pair_per_key[key] = (from_c, to_c)
            continue

        if key in color_chain_idx and color_chain_last.get(key) == from_c:
            first_c = color_chain_first[key]
            merged_params = params_pre + f"color({first_c})_({to_c})" + params_post
            existing_idx = color_chain_idx[key]
            merged_desc = _merge_chain_desc(misc_order[existing_idx], _desc or "")
            if merged_desc is None:
                merged_desc = _desc or ""
            merged = f"{verb}:[{target}]:[{merged_params}]:{merged_desc}"
            misc_order[existing_idx] = merged
            _suppress_idx.add(idx)
            color_chain_last[key] = to_c
        else:
            color_chain_idx[key]   = idx
            color_chain_first[key] = from_c
            color_chain_last[key]  = to_c
        last_pair_per_key[key] = (from_c, to_c)

    # [bright] lines of a (target, position) with an active colour chain are redundant
    active_color_chain_keys: set[tuple[str, str]] = set()
    for key, idx in color_chain_idx.items():
        if idx not in _suppress_idx:
            active_color_chain_keys.add(key)
    if active_color_chain_keys:
        for idx, entry in enumerate(misc_order):
            if idx in _suppress_idx:
                continue
            bm = _RE_BRIGHT_FULL.match(entry)
            if not bm:
                continue
            b_target = bm.group(1)
            b_params = bm.group(2)
            pos_match = _RE_POS_IN_PARAMS.search(b_params)
            b_pos = pos_match.group(1) if pos_match else ""
            if (b_target, b_pos) in active_color_chain_keys:
                _suppress_idx.add(idx)

    # shape chains: consecutive [change]:[X]:[shape(a)_(b)] lines become one line
    shape_chain_idx:   dict[tuple[str, str], int] = {}
    shape_chain_last:  dict[tuple[str, str], str] = {}
    shape_chain_first: dict[tuple[str, str], str] = {}
    shape_last_pair:   dict[tuple[str, str], tuple[str, str]] = {}
    for idx, entry in enumerate(misc_order):
        if idx in _suppress_idx:
            continue
        m = _RE_CHANGE_SHAPE.match(entry)
        if not m:
            continue
        verb, target, params_pre, from_s, to_s, params_post, _desc = m.groups()
        params_full = params_pre + f"shape({from_s})_({to_s})" + params_post
        pos_match = _RE_POS_IN_PARAMS.search(params_full)
        pos_key = pos_match.group(1) if pos_match else ""
        key = (target, pos_key)

        if shape_last_pair.get(key) == (from_s, to_s):
            shape_chain_idx.pop(key, None)
            shape_chain_first.pop(key, None)
            shape_chain_last.pop(key, None)
            continue

        if (key in shape_chain_idx and shape_chain_last.get(key) == from_s
                and to_s == shape_chain_first.get(key)):
            # A change back to the first shape is not merged (as for colours).
            shape_chain_idx[key]   = idx
            shape_chain_first[key] = from_s
            shape_chain_last[key]  = to_s
            shape_last_pair[key]   = (from_s, to_s)
            continue

        if key in shape_chain_idx and shape_chain_last.get(key) == from_s:
            # Numeric shapes (e.g. scale): a reversal of the direction of change closes
            # the chain, so the turning point is kept.
            _f0, _l0 = shape_chain_first[key], shape_chain_last[key]
            if (_f0.lstrip("-").isdigit() and _l0.lstrip("-").isdigit()
                    and from_s.lstrip("-").isdigit() and to_s.lstrip("-").isdigit()):
                _d_prev = (int(_l0) > int(_f0)) - (int(_l0) < int(_f0))
                _d_new  = (int(to_s) > int(from_s)) - (int(to_s) < int(from_s))
                if _d_prev and _d_new and _d_prev != _d_new:
                    shape_chain_idx[key]   = idx
                    shape_chain_first[key] = from_s
                    shape_chain_last[key]  = to_s
                    shape_last_pair[key]   = (from_s, to_s)
                    continue

        if key in shape_chain_idx and shape_chain_last.get(key) == from_s:
            first_s = shape_chain_first[key]
            merged_params = params_pre + f"shape({first_s})_({to_s})" + params_post
            existing_idx = shape_chain_idx[key]
            merged_desc = _merge_chain_desc(misc_order[existing_idx], _desc or "")
            if merged_desc is None:
                merged_desc = _desc or ""
            merged = f"{verb}:[{target}]:[{merged_params}]:{merged_desc}"
            misc_order[existing_idx] = merged
            _suppress_idx.add(idx)
            shape_chain_last[key] = to_s
        else:
            shape_chain_idx[key]   = idx
            shape_chain_first[key] = from_s
            shape_chain_last[key]  = to_s
        shape_last_pair[key] = (from_s, to_s)

    if _suppress_idx:
        misc_order = [e for i, e in enumerate(misc_order) if i not in _suppress_idx]

    # [appear]/[disappear] lines of "<target>_<shape>_shape" sprites of a target with a
    # shape chain are redundant
    active_shape_targets: set[str] = set()
    for entry in misc_order:
        m = _RE_CHANGE_SHAPE.match(entry)
        if m:
            active_shape_targets.add(m.group(2))
    if active_shape_targets:
        def _is_shape_variant_appear_disappear(entry: str) -> bool:
            m = _APP_DIS_RE.match(entry)
            if not m:
                return False
            ad_target = m.group(1)
            for tgt in active_shape_targets:
                prefix = tgt + "_"
                if ad_target.startswith(prefix) and ad_target.endswith("_shape"):
                    return True
            return False
        misc_order = [e for e in misc_order if not _is_shape_variant_appear_disappear(e)]

    # [appear]/[disappear] lines of a target with a [bright] line at the same position
    # are dropped (a bright line without a position matches any position).
    _POS_RE = re.compile(r'position\((-?\d+)_(-?\d+)\)')
    bright_anywhere: set[str] = set()          # targets of bright lines without a position
    bright_at: dict[str, set] = {}             # target -> {(x, y), ...}
    for entry in misc_order:
        m = _BRIGHT_RE.match(entry)
        if not m:
            continue
        tgt = m.group(1)
        pts = _POS_RE.findall(entry)
        if pts:
            bright_at.setdefault(tgt, set()).update((int(a), int(b)) for a, b in pts)
        else:
            bright_anywhere.add(tgt)

    def _bright_suppressed(e: str) -> bool:
        m2 = _APP_DIS_RE.match(e)
        if m2 is None:
            return False
        tgt = m2.group(1)
        if tgt in bright_anywhere:
            return True
        want = bright_at.get(tgt)
        if not want:
            return False
        pts = _POS_RE.findall(e)
        if not pts:
            return True            # appear/disappear without a position
        return any((int(a), int(b)) in want for a, b in pts)

    if bright_anywhere or bright_at:
        misc_order = [e for e in misc_order if not _bright_suppressed(e)]

    result.extend(misc_order)
    return result


# Standard post_process: [reset] first, then [win]/[miss]/[gameover] and [layout] lines.
# These lines appear only in the action log, not in the per-frame log. Games store them
# with `_set_event(key, {"en": line})`, or `_set_event(key, True)` for the default line.
#
#   self._log_state = ActionLogState(
#       aggregator   = default_aggregator,
#       post_process = compose_default_summary,
#   )
#
# Default lines carry an anonymized description after "|".
_DEFAULT_SUMMARY_TEXTS = {
    "reset":    "[reset]:[game]:[]:The game state is reset.|Objects on screen return to an earlier arrangement.",
    "win":      "[win]:[game]:[]:The level is cleared.|A different arrangement of Objects appears across the screen.",
    "miss":     "[miss]:[game]:[]:Step limit reached, the player loses a life and resets to the start.|Some Objects return to an earlier arrangement.",
    "gameover": "[gameover]:[game]:[]:All lives lost, game over.|No visible Object changes.",
}


def compose_default_summary(
    agg: list[str],
    events: dict[str, Any],
) -> list[str]:
    """Add the [reset]/[win]/[miss]/[gameover]/[layout] lines of the events to the action log.

    events[key] is {"en": line} (game-specific line) or a true value (default line).
    The input list is not modified.
    """
    out = list(agg)

    def _resolve(key: str, evt: Any) -> str:
        if isinstance(evt, dict):
            return evt.get("en") or _DEFAULT_SUMMARY_TEXTS[key]
        return _DEFAULT_SUMMARY_TEXTS[key]

    # [reset] belongs to the start of the action
    reset_evt = events.get("reset")
    if reset_evt:
        out.insert(0, _resolve("reset", reset_evt))

    # [win]/[miss]/[gameover] are results of the action
    for key in ("win", "miss", "gameover"):
        evt = events.get(key)
        if not evt:
            continue
        out.append(_resolve(key, evt))

    # [layout] lines (initial placement of a level), always built here; the wrapper
    # removes them unless the layout option is on.
    # Each row: {"role": str, "sname": str, "dx": int, "dy": int, "dw": int, "dh": int}
    layout_rows = events.get("initial_layout")
    if layout_rows:
        for r in layout_rows:
            role  = r["role"]
            sname = r["sname"]
            dx, dy = r["dx"], r["dy"]
            dw, dh = r["dw"], r["dh"]
            # Role name: "role_en" if given, else the capitalized words of the role
            role_en = r.get("role_en") or " ".join(
                w.capitalize() for w in role.split("_")
            )
            _params = f"sname({sname});position({dx}_{dy});bbox({dw}_{dh})"
            out.append(
                f"[layout]:[{role}]:[{_params}]:"
                f"{role_en} is placed at ({dx},{dy}).|Object is placed at ({dx},{dy})."
            )
    return out
