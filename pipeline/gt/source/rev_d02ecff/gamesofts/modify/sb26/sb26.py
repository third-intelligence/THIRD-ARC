"""sb26.py -- Subroutine Box 26 (SB26) puzzle game
=====================================================

Overview
--------
Color tiles (color_tile) are arranged so that they match the order given by
the reference boxes (target_box). Frames can be nested, so the matching can
recurse into sub-frames.

Main sprites
------------
  color_tile      : color tile the player rearranges (6x6, one solid color)
  target_box      : box of the reference color sequence (top row)
  slot_button     : slot where a color_tile can be placed
  nested_tile     : tile that refers to another frame
  frame_Nslot     : frame with N slots (frame_1slot .. frame_7slot)
  frame_cursor    : outline marking the active frame
  slot_cursor_spr : cursor marking the current slot
  cursor_box      : highlight box of the selected tile
  bg_tile         : 8x8 background tile of a reference box
  divider_line    : line splitting the screen (y=53)
  bracket_box     : marker of a reference into a nested frame
  overlay_medium  : overlay shown on a wrong answer (medium width)
  overlay_wide    : overlay shown on a wrong answer (wide)

Actions
-------
  ACTION5 (confirm) : spend 1 energy and check the current arrangement
  ACTION6 (click)   : click a tile or slot to select / move it
  ACTION7 (undo)    : undo the last move

Energy bar
----------
  Drawn on row y=53, filled by energy / initial_energy.
  The game is over when energy reaches 0.

Game logic
----------
1. _start_round(): scan the slots of the frames and initialize the frame stack.
2. _on_slot_resolved(): check each slot.
   - color_tile color equals the target_box color -> next slot.
   - nested_tile -> enter the nested frame (push on frame_stack).
   - mismatch -> _flash_error() shows the error.
3. All slots passed -> level cleared -> next_level().
4. energy == 0 -> game over -> lose().
"""

import math
import re

import numpy as np
from arcengine import (
    ARCBaseGame,
    Camera,
    GameAction,
    Level,
    RenderableUserDisplay,
    Sprite,
)
from arcengine.enums import ActionInput

from gamesofts._action_log import ActionLogState, default_aggregator, compose_default_summary

# ARC palette constants.
# The Python names below are sb26 aliases and do not match the colors drawn by
# arcengine. Color names in the action log come from COLOR_PALETTE, which uses
# the arcengine color names.
#
# arcengine palette:
#   0=WHITE, 1=OFF_WHITE, 2=LIGHT_GRAY, 3=GRAY, 4=DARK_GRAY, 5=BLACK,
#   6=MAGENTA, 7=PINK, 8=RED, 9=BLUE, 10=LIGHT_BLUE, 11=YELLOW,
#   12=ORANGE, 13=MAROON, 14=GREEN, 15=PURPLE
TRANSPARENT = -1   # transparent
BLACK       =  0   # drawn: WHITE (sb26 alias for the highlight color)
BLUE        =  1   # drawn: OFF_WHITE
RED         =  2   # drawn: LIGHT_GRAY
GREEN       =  3   # drawn: GRAY
YELLOW      =  4   # drawn: DARK_GRAY (background color)
GRAY        =  5   # drawn: BLACK
FUCHSIA     =  6   # drawn: MAGENTA
ORANGE      =  7   # drawn: PINK
AZURE       =  8   # drawn: RED
MAROON      =  9   # drawn: BLUE
PURPLE      = 10   # drawn: LIGHT_BLUE
SCARLET     = 11   # drawn: YELLOW
LIME        = 12   # drawn: ORANGE
BROWN       = 13   # drawn: MAROON
TEAL        = 14   # drawn: GREEN
NAVY        = 15   # drawn: PURPLE

# Tag display names
TAG_DISPLAY_NAMES = {
    "color_tile":   "Color Tile",
    "slot_button":  "Slot Button",
    "frame":        "Frame",
    "sys_click":    "Clickable",
}

# Color names as drawn by arcengine. Color names in the action log come from here.
COLOR_PALETTE = {
    TRANSPARENT: "transparent",
    0:  "white",       # sb26 alias BLACK
    1:  "off white",   # sb26 alias BLUE
    2:  "light gray",  # sb26 alias RED
    3:  "gray",        # sb26 alias GREEN
    4:  "dark gray",   # sb26 alias YELLOW (background color)
    5:  "black",       # sb26 alias GRAY
    6:  "magenta",     # sb26 alias FUCHSIA
    7:  "pink",        # sb26 alias ORANGE
    8:  "red",         # sb26 alias AZURE
    9:  "blue",        # sb26 alias MAROON
    10: "light blue",  # sb26 alias PURPLE
    11: "yellow",      # sb26 alias SCARLET
    12: "orange",      # sb26 alias LIME
    13: "maroon",      # sb26 alias BROWN
    14: "green",       # sb26 alias TEAL
    15: "purple",      # sb26 alias NAVY
}

# sb26 aggregator.
# The animations of sb26 produce many per-frame lines per action, in particular:
#   (1) grayscale fades (black -> dark gray -> gray -> light gray -> off white
#       -> white), one [change]:color line per step;
#   (2) the check animation of the top row (the interior of a target_box is
#       covered row by row, then painted row by row with the answer color),
#       one line per row and phase.
# Each sequence becomes one line in the action log; the per-frame log keeps all
# steps.
#
# (1) The color chain merge of `default_aggregator` matches
#   `color\((\w+)\)_\((\w+)\)`, and `\w` does not match a space. Multi-word
#   palette names ("off white", "light gray", "dark gray", "light blue") are
#   therefore packed (space -> '_') inside color(...) before default_aggregator
#   and unpacked afterwards, so that the same merge rules apply.
#
# (2) The row lines have the same params and differ only in "interior row N",
#   so neither the dedup nor the color chain of default_aggregator merges them.
#   They are folded into one line per (sname, position, phase) before
#   default_aggregator.

# Splits `[verb]:[target]:[params]:desc` and extracts the params block
_RE_SB26_LINE = re.compile(r'^(\[[^\]]*\]:\[[^\]]*\]:\[)([^\]]*)(\]:)(.*)$', re.S)
# Matches both color(A)_(B) (a change) and color(A) (a single value). The "to"
# part is a bare parenthesis without 'color', so the pair form is tried first.
_RE_SB26_COLOR_TOKEN = re.compile(r'color\(([^)]*)\)(?:_\(([^)]*)\))?')
_RE_SB26_PARAM_KV = re.compile(r'(\w+)\(([^)]*)\)')

# Multi-word palette names (packed/unpacked). No color name contains '_', so
# the space <-> '_' conversion is reversible.
_SB26_PACKED_COLORS = {n.replace(" ", "_"): n for n in COLOR_PALETTE.values() if " " in n}

# Description marker of the interior row animation
_RE_SB26_ROW_EN = re.compile(r'\b(covers|reveals|clears) interior row (\d+) from the top')


def _sb26_pack_colors(entry: str) -> str:
    """Replace spaces inside color(...) of the params with '_' (for default_aggregator)."""
    m = _RE_SB26_LINE.match(entry)
    if not m:
        return entry
    head, params, sep, desc = m.groups()

    def _pack(mm):
        a = mm.group(1).replace(" ", "_")
        if mm.group(2) is None:
            return f"color({a})"
        return f"color({a})_({mm.group(2).replace(' ', '_')})"

    return head + _RE_SB26_COLOR_TOKEN.sub(_pack, params) + sep + desc


def _sb26_unpack_colors(entry: str) -> str:
    """Inverse of _sb26_pack_colors."""
    m = _RE_SB26_LINE.match(entry)
    if not m:
        return entry
    head, params, sep, desc = m.groups()

    def _unpack(mm):
        a = _SB26_PACKED_COLORS.get(mm.group(1), mm.group(1))
        if mm.group(2) is None:
            return f"color({a})"
        b = _SB26_PACKED_COLORS.get(mm.group(2), mm.group(2))
        return f"color({a})_({b})"

    return head + _RE_SB26_COLOR_TOKEN.sub(_unpack, params) + sep + desc


def _sb26_parse_rowline(entry: str):
    """Parse one interior row line; return (key, from, to, params_dict, target) or None.

    key = (target, sname, position, phase); phase is "fill" (covers/reveals) or
    "clear" (cleanup back to the backing color). Fill and clear are kept apart so
    that painting and clearing in one action are both reported.
    """
    if not entry.startswith("[change]:"):
        return None
    m = _RE_SB26_LINE.match(entry)
    if not m:
        return None
    head, params, _sep, desc = m.groups()
    dm = _RE_SB26_ROW_EN.search(desc)
    if not dm:
        return None
    phase = "clear" if dm.group(1) == "clears" else "fill"
    kv = dict(_RE_SB26_PARAM_KV.findall(params))
    cm = re.search(r'color\(([^)]*)\)_\(([^)]*)\)', params)
    if not cm:
        return None
    target = head.split("]:[", 1)[1].split("]", 1)[0]
    key = (target, kv.get("sname", ""), kv.get("position", ""), phase)
    return key, cm.group(1), cm.group(2), kv, target


def _sb26_rowfill_line(target: str, kv: dict, colors: list, phase: str) -> str:
    """Build the aggregated line of one interior row animation."""
    sname = kv.get("sname", target)
    pos   = kv.get("position", "0_0")
    bbox  = kv.get("bbox", "0_0")
    dx, dy = pos.split("_", 1)
    c0, cn = colors[0], colors[-1]
    # Intermediate colors: every color passed through, in order of first
    # appearance, without duplicates.
    mids = []
    for c in colors[1:-1]:
        if c not in (c0, cn) and c not in mids:
            mids.append(c)
    params = f"sname({sname});color({c0})_({cn});position({pos});bbox({bbox})"
    # The subject is the role name, without a color (the colors are listed in
    # the sentence).
    subj, secret = _sb26_subject(sname, None)
    via  = (" through " + " and ".join(mids)) if mids else ""
    verb = "clears" if phase == "clear" else "fills"
    body = (f" at ({dx},{dy}) {verb} its interior row by row from the top,"
            f" going from {c0}{via} to {cn}.")
    desc = _sb26_cap(subj) + body
    anon = _sb26_cap(secret) + body
    return f"[change]:[{target}]:[{params}]:{desc}|{anon}"


def _sb26_collapse_rowfill(frame_logs: list) -> list:
    """Return frame_logs with each interior row animation folded into one line.

    The aggregated line is placed at the first line of the group and the other
    lines are dropped. The end points are the first "from" and the last "to";
    intermediate colors are written as "through <color>" in the description.
    """
    groups: dict = {}
    for fi, frame in enumerate(frame_logs):
        for ei, entry in enumerate(frame):
            parsed = _sb26_parse_rowline(entry)
            if parsed is None:
                continue
            key, c_from, c_to, kv, target = parsed
            g = groups.get(key)
            if g is None:
                groups[key] = {"at": (fi, ei), "pairs": [(c_from, c_to)],
                               "kv": kv, "target": target}
            elif g["pairs"][-1] != (c_from, c_to):
                # Repeated (from, to) pairs (the same paint on each row) count
                # once; a pair is added only when it changes.
                g["pairs"].append((c_from, c_to))
    if not groups:
        return frame_logs
    at_map = {g["at"]: (key, g) for key, g in groups.items()}
    out: list = []
    for fi, frame in enumerate(frame_logs):
        new_frame: list = []
        for ei, entry in enumerate(frame):
            hit = at_map.get((fi, ei))
            if hit is not None:
                key, g = hit
                colors = [g["pairs"][0][0]]
                for c_from, c_to in g["pairs"]:
                    if c_from != colors[-1]:
                        colors.append(c_from)
                    colors.append(c_to)
                new_frame.append(_sb26_rowfill_line(
                    g["target"], g["kv"], colors, key[3]))
                continue
            if _sb26_parse_rowline(entry) is not None:
                continue  # later lines of a group are already aggregated
            new_frame.append(entry)
        out.append(new_frame)
    return out


# Role names in descriptions.
# The sprite name in a description is replaced by a name for what is drawn
# (prefix / target / params / sname are unchanged; the anonymized part does not
# contain sprite names).
#
#   cursor_box         -> "the <color> check box"
#       6x6 hollow square on the selected color_tile / target slot_button; during
#       the check (ACTION5) it takes the color of the carried tile.
#   selected_highlight -> "the reference cursor"
#       8x8 hollow frame that moves left to right over the reference row at the
#       top (y=0) and marks the reference being checked.
#   bracket_box        -> "the anchor"
#   bg_tile            -> 8x8 backdrop tile of a top reference box
#       Covered by the target_box (6x6), so only a 1 px ring is drawn; the ring
#       turns from black to white when the level is cleared.
#   color_tile         -> "the <color> block"
#       6x6 sprite whose inner 4x4 is a solid square of one color.
#   nested_tile        -> "the <color> hollow block"
#       6x6 sprite whose inner 4x4 outline is opaque (hollow square).
#   target_box         -> "the reference mark"
#       6x6 frame in the top row (y=0..7); its interior is painted row by row at
#       each check. The color changes per row, so the subject has no color.
#   overlay_medium / overlay_wide -> "the <color> overlay"
#       Red band that blinks over the remaining references when the sequence
#       ends before all references are matched. Both are the same object in two
#       widths, so they share one name.
_SB26_ROLE_LABELS = {
    # sname: (role name, add color)
    "cursor_box":         ("check box",        True),
    "selected_highlight": ("reference cursor", False),
    "bracket_box":        ("anchor",           False),
    "bg_tile":            ("backdrop tile of the top reference box", False),
    "frame_cursor":       ("outline frame",    False),
    "color_tile":         ("block",            True),
    "nested_tile":        ("hollow block",     True),
    "target_box":         ("reference mark",   False),
    "overlay_medium":     ("overlay",          True),
    "overlay_wide":       ("overlay",          True),
}


def _sb26_label_desc(entry: str) -> str:
    """Replace the sprite name in the description with its role name."""
    m = _RE_SB26_LINE.match(entry)
    if not m:
        return entry
    head, params, sep, desc = m.groups()
    kv = dict(_RE_SB26_PARAM_KV.findall(params))
    sname = kv.get("sname", "")
    role = _SB26_ROLE_LABELS.get(sname)
    if role is None or sname not in desc:
        return entry
    en_role, want_color = role
    color = None
    if want_color:
        # Color: the start color of the reported change (A of color(A)_(B)).
        # Lines without a color parameter (bright/move etc.) get no color.
        cm = re.search(r'color\(([^)]*)\)(?:_\(([^)]*)\))?', params)
        if cm:
            color = cm.group(1)
    label = f"the {color} {en_role}" if color else f"the {en_role}"
    out = []
    for face in desc.split("|"):
        if sname not in face:
            out.append(face)
            continue
        if face.startswith(sname):
            # At the start of a sentence the article is capitalized ("The white check box at ...")
            face = label[0].upper() + label[1:] + face[len(sname):]
            face = face.replace(sname, label)
        else:
            face = face.replace(sname, label)
        out.append(face)
    return head + params + sep + "|".join(out)


# Role names used as subjects.
#   cursor_box   : 6x6 hollow frame, drawn white (palette 0).
#   frame_cursor : 48x12 hollow frame with rounded corners, always one and
#                  visible; it moves while changing its width, and fades to
#                  dark gray only at the end of a check.
#   bracket_box  : 6x6 hollow frame (gray), "anchor". Its fades between gray and
#                  dark gray (background) are written as [appear]/[disappear].
#   bg_tile      : 8x8; covered by the target_box (6x6), so only a 1 px ring is
#                  drawn, separate from the interior of the box.
#   color_tile   : inner 4x4 is solid in one color -> "<color> block".
#   nested_tile  : inner 4x4 outline is opaque -> "<color> hollow block".
#   target_box   : 6x6 frame in the top row whose interior is painted row by row
#                  -> "reference mark"; the colors are in the sentence.
#   overlay_*    : band that blinks over the references on a wrong answer
#                  -> "<color> overlay"; medium and wide share one name.
_SB26_ROLE_PHRASE = {
    "cursor_box":         "check box",
    "frame_cursor":       "outline frame",
    "selected_highlight": "reference cursor",
    "bracket_box":        "anchor",
    "bg_tile":            "backdrop tile of the top reference box",
    "color_tile":         "block",
    "nested_tile":        "hollow block",
    "target_box":         "reference mark",
    "overlay_medium":     "overlay",
    "overlay_wide":       "overlay",
}


def _sb26_subject(name: str, color_en: str | None) -> tuple[str, str]:
    """Return (subject, anonymized subject).

    color_en is the color the sprite draws, given by the caller only when its
    visible pixels have one color (None: no color word). The anonymized
    subject replaces the role name with "Object" and keeps the color.
    """
    role = _SB26_ROLE_PHRASE.get(name)
    base = f"the {role}" if role else name
    if color_en:
        return (f"the {color_en} {role}" if role else f"the {color_en} {name}",
                f"the {color_en} Object")
    return base, ("the Object" if role else "Object")


def _lit_up_texts(name: str, dx: int, dy: int, color_en: str | None) -> str:
    """Return the description of a [bright] state(selected) line.

    Written as position + lighting up + the drawn color. color_en is the single
    drawn color given by the caller (None: no color word).
    """
    e, s = _sb26_subject(name, None)
    if color_en:
        en = (f"{_sb26_cap(e)} at ({dx},{dy}) lights up {color_en}."
              f"|{_sb26_cap(s)} at ({dx},{dy}) lights up {color_en}.")
    else:
        en = (f"{_sb26_cap(e)} at ({dx},{dy}) lights up."
              f"|{_sb26_cap(s)} at ({dx},{dy}) lights up.")
    return en


def _lit_off_texts(name: str, dx: int, dy: int, color_en: str | None) -> str:
    """Return the description of a [bright] state(off) line."""
    e, s = _sb26_subject(name, color_en)
    en = (f"{_sb26_cap(e)} at ({dx},{dy}) stops being lit."
          f"|{_sb26_cap(s)} at ({dx},{dy}) stops being lit.")
    return en


def _sb26_cap(text: str) -> str:
    """Capitalize the first letter of a subject at the start of a sentence."""
    return text[:1].upper() + text[1:] if text else text


# Regular expression that removes color words from anchor lines (used by _compose_summary).
_SB26_COLOR_ALT_EN = "|".join(
    sorted((re.escape(c) for c in COLOR_PALETTE.values()), key=len, reverse=True))
_RE_SB26_ANCHOR_COL_EN = re.compile(
    r'\bThe (' + _SB26_COLOR_ALT_EN + r') (anchor|Object)\b')

# Marker of a description that already lists the intermediate colors (no second rewrite).
_SB26_VIA_EN = " through "


def _sb26_collect_color_chains(frame_logs: list) -> dict:
    """Rebuild the sequence of colors per (target, position) from the per-frame log.

    Uses the same key and link condition as the color chain merge of
    default_aggregator (previous "to" == current "from"), so each sequence
    corresponds to one merged line. A key whose changes do not form one chain
    is dropped.
    """
    chains: dict = {}
    broken: set = set()
    for frame in frame_logs:
        for line in frame:
            if not line.startswith("[change]:"):
                continue
            m = _RE_SB26_LINE.match(line)
            if not m:
                continue
            head, params, _sep, desc = m.groups()
            cm = re.search(r'color\(([^)]*)\)_\(([^)]*)\)', params)
            if not cm:
                continue
            pm = _RE_SB26_PARAM_KV.findall(params)
            kv = dict(pm)
            target = head.split("]:[", 1)[1].split("]", 1)[0]
            key = (target, kv.get("position", ""))
            if key in broken:
                continue
            c_from, c_to = cm.group(1), cm.group(2)
            seq = chains.get(key)
            if seq is None:
                chains[key] = [c_from, c_to]
            elif seq[-1] == c_from:
                seq.append(c_to)
            else:
                broken.add(key)
                chains.pop(key, None)
    return chains


# Achromatic fade ramp (black and grays). A color chain that stays in this
# range is a gradual fade and is written as "fades from A through B to C".
_SB26_FADE_RAMP = ("black", "dark gray", "gray", "light gray", "off white", "white")


def _sb26_via_desc(sname: str, dx: str, dy: str, chain: list) -> tuple[str, str]:
    """Build the description listing all colors passed through (description, anonymized).

    Format: `from A through B, C ... to Z`. A chain that stays in the achromatic
    ramp is written as "fades from ... to ..."; no "from the background" /
    "into the background" phrase is added, because the reference cursor can
    still be visible when it is black.
    """
    start, end, mid = chain[0], chain[-1], chain[1:-1]
    # No color on the subject (all colors are listed in the sentence)
    subj, secret = _sb26_subject(sname, None)
    is_fade = all(c in _SB26_FADE_RAMP for c in chain)
    mid_en = mid[0] if len(mid) == 1 else ", ".join(mid[:-1]) + " and " + mid[-1]
    if is_fade:
        body = f" at ({dx},{dy}) fades from {start} through {mid_en} to {end}."
    else:
        body = f" at ({dx},{dy}) changes color from {start} through {mid_en} to {end}."
    return _sb26_cap(subj) + body, _sb26_cap(secret) + body


def _sb26_apply_color_chains(agg: list, frame_logs: list) -> list:
    """Rewrite the description of merged [change] lines to list the colors passed through."""
    chains = _sb26_collect_color_chains(frame_logs)
    if not chains:
        return agg
    out = list(agg)
    for i, line in enumerate(out):
        if not line.startswith("[change]:"):
            continue
        m = _RE_SB26_LINE.match(line)
        if not m:
            continue
        head, params, sep, desc = m.groups()
        if _SB26_VIA_EN in desc:
            continue                       # colors already listed
        if "interior row" in desc:
            continue                       # keep the text of rowfill lines (_sb26_rowfill_line)
        cm = re.search(r'color\(([^)]*)\)_\(([^)]*)\)', params)
        if not cm:
            continue
        kv = dict(_RE_SB26_PARAM_KV.findall(params))
        pos = kv.get("position", "")
        if "_" not in pos:
            continue
        target = head.split("]:[", 1)[1].split("]", 1)[0]
        chain = chains.get((target, pos))
        # Only merged lines (at least one intermediate color) are rewritten.
        if not chain or len(chain) < 3:
            continue
        # The end points of the params must equal the ends of the rebuilt sequence (params are unchanged)
        if chain[0] != cm.group(1) or chain[-1] != cm.group(2):
            continue
        dx, dy = pos.split("_", 1)
        d_norm, d_secret = _sb26_via_desc(kv.get("sname", target), dx, dy, chain)
        out[i] = f"{head}{params}{sep}{d_norm}|{d_secret}"
    return out


# Lighting of the whole top row as one line.
#   - The sweep to the right over the reference row is the selected_highlight
#     (reference cursor), already merged into one [move] line.
#   - After a successful check all bg_tiles fade from black to white in the same
#     frames: one event for the whole top row, not one per tile.
#   - They go dark in the frame of the level change, so that is not reported
#     separately.
# The per-tile [change]:[bg_tile] lines are folded into one [bright]:[bg_tile]
# line covering the union of the tile boxes.
_RE_SB26_BG_CHANGE = re.compile(r'^\[change\]:\[bg_tile\]:\[')


def _sb26_collapse_bg_flash(agg: list, frame_logs: list) -> list:
    """Fold the per-tile [change]:[bg_tile] lines into one line for the whole top row."""
    hits = []
    for i, line in enumerate(agg):
        if not _RE_SB26_BG_CHANGE.match(line):
            continue
        m = _RE_SB26_LINE.match(line)
        if not m:
            continue
        params = m.group(2)
        kv = dict(_RE_SB26_PARAM_KV.findall(params))
        cm = re.search(r'color\(([^)]*)\)_\(([^)]*)\)', params)
        pos, bbox = kv.get("position", ""), kv.get("bbox", "")
        if cm is None or "_" not in pos or "_" not in bbox:
            return agg                      # unexpected form: unchanged
        x, y = (int(v) for v in pos.split("_", 1))
        w, h = (int(v) for v in bbox.split("_", 1))
        hits.append((i, x, y, w, h, cm.group(1), cm.group(2), pos))
    if len(hits) < 2:
        return agg                          # a single tile is not folded
    if len({(t[5], t[6]) for t in hits}) != 1:
        return agg                          # different from/to colors: unchanged
    c_from, c_to = hits[0][5], hits[0][6]
    x0 = min(t[1] for t in hits)
    y0 = min(t[2] for t in hits)
    x1 = max(t[1] + t[3] for t in hits)
    y1 = max(t[2] + t[4] for t in hits)
    n = len(hits)
    # The colors passed through are rebuilt from the per-frame log and written
    # only when all tiles have the same chain.
    chains = _sb26_collect_color_chains(frame_logs)
    cand = [chains.get(("bg_tile", t[7])) for t in hits]
    chain = cand[0] if (cand[0] and len(cand[0]) >= 3
                        and all(c == cand[0] for c in cand)
                        and cand[0][0] == c_from and cand[0][-1] == c_to) else None
    # Plural role name (_SB26_ROLE_PHRASE is singular)
    role_en = "backdrop tiles of the top reference boxes"
    if chain:
        mid = chain[1:-1]
        mid_en = mid[0] if len(mid) == 1 else ", ".join(mid[:-1]) + " and " + mid[-1]
        body = f"changes color from {c_from} through {mid_en} to {c_to}."
    else:
        body = f"changes color from {c_from} to {c_to}."
    area = f"the {x1 - x0}x{y1 - y0} area at ({x0},{y0})"
    desc = f"All {n} {role_en} light up together: {area} {body}"
    secret = f"All {n} Objects at the top light up together: {area} {body}"
    params = (f"sname(bg_tile);position({x0}_{y0});bbox({x1 - x0}_{y1 - y0});"
              f"state(on);color({c_from})_({c_to})")
    new_line = f"[bright]:[bg_tile]:[{params}]:{desc}|{secret}"
    drop = {t[0] for t in hits[1:]}
    out = []
    for i, line in enumerate(agg):
        if i in drop:
            continue
        out.append(new_line if i == hits[0][0] else line)
    return out


# Fades to / from the background color as [disappear] / [appear].
#   - On a wrong answer the cursors blink white <-> red; this is reported by
#     [bright]:[wrong_answer_flash], so these [change] lines are dropped from the
#     action log. The remaining sequence then runs from white to dark gray, as
#     drawn.
#   - A change to / from the background color looks like disappearing /
#     appearing, and a whole fade is written as one line.
#   - The reference cursor (selected_highlight) lies on the black bg_tiles of
#     the top row, so its background color is black and its ramp extends to
#     black (palette 0..5); for the other sprites it is dark gray (palette 0..4).
#   - Color sequence of the wrong-answer flash: dark gray -> gray -> light gray
#     -> off white -> white -> red -> white -> red -> white -> red -> white
#     -> off white -> light gray -> gray -> dark gray.
#
# Implementation:
#   - The per-frame log keeps every step.
#   - Only the action log (a) drops the red flash [change] lines and (b) folds
#     each grayscale fade into one run written as [appear] state(fade_in) /
#     [disappear] state(fade_out).
#   - Runs are split by the direction of the palette index, so two cursor_boxes
#     fading in opposite directions at the same position give two runs.
#   - For cursor_box and frame_cursor the game records with _sprite_shown
#     whether the sprite is actually visible (_fade_vis); a run of a sprite that
#     is covered and never visible stays as [change].

# Sprites that disappear from view when they reach the background color.
_SB26_BG_FADE_SNAMES = ("cursor_box", "frame_cursor", "bracket_box",
                        "selected_highlight")
# Grayscale ramp (palette 0..5). Fades move along it one step at a time.
_SB26_GRAY_RAMP = {"white": 0, "off white": 1, "light gray": 2, "gray": 3,
                   "dark gray": 4, "black": 5}
# Dark achromatic colors: a change to white is an appear, a change to black /
# dark gray / gray is a disappear. light gray / off white are intermediate
# colors and not used as end points.
_SB26_DIM_COLORS = ("black", "dark gray", "gray")
# Background color: the color in which a sprite is no longer seen. The board
# background is dark gray; selected_highlight lies on the black bg_tiles of the
# top row, so its background is black.
_SB26_BG_NAME = "dark gray"
_SB26_BG_NAME_BY_SNAME = {"selected_highlight": "black"}
# snames to which the pixel visibility check (_fade_vis) applies.
# selected_highlight and bracket_box are not included: a run that reaches their
# background color is written as disappear regardless of the pixels. When the
# bracket_box is covered by another sprite, _emit_anchor_occlusion writes
# [disappear] state(hidden) / [appear] state(revealed).
_SB26_FADE_VIS_SNAMES = ("cursor_box", "frame_cursor")


def _sb26_bg_name(sname: str) -> str:
    """Name of the background color in which the sprite is no longer seen."""
    return _SB26_BG_NAME_BY_SNAME.get(sname, _SB26_BG_NAME)


def _sb26_in_ramp(sname: str, color: str) -> bool:
    """Whether the color is in the fade ramp of the sname (down to its background color).

    The ramp of the other sprites is white..dark gray (palette 0..4).
    """
    idx = _SB26_GRAY_RAMP.get(color)
    return idx is not None and idx <= _SB26_GRAY_RAMP[_sb26_bg_name(sname)]
# Color of the wrong-answer flash (COLOR_GRAY=8). cursor_box / selected_highlight
# blink white <-> red; this is reported by [bright]:[wrong_answer_flash], so the
# [change] lines are dropped from the action log. Fades use palette 0..4 only, so
# "red" on these two sprites comes only from the flash.
_SB26_FLASH_COLOR = "red"
_SB26_FLASH_SNAMES = ("cursor_box", "selected_highlight")

_RE_SB26_COLOR_PAIR = re.compile(r'color\(([^)]*)\)_\(([^)]*)\)')


def _sb26_parse_change(entry: str):
    """Return (target, kv, from_color, to_color) of a `[change]` line, or None."""
    if not entry.startswith("[change]:"):
        return None
    m = _RE_SB26_LINE.match(entry)
    if not m:
        return None
    head, params, _sep, _desc = m.groups()
    cm = _RE_SB26_COLOR_PAIR.search(params)
    if not cm:
        return None
    kv = dict(_RE_SB26_PARAM_KV.findall(params))
    target = head.split("]:[", 1)[1].split("]", 1)[0]
    return target, kv, cm.group(1), cm.group(2)


def _sb26_drop_flash_change(frame_logs: list) -> list:
    """Drop the white <-> red changes of the wrong-answer flash before aggregation.

    `[bright]:[wrong_answer_flash]` reports the same event. Without these lines
    the per-frame sequence runs white -> off white -> ... -> dark gray, so the fade
    starts at white, as drawn.
    """
    out = []
    for frame in frame_logs:
        nf = []
        for entry in frame:
            p = _sb26_parse_change(entry)
            if p is not None:
                _t, kv, c0, c1 = p
                if (kv.get("sname") in _SB26_FLASH_SNAMES
                        and _SB26_FLASH_COLOR in (c0, c1)):
                    continue
            nf.append(entry)
        out.append(nf)
    return out


def _sb26_fade_line(target: str, kv: dict, colors: list,
                    mode: str = "bg") -> str:
    """Build the [appear]/[disappear] line of one fade run.

    A run without intermediate colors (only from/to: the sprite drops to or
    rises from the background color in one frame) is written simply as
    "appears" / "disappears". A run with intermediate colors is written as
    "fades from ... through ... to ...".

    mode:
      "bg"       : run that reaches or starts from the background color.
      "warp_in"  : dark achromatic color -> white. The frame jumps to its start
                   position and lights up there.
      "warp_out" : white -> dark achromatic color. After dimming to gray the
                   frame jumps to its start position and is gone from this spot.
    For warp_* the anonymized description uses the "fades from ... to ..." form.
    """
    sname = kv.get("sname", target)
    pos   = kv.get("position", "0_0")
    bbox  = kv.get("bbox", "0_0")
    dx, dy = pos.split("_", 1)
    c0, cn = colors[0], colors[-1]
    mids = [c for c in colors[1:-1]]
    if mode == "warp_in":
        fade_in = True
    elif mode == "warp_out":
        fade_in = False
    else:
        fade_in = (c0 == _sb26_bg_name(sname))
    verb  = "appear" if fade_in else "disappear"
    state = "fade_in" if fade_in else "fade_out"
    params = (f"sname({sname});color({c0})_({cn});position({pos});bbox({bbox});"
              f"state({state})")
    subj, secret = _sb26_subject(sname, None)
    mid_en = ("" if not mids else
              mids[0] if len(mids) == 1 else ", ".join(mids[:-1]) + " and " + mids[-1])
    if not mids:                           # appears / disappears in one frame: simple form
        body = (f" at ({dx},{dy}) appears." if fade_in
                else f" at ({dx},{dy}) disappears.")
        secret_body = body
    elif mode == "warp_in":
        body = (f" appears at ({dx},{dy}), brightening from {c0}"
                f" through {mid_en} to {cn}.")
        secret_body = f" at ({dx},{dy}) fades from {c0} through {mid_en} to {cn}."
    elif mode == "warp_out":
        body = (f" at ({dx},{dy}) dims from {c0} through {mid_en} to {cn}"
                f" and vanishes from that spot.")
        secret_body = f" at ({dx},{dy}) fades from {c0} through {mid_en} to {cn}."
    elif fade_in:
        body = (f" at ({dx},{dy}) emerges from the background,"
                f" fading from {c0} through {mid_en} to {cn}.")
        secret_body = body
    else:
        body = (f" at ({dx},{dy}) fades from {c0} through {mid_en} to {cn}"
                f" and blends into the background, disappearing from view.")
        secret_body = body
    return (f"[{verb}]:[{target}]:[{params}]:"
            f"{_sb26_cap(subj)}{body}|{_sb26_cap(secret)}{secret_body}")


_RE_SB26_BRIGHT = re.compile(r'^\[bright\]:\[([^\]]+)\]:\[([^\]]*)\]:')


def _sb26_bright_key(entry: str):
    """(target, position, state) of a `[bright]` line; None for other lines."""
    m = _RE_SB26_BRIGHT.match(entry)
    if not m:
        return None
    kv = dict(_RE_SB26_PARAM_KV.findall(m.group(2)))
    return (m.group(1), kv.get("position", ""), kv.get("state", ""))


def _sb26_collapse_bg_fade(frame_logs: list, fade_vis: dict | None) -> list:
    """Fold the [change] lines of a background-color fade into one [appear]/[disappear] line.

    Run rules:
      - key = (target, sname, position)
      - a change joins an open run whose last color equals its "from" and whose
        direction is the same. Same last color but opposite direction: that run
        is closed and a new run starts (separates two cursor_boxes fading in
        opposite directions at the same position).
      - a run is closed when "to" is the background color of the sname.

    Whether a run is converted depends on the recorded pixel visibility
    (fade_vis, results of _sprite_shown):
      - fade_out: not visible after the last step
      - fade_in : visible after the first step
    Other runs (e.g. sprites that are covered and never visible) keep their
    [change] lines. selected_highlight and bracket_box skip this check (see
    _SB26_FADE_VIS_SNAMES).
    """
    fade_vis = fade_vis or {}
    buckets: dict = {}          # key -> [open run, ...]
    runs: list = []             # closed runs
    for fi, frame in enumerate(frame_logs):
        for ei, entry in enumerate(frame):
            p = _sb26_parse_change(entry)
            if p is None:
                continue
            target, kv, c0, c1 = p
            sname = kv.get("sname", "")
            if sname not in _SB26_BG_FADE_SNAMES:
                continue
            if not (_sb26_in_ramp(sname, c0) and _sb26_in_ramp(sname, c1)):
                continue
            bg = _sb26_bg_name(sname)
            d = ((_SB26_GRAY_RAMP[c1] > _SB26_GRAY_RAMP[c0])
                 - (_SB26_GRAY_RAMP[c1] < _SB26_GRAY_RAMP[c0]))
            if d == 0:
                continue
            key = (target, sname, kv.get("position", ""))
            bucket = buckets.setdefault(key, [])
            run = next((r for r in bucket
                        if r["colors"][-1] == c0 and r["dir"] == d), None)
            if run is None:
                rev = next((r for r in bucket if r["colors"][-1] == c0), None)
                if rev is not None:          # reversal: close the open run and start a new one
                    bucket.remove(rev)
                    runs.append(rev)
                run = {"key": key, "target": target, "colors": [c0], "dir": d,
                       "at": (fi, ei), "cells": [], "kv": kv, "vis": []}
                bucket.append(run)
            run["colors"].append(c1)
            run["cells"].append((fi, ei))
            run["kv"] = kv
            run["vis"].append(fade_vis.get((fi, sname, kv.get("position", ""), c0, c1)))
            if c1 == bg:
                bucket.remove(run)
                runs.append(run)
    for bucket in buckets.values():
        runs.extend(bucket)

    keep: dict = {}
    drop: set = set()
    # (target, position) of converted runs -> set of their directions ("fade_in"/"fade_out").
    # A [bright] state(selected) line is dropped only for a fade_in run (the
    # fade_in line describes the same lighting); a fade_out line does not.
    faded_keys: dict = {}
    for run in runs:
        colors = run["colors"]
        if len(colors) < 2:
            continue
        bg = _sb26_bg_name(run["key"][1])
        fade_in  = colors[0] == bg and colors[-1] != bg
        fade_out = colors[-1] == bg and colors[0] != bg
        vis = run["vis"]
        mode = "bg"
        if not (fade_in or fade_out):
            # Achromatic changes that do not reach the background color:
            # becoming white = appear, white to a dark color = disappear.
            # This is the white <-> gray of frame_cursor:
            #   - white -> gray: wrong answer in a nested frame; after dimming,
            #     the frame jumps to its start position and is gone from here.
            #   - gray -> white: it lights up at the start position.
            # Written as "vanishes from that spot" / "appears at" (mode=warp_out/warp_in).
            if colors[-1] == "white" and colors[0] in _SB26_DIM_COLORS:
                fade_in, mode = True, "warp_in"
            elif colors[0] == "white" and colors[-1] in _SB26_DIM_COLORS:
                fade_out, mode = True, "warp_out"
            else:
                continue
        elif run["key"][1] in _SB26_FADE_VIS_SNAMES:
            # Pixel visibility check (not for selected_highlight and bracket_box)
            if fade_in:
                if vis[0] is not True:
                    continue                 # not shown to become visible
            else:
                if vis[-1] is not False:
                    continue                 # still visible
                if len(vis) > 1 and vis[0] is not True:
                    # Color change of a sprite that is never visible (e.g. a
                    # cursor_box under the check cursor at the same position);
                    # the lines are dropped.
                    if all(v is False for v in vis):
                        drop.update(run["cells"])
                    continue                 # not visible from the start (covered)
        keep[run["at"]] = _sb26_fade_line(run["target"], run["kv"], colors,
                                          mode=mode)
        if mode == "bg":
            # appear/disappear from a jump are separate from [bright] and suppress nothing
            faded_keys.setdefault((run["target"], run["key"][2]), set()).add(
                "fade_in" if fade_in else "fade_out")
        for cell in run["cells"]:
            if cell != run["at"]:
                drop.add(cell)
    if not keep and not drop:
        return frame_logs
    out: list = []
    for fi, frame in enumerate(frame_logs):
        nf: list = []
        for ei, entry in enumerate(frame):
            if (fi, ei) in drop:
                continue
            bk = _sb26_bright_key(entry)
            if (fi, ei) not in keep and bk is not None:
                dirs = faded_keys.get((bk[0], bk[1]))
                # The fade of this (target, position) is written as [appear]/[disappear],
                # so its [bright] lines are redundant (the same rule as the [bright]
                # suppression for color chains in default_aggregator). A lighting
                # (state(selected)) is kept for a fade_out, which does not describe it.
                if dirs and (bk[2] != "selected" or "fade_in" in dirs):
                    continue
            nf.append(keep.get((fi, ei), entry))
        out.append(nf)
    return out


# Aggregation of frame_cursor moves
_RE_SB26_FC = re.compile(
    r'^\[move\]:\[frame_cursor\]:\[[^\]]*position\((-?\d+)_(-?\d+)\)_\((-?\d+)_(-?\d+)\)'
    r'[^\]]*size\((\d+)x(\d+)\)_\((\d+)x(\d+)\)[^\]]*\]:'
)


def _sb26_fc_line(x1: int, y1: int, x2: int, y2: int,
                  w1: int, h1: int, w2: int, h2: int,
                  color_en: str | None) -> str:
    """Build one aggregated move line of the frame_cursor."""
    cpar = f"color({color_en});" if color_en else ""
    params = (f"sname(frame_cursor);{cpar}position({x1}_{y1})_({x2}_{y2});"
              f"size({w1}x{h1})_({w2}x{h2});bbox({w2}_{h2})")
    subj, secret = _sb26_subject("frame_cursor", color_en)
    if w1 != w2:
        body = (f" moves from ({x1},{y1}) to ({x2},{y2}),"
                f" its width changing from {w1} to {w2}.")
    else:
        body = f" moves from ({x1},{y1}) to ({x2},{y2})."
    return (f"[move]:[frame_cursor]:[{params}]:"
            f"{_sb26_cap(subj)}{body}|{_sb26_cap(secret)}{body}")


def _sb26_collapse_frame_cursor(frame_logs: list) -> list:
    """Fold the per-frame [move]:[frame_cursor] lines into one line per direction.

    The frame_cursor is always one visible sprite; during a lerp it moves a few
    pixels per frame while its width changes. The moves are merged into segments
    with the break rules of default_aggregator (sign reversal / 90-degree turn).
    """
    hits: list = []      # (fi, ei, x1,y1,x2,y2, w1,h1,w2,h2, color)
    for fi, frame in enumerate(frame_logs):
        for ei, entry in enumerate(frame):
            m = _RE_SB26_FC.match(entry)
            if m is None:
                continue
            cm = re.search(r'color\(([^)]*)\)', entry)
            hits.append((fi, ei) + tuple(int(m.group(k)) for k in range(1, 9))
                        + (cm.group(1) if cm else None,))
    if not hits:
        return frame_logs

    def _brk(p, c):
        return (p > 0 and c < 0) or (p < 0 and c > 0) or (p == 0 and c != 0)

    segs: list = []      # [start_hit_index, end_hit_index]
    prev_dir = None
    for k, h in enumerate(hits):
        x1, y1, x2, y2 = h[2], h[3], h[4], h[5]
        d = ((x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1))
        cont = bool(segs)
        if cont:
            ph = hits[segs[-1][1]]
            if (ph[4], ph[5]) != (x1, y1):
                cont = False                      # not continuous (separate jump)
            elif d != (0, 0) and prev_dir not in (None, (0, 0)) and (
                    _brk(prev_dir[0], d[0]) or _brk(prev_dir[1], d[1])):
                cont = False                      # direction changed
        if cont:
            segs[-1][1] = k
        else:
            segs.append([k, k])
        if d != (0, 0):
            prev_dir = d
    keep = {}
    drop = set()
    for a, b in segs:
        ha, hb = hits[a], hits[b]
        keep[(ha[0], ha[1])] = _sb26_fc_line(
            ha[2], ha[3], hb[4], hb[5], ha[6], ha[7], hb[8], hb[9], hb[10])
        for k in range(a, b + 1):
            if k != a:
                drop.add((hits[k][0], hits[k][1]))
    out: list = []
    for fi, frame in enumerate(frame_logs):
        nf: list = []
        for ei, entry in enumerate(frame):
            if (fi, ei) in drop:
                continue
            nf.append(keep.get((fi, ei), entry))
        out.append(nf)
    return out


# Verb packing that keeps the fade [appear]/[disappear] lines from the rule of
# default_aggregator that drops [appear]/[disappear] lines of a (target,
# position) with a [bright] line. As for the color names, the verb is renamed
# before default_aggregator and restored afterwards. In sb26 the lighting of
# the target slot ([bright] state(selected)) and the following fade
# ([disappear] state(fade_out)) are separate moments at the same position, so
# both lines are kept.
_RE_SB26_FADE_VERB = re.compile(
    r'^\[(appear|disappear)\]:(\[[^\]]*\]:\[[^\]]*state\((?:fade_in|fade_out)\)[^\]]*\]:)')
_RE_SB26_FADE_VERB_PACKED = re.compile(r'^\[(appear|disappear)__sb26fade\]:')


def _sb26_pack_fade_verb(entry: str) -> str:
    """Rename the verb of a fade line to `[appear__sb26fade]` / `[disappear__sb26fade]`."""
    return _RE_SB26_FADE_VERB.sub(r'[\1__sb26fade]:\2', entry, count=1)


def _sb26_unpack_fade_verb(entry: str) -> str:
    """Inverse of _sb26_pack_fade_verb."""
    return _RE_SB26_FADE_VERB_PACKED.sub(r'[\1]:', entry, count=1)


def sb26_aggregator(frame_logs: list,
                    fade_vis: dict | None = None) -> list:
    """Action log aggregator of sb26.

    Fold the interior row animation -> fold the frame_cursor moves -> drop the
    wrong-answer flash changes -> fold the background fades -> pack color names
    and fade verbs, run default_aggregator (color chain merge / bright
    suppression / move chain), unpack -> list the colors passed through ->
    fold the per-tile lighting of the top bg_tiles into one line.

    The wrong-answer blink (cursor_box etc. white -> red -> white) is not in the
    [change] lines of the action log; the game always writes a separate
    `[bright]:[wrong_answer_flash]:...state(flash)` line for it.
    """
    frames = _sb26_collapse_rowfill(frame_logs)
    # Fold the per-frame frame_cursor moves into one line per direction
    frames = _sb26_collapse_frame_cursor(frames)
    # Drop the wrong-answer flash (white <-> red), reported by [bright]:[wrong_answer_flash]
    frames = _sb26_drop_flash_change(frames)
    # Fold background-color fades into one [appear]/[disappear] line
    frames = _sb26_collapse_bg_fade(frames, fade_vis)
    packed = [[_sb26_pack_fade_verb(_sb26_pack_colors(e)) for e in fr] for fr in frames]
    agg = [_sb26_unpack_fade_verb(_sb26_unpack_colors(e))
           for e in default_aggregator(packed)]
    # List the colors passed through in merged color fades ("from A through B to C")
    agg = _sb26_apply_color_chains(agg, frames)
    # Fold the per-tile lighting of the top row into one line
    return _sb26_collapse_bg_flash(agg, frames)


# GAME_KNOWLEDGE: description of the game kept in the game source; not sent to the agents or the judges.
GAME_KNOWLEDGE = {
    "title": "SB26 - Subroutine Box Puzzle",
    "description": (
        "Color tile sorting puzzle with nested frame references. "
        "Place color_tiles into slots to match the target_box sequence. "
        "Nested tiles (nested_tile) recurse into sub-frames."
    ),
    "goal": "Match all target_box colors by placing color_tiles in the correct slot order.",
    "actions": {
        "ACTION5": "Confirm / Skip (costs 1 energy)",
        "ACTION6": "Click a color_tile or slot to select/move",
        "ACTION7": "Undo last move",
    },
    "energy": {
        "description": "Displayed as a bar at y=53. Starts at 64. Decreases on each swap or skip.",
        "initial": 64,
        "game_over_condition": "energy reaches 0",
    },
    "sprites": {
        "color_tile":     "A 6x6 single-color tile the player rearranges.",
        "target_box":     "A 6x6 colored box showing the required color at each position.",
        "slot_button":    "A 6x6 slot where a color_tile can be placed.",
        "nested_tile":    "A 6x6 tile that references another frame (recursive).",
        "frame_Nslot":    "A frame holding N slots (N = 1..7).",
        "frame_cursor":   "Cursor frame highlighting the active frame.",
        "slot_cursor_spr":"Cursor highlighting the active slot.",
        "cursor_box":     "Highlight on the currently selected color_tile.",
        "bg_tile":        "8x8 background grid tile.",
        "bracket_box":    "Gray bracket indicating a nested frame reference.",
        "overlay_medium": "Overlay shown when wrong answer (medium size).",
        "overlay_wide":   "Overlay shown when wrong answer (wide size).",
    },
    "levels": [
        {"level": 1, "num_frames": 1, "num_targets": 4, "has_nested": False,
         "description": "4-color sequence, single frame"},
        {"level": 2, "num_frames": 2, "num_targets": 7, "has_nested": True,
         "description": "7-color sequence, two frames with nested reference"},
        {"level": 3, "num_frames": 2, "num_targets": 7, "has_nested": True,
         "description": "7-color sequence with two nested tiles"},
        {"level": 4, "num_frames": 2, "num_targets": 7, "has_nested": True,
         "description": "7-color sequence, mixed frame sizes"},
        {"level": 5, "num_frames": 2, "num_targets": 8, "has_nested": True,
         "description": "8-color sequence, wider board"},
        {"level": 6, "num_frames": 4, "num_targets": 8, "has_nested": True,
         "description": "8-color sequence, four frames"},
        {"level": 7, "num_frames": 3, "num_targets": 7, "has_nested": True,
         "description": "7-color sequence, three-level nesting"},
        {"level": 8, "num_frames": 2, "num_targets": 12, "has_nested": True,
         "description": "12-color sequence with two rows of targets and nested tiles"},
    ],
    "tips": [
        "Read target_box colors left-to-right, top row first.",
        "nested_tile (with inner ring) means the answer sequence recurses into a sub-frame.",
        "Use ACTION7 (undo) to recover from wrong placements before they cost energy.",
        "bracket_box (gray) marks which sub-frame you are currently inside.",
    ],
}

sprites = {
    "selected_highlight": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        name="selected_highlight",
        visible=True,
        collidable=True,
        layer=1,
    ),
    "frame_1slot": Sprite(
        pixels=[
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        ],
        name="frame_1slot",
        visible=True,
        collidable=True,
        tags=["frame"],
    ),
    "frame_2slot": Sprite(
        pixels=[
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        ],
        name="frame_2slot",
        visible=True,
        collidable=True,
        tags=["frame"],
    ),
    "overlay_wide": Sprite(
        pixels=[
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        ],
        name="overlay_wide",
        visible=True,
        collidable=True,
        layer=12,
    ),
    "color_tile": Sprite(
        pixels=[
            [-2, -2, -2, -2, -2, -2],
            [-2, 8, 8, 8, 8, -2],
            [-2, 8, 8, 8, 8, -2],
            [-2, 8, 8, 8, 8, -2],
            [-2, 8, 8, 8, 8, -2],
            [-2, -2, -2, -2, -2, -2],
        ],
        name="color_tile",
        visible=True,
        collidable=True,
        tags=["color_tile", "sys_click"],
        layer=1,
    ),
    "frame_cursor": Sprite(
        pixels=[
            [0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
            [0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0],
        ],
        name="frame_cursor",
        visible=True,
        collidable=True,
        layer=10,
    ),
    "frame_5slot": Sprite(
        pixels=[
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        ],
        name="frame_5slot",
        visible=True,
        collidable=True,
        tags=["frame"],
    ),
    "overlay_medium": Sprite(
        pixels=[
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8],
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        ],
        name="overlay_medium",
        visible=True,
        collidable=True,
        layer=12,
    ),
    "frame_3slot": Sprite(
        pixels=[
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        ],
        name="frame_3slot",
        visible=True,
        collidable=True,
        tags=["frame"],
    ),
    "divider_bar": Sprite(
        pixels=[
            [14, 14],
            [14, 14],
            [14, 14],
            [14, 14],
            [14, 14],
            [14, 14],
            [14, 14],
            [14, 14],
        ],
        name="divider_bar",
        visible=True,
        collidable=False,
        layer=1,
    ),
    "frame_4slot": Sprite(
        pixels=[
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        ],
        name="frame_4slot",
        visible=True,
        collidable=True,
        tags=["frame"],
    ),
    "target_box": Sprite(
        pixels=[
            [8, 8, 8, 8, 8, 8],
            [8, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, 8],
            [8, -1, -1, -1, -1, 8],
            [8, 8, 8, 8, 8, 8],
        ],
        name="target_box",
        visible=True,
        collidable=True,
        layer=1,
    ),
    "slot_button": Sprite(
        pixels=[
            [-2, -2, -2, -2, -2, -2],
            [-2, -2, -2, -2, -2, -2],
            [-2, -2, 2, 2, -2, -2],
            [-2, -2, 2, 2, -2, -2],
            [-2, -2, -2, -2, -2, -2],
            [-2, -2, -2, -2, -2, -2],
        ],
        name="slot_button",
        visible=True,
        collidable=True,
        tags=["slot_button", "sys_click"],
    ),
    "bracket_box": Sprite(
        pixels=[
            [3, 3, 3, 3, 3, 3],
            [3, -1, -1, -1, -1, 3],
            [3, -1, -1, -1, -1, 3],
            [3, -1, -1, -1, -1, 3],
            [3, -1, -1, -1, -1, 3],
            [3, 3, 3, 3, 3, 3],
        ],
        name="bracket_box",
        visible=True,
        collidable=True,
    ),
    "bg_tile": Sprite(
        pixels=[
            [5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5],
        ],
        name="bg_tile",
        visible=True,
        collidable=True,
    ),
    "nested_tile": Sprite(
        pixels=[
            [-2, -2, -2, -2, -2, -2],
            [-2, 8, 8, 8, 8, -2],
            [-2, 8, -2, -2, 8, -2],
            [-2, 8, -2, -2, 8, -2],
            [-2, 8, 8, 8, 8, -2],
            [-2, -2, -2, -2, -2, -2],
        ],
        name="nested_tile",
        visible=True,
        collidable=True,
        tags=["color_tile", "sys_click"],
        layer=1,
    ),
    "frame_6slot": Sprite(
        pixels=[
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        ],
        name="frame_6slot",
        visible=True,
        collidable=True,
        tags=["frame"],
    ),
    "cursor_box": Sprite(
        pixels=[
            [0, 0, 0, 0, 0, 0],
            [0, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, 0],
            [0, -1, -1, -1, -1, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        name="cursor_box",
        visible=True,
        collidable=True,
    ),
    "divider_line": Sprite(
        pixels=[
            [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        ],
        name="divider_line",
        visible=True,
        collidable=True,
    ),
    "frame_7slot": Sprite(
        pixels=[
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 8],
            [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        ],
        name="frame_7slot",
        visible=True,
        collidable=True,
        tags=["frame"],
    ),
}
levels = [
    # Level 1
    Level(
        sprites=[
            sprites["color_tile"].clone().set_position(17, 56).color_remap(None, 14),
            sprites["color_tile"].clone().set_position(25, 56).color_remap(None, 15),
            sprites["color_tile"].clone().set_position(33, 56).color_remap(None, 9),
            sprites["color_tile"].clone().set_position(41, 56).color_remap(None, 11),
            sprites["frame_4slot"].clone().set_position(18, 25),
            sprites["target_box"].clone().set_position(18, 1).color_remap(None, 9),
            sprites["target_box"].clone().set_position(25, 1).color_remap(None, 14),
            sprites["target_box"].clone().set_position(32, 1).color_remap(None, 11),
            sprites["target_box"].clone().set_position(39, 1).color_remap(None, 15),
            sprites["slot_button"].clone().set_position(20, 27),
            sprites["slot_button"].clone().set_position(26, 27),
            sprites["slot_button"].clone().set_position(32, 27),
            sprites["slot_button"].clone().set_position(38, 27),
            sprites["bg_tile"].clone().set_position(17, 0),
            sprites["bg_tile"].clone().set_position(24, 0),
            sprites["bg_tile"].clone().set_position(31, 0),
            sprites["bg_tile"].clone().set_position(38, 0),
            sprites["divider_line"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
    ),
    # Level 2
    Level(
        sprites=[
            sprites["color_tile"].clone().set_position(8, 56).color_remap(None, 8),
            sprites["color_tile"].clone().set_position(15, 56).color_remap(None, 15),
            sprites["color_tile"].clone().set_position(22, 56).color_remap(None, 14),
            sprites["color_tile"].clone().set_position(29, 56).color_remap(None, 12),
            sprites["color_tile"].clone().set_position(36, 56).color_remap(None, 6),
            sprites["color_tile"].clone().set_position(43, 56).color_remap(None, 9),
            sprites["color_tile"].clone().set_position(50, 56).color_remap(None, 11),
            sprites["divider_bar"].clone().set_position(34, 24),
            sprites["frame_4slot"].clone().set_position(18, 18),
            sprites["frame_4slot"].clone().set_position(18, 32).color_remap(None, 14),
            sprites["target_box"].clone().set_position(8, 1).color_remap(None, 12),
            sprites["target_box"].clone().set_position(15, 1).color_remap(None, 15),
            sprites["target_box"].clone().set_position(22, 1).color_remap(None, 8),
            sprites["target_box"].clone().set_position(29, 1).color_remap(None, 9),
            sprites["target_box"].clone().set_position(36, 1).color_remap(None, 14),
            sprites["target_box"].clone().set_position(43, 1).color_remap(None, 11),
            sprites["target_box"].clone().set_position(50, 1).color_remap(None, 6),
            sprites["slot_button"].clone().set_position(20, 20),
            sprites["slot_button"].clone().set_position(26, 20),
            sprites["slot_button"].clone().set_position(38, 20),
            sprites["slot_button"].clone().set_position(20, 34),
            sprites["slot_button"].clone().set_position(26, 34),
            sprites["slot_button"].clone().set_position(38, 34),
            sprites["slot_button"].clone().set_position(32, 34),
            sprites["bg_tile"].clone().set_position(7, 0),
            sprites["bg_tile"].clone().set_position(14, 0),
            sprites["bg_tile"].clone().set_position(21, 0),
            sprites["bg_tile"].clone().set_position(28, 0),
            sprites["bg_tile"].clone().set_position(35, 0),
            sprites["bg_tile"].clone().set_position(42, 0),
            sprites["bg_tile"].clone().set_position(49, 0),
            sprites["nested_tile"].clone().set_position(32, 20).color_remap(None, 14),
            sprites["divider_line"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
    ),
    # Level 3
    Level(
        sprites=[
            sprites["frame_2slot"].clone().set_position(15, 31).color_remap(None, 14),
            sprites["frame_2slot"].clone().set_position(33, 31).color_remap(None, 9),
            sprites["color_tile"].clone().set_position(50, 56).color_remap(None, 8),
            sprites["color_tile"].clone().set_position(22, 56).color_remap(None, 15),
            sprites["color_tile"].clone().set_position(15, 56).color_remap(None, 14),
            sprites["color_tile"].clone().set_position(8, 56).color_remap(None, 12),
            sprites["color_tile"].clone().set_position(43, 56).color_remap(None, 6),
            sprites["color_tile"].clone().set_position(36, 56).color_remap(None, 9),
            sprites["color_tile"].clone().set_position(29, 56).color_remap(None, 11),
            sprites["frame_5slot"].clone().set_position(15, 19),
            sprites["target_box"].clone().set_position(15, 1).color_remap(None, 14),
            sprites["target_box"].clone().set_position(22, 1).color_remap(None, 15),
            sprites["target_box"].clone().set_position(29, 1).color_remap(None, 11),
            sprites["target_box"].clone().set_position(36, 1).color_remap(None, 6),
            sprites["target_box"].clone().set_position(43, 1).color_remap(None, 9),
            sprites["target_box"].clone().set_position(8, 1).color_remap(None, 8),
            sprites["target_box"].clone().set_position(50, 1).color_remap(None, 12),
            sprites["slot_button"].clone().set_position(29, 21),
            sprites["slot_button"].clone().set_position(17, 33),
            sprites["slot_button"].clone().set_position(23, 33),
            sprites["slot_button"].clone().set_position(35, 33),
            sprites["slot_button"].clone().set_position(41, 33),
            sprites["slot_button"].clone().set_position(17, 21),
            sprites["slot_button"].clone().set_position(41, 21),
            sprites["bg_tile"].clone().set_position(14, 0),
            sprites["bg_tile"].clone().set_position(21, 0),
            sprites["bg_tile"].clone().set_position(28, 0),
            sprites["bg_tile"].clone().set_position(35, 0),
            sprites["bg_tile"].clone().set_position(42, 0),
            sprites["bg_tile"].clone().set_position(7, 0),
            sprites["bg_tile"].clone().set_position(49, 0),
            sprites["nested_tile"].clone().set_position(23, 21).color_remap(None, 14),
            sprites["nested_tile"].clone().set_position(35, 21).color_remap(None, 9),
            sprites["divider_line"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
    ),
    # Level 4
    Level(
        sprites=[
            sprites["color_tile"].clone().set_position(29, 56).color_remap(None, 8),
            sprites["color_tile"].clone().set_position(15, 56).color_remap(None, 6),
            sprites["color_tile"].clone().set_position(36, 56).color_remap(None, 15),
            sprites["color_tile"].clone().set_position(22, 56).color_remap(None, 12),
            sprites["color_tile"].clone().set_position(8, 56).color_remap(None, 11),
            sprites["color_tile"].clone().set_position(23, 34).color_remap(None, 14),
            sprites["color_tile"].clone().set_position(43, 56).color_remap(None, 9),
            sprites["frame_5slot"].clone().set_position(15, 18),
            sprites["frame_3slot"].clone().set_position(21, 32).color_remap(None, 14),
            sprites["target_box"].clone().set_position(8, 1).color_remap(None, 11),
            sprites["target_box"].clone().set_position(15, 1).color_remap(None, 8),
            sprites["target_box"].clone().set_position(22, 1).color_remap(None, 14),
            sprites["target_box"].clone().set_position(29, 1).color_remap(None, 9),
            sprites["target_box"].clone().set_position(36, 1).color_remap(None, 6),
            sprites["target_box"].clone().set_position(43, 1).color_remap(None, 12),
            sprites["target_box"].clone().set_position(50, 1).color_remap(None, 15),
            sprites["slot_button"].clone().set_position(17, 20),
            sprites["slot_button"].clone().set_position(23, 20),
            sprites["slot_button"].clone().set_position(35, 20),
            sprites["slot_button"].clone().set_position(41, 20),
            sprites["slot_button"].clone().set_position(29, 20),
            sprites["slot_button"].clone().set_position(29, 34),
            sprites["slot_button"].clone().set_position(35, 34),
            sprites["bg_tile"].clone().set_position(7, 0),
            sprites["bg_tile"].clone().set_position(14, 0),
            sprites["bg_tile"].clone().set_position(21, 0),
            sprites["bg_tile"].clone().set_position(28, 0),
            sprites["bg_tile"].clone().set_position(35, 0),
            sprites["bg_tile"].clone().set_position(42, 0),
            sprites["bg_tile"].clone().set_position(49, 0),
            sprites["nested_tile"].clone().set_position(50, 56).color_remap(None, 14),
            sprites["divider_line"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
    ),
    # Level 5
    Level(
        sprites=[
            sprites["color_tile"].clone().set_position(39, 56).color_remap(None, 14),
            sprites["color_tile"].clone().set_position(25, 56).color_remap(None, 8),
            sprites["color_tile"].clone().set_position(32, 56).color_remap(None, 11),
            sprites["color_tile"].clone().set_position(18, 56).color_remap(None, 8),
            sprites["color_tile"].clone().set_position(11, 56).color_remap(None, 6),
            sprites["color_tile"].clone().set_position(4, 56).color_remap(None, 15),
            sprites["frame_5slot"].clone().set_position(15, 18),
            sprites["frame_3slot"].clone().set_position(21, 32).color_remap(None, 9),
            sprites["target_box"].clone().set_position(1, 1).color_remap(None, 6),
            sprites["target_box"].clone().set_position(8, 1).color_remap(None, 14),
            sprites["target_box"].clone().set_position(50, 1).color_remap(None, 11),
            sprites["target_box"].clone().set_position(15, 1).color_remap(None, 8),
            sprites["target_box"].clone().set_position(22, 1).color_remap(None, 8),
            sprites["target_box"].clone().set_position(29, 1).color_remap(None, 14),
            sprites["target_box"].clone().set_position(36, 1).color_remap(None, 8),
            sprites["target_box"].clone().set_position(43, 1).color_remap(None, 8),
            sprites["target_box"].clone().set_position(57, 1).color_remap(None, 15),
            sprites["slot_button"].clone().set_position(17, 20),
            sprites["slot_button"].clone().set_position(23, 20),
            sprites["slot_button"].clone().set_position(29, 20),
            sprites["slot_button"].clone().set_position(29, 34),
            sprites["slot_button"].clone().set_position(23, 34),
            sprites["slot_button"].clone().set_position(35, 20),
            sprites["slot_button"].clone().set_position(35, 34),
            sprites["slot_button"].clone().set_position(41, 20),
            sprites["bg_tile"].clone(),
            sprites["bg_tile"].clone().set_position(7, 0),
            sprites["bg_tile"].clone().set_position(49, 0),
            sprites["bg_tile"].clone().set_position(14, 0),
            sprites["bg_tile"].clone().set_position(21, 0),
            sprites["bg_tile"].clone().set_position(28, 0),
            sprites["bg_tile"].clone().set_position(35, 0),
            sprites["bg_tile"].clone().set_position(42, 0),
            sprites["bg_tile"].clone().set_position(56, 0),
            sprites["nested_tile"].clone().set_position(46, 56).color_remap(None, 9),
            sprites["nested_tile"].clone().set_position(53, 56).color_remap(None, 9),
            sprites["divider_line"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
    ),
    # Level 6
    Level(
        sprites=[
            sprites["color_tile"].clone().set_position(36, 56).color_remap(None, 15),
            sprites["color_tile"].clone().set_position(29, 56).color_remap(None, 6),
            sprites["color_tile"].clone().set_position(22, 56).color_remap(None, 11),
            sprites["color_tile"].clone().set_position(36, 20).color_remap(None, 14),
            sprites["color_tile"].clone().set_position(10, 34).color_remap(None, 9),
            sprites["color_tile"].clone().set_position(36, 34).color_remap(None, 12),
            sprites["color_tile"].clone().set_position(15, 56).color_remap(None, 15),
            sprites["color_tile"].clone().set_position(8, 56).color_remap(None, 6),
            sprites["color_tile"].clone().set_position(1, 56).color_remap(None, 11),
            sprites["frame_3slot"].clone().set_position(8, 18),
            sprites["frame_3slot"].clone().set_position(34, 18).color_remap(None, 14),
            sprites["frame_3slot"].clone().set_position(8, 32).color_remap(None, 9),
            sprites["frame_3slot"].clone().set_position(34, 32).color_remap(None, 12),
            sprites["target_box"].clone().set_position(1, 1).color_remap(None, 9),
            sprites["target_box"].clone().set_position(8, 1).color_remap(None, 11),
            sprites["target_box"].clone().set_position(15, 1).color_remap(None, 11),
            sprites["target_box"].clone().set_position(22, 1).color_remap(None, 12),
            sprites["target_box"].clone().set_position(29, 1).color_remap(None, 15),
            sprites["target_box"].clone().set_position(36, 1).color_remap(None, 15),
            sprites["target_box"].clone().set_position(43, 1).color_remap(None, 14),
            sprites["target_box"].clone().set_position(50, 1).color_remap(None, 6),
            sprites["target_box"].clone().set_position(57, 1).color_remap(None, 6),
            sprites["slot_button"].clone().set_position(10, 20),
            sprites["slot_button"].clone().set_position(16, 20),
            sprites["slot_button"].clone().set_position(22, 20),
            sprites["slot_button"].clone().set_position(48, 20),
            sprites["slot_button"].clone().set_position(22, 34),
            sprites["slot_button"].clone().set_position(48, 34),
            sprites["slot_button"].clone().set_position(42, 20),
            sprites["slot_button"].clone().set_position(42, 34),
            sprites["slot_button"].clone().set_position(16, 34),
            sprites["bg_tile"].clone(),
            sprites["bg_tile"].clone().set_position(7, 0),
            sprites["bg_tile"].clone().set_position(14, 0),
            sprites["bg_tile"].clone().set_position(21, 0),
            sprites["bg_tile"].clone().set_position(28, 0),
            sprites["bg_tile"].clone().set_position(35, 0),
            sprites["bg_tile"].clone().set_position(42, 0),
            sprites["bg_tile"].clone().set_position(49, 0),
            sprites["bg_tile"].clone().set_position(56, 0),
            sprites["nested_tile"].clone().set_position(43, 56).color_remap(None, 14),
            sprites["nested_tile"].clone().set_position(50, 56).color_remap(None, 9),
            sprites["nested_tile"].clone().set_position(57, 56).color_remap(None, 12),
            sprites["divider_line"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
    ),
    # Level 7
    Level(
        sprites=[
            sprites["color_tile"].clone().set_position(39, 56).color_remap(None, 14),
            sprites["color_tile"].clone().set_position(25, 56).color_remap(None, 14),
            sprites["color_tile"].clone().set_position(18, 56).color_remap(None, 8),
            sprites["color_tile"].clone().set_position(29, 40).color_remap(None, 11),
            sprites["color_tile"].clone().set_position(11, 56).color_remap(None, 9),
            sprites["color_tile"].clone().set_position(4, 56).color_remap(None, 8),
            sprites["color_tile"].clone().set_position(32, 56).color_remap(None, 9),
            sprites["frame_3slot"].clone().set_position(21, 25).color_remap(None, 9),
            sprites["frame_3slot"].clone().set_position(21, 38).color_remap(None, 14),
            sprites["frame_3slot"].clone().set_position(21, 12).color_remap(None, 8),
            sprites["target_box"].clone().set_position(8, 1).color_remap(None, 8),
            sprites["target_box"].clone().set_position(15, 1).color_remap(None, 9),
            sprites["target_box"].clone().set_position(22, 1).color_remap(None, 14),
            sprites["target_box"].clone().set_position(29, 1).color_remap(None, 11),
            sprites["target_box"].clone().set_position(36, 1).color_remap(None, 14),
            sprites["target_box"].clone().set_position(43, 1).color_remap(None, 9),
            sprites["target_box"].clone().set_position(50, 1).color_remap(None, 8),
            sprites["slot_button"].clone().set_position(23, 14),
            sprites["slot_button"].clone().set_position(29, 14),
            sprites["slot_button"].clone().set_position(23, 27),
            sprites["slot_button"].clone().set_position(23, 40),
            sprites["slot_button"].clone().set_position(29, 27),
            sprites["slot_button"].clone().set_position(35, 14),
            sprites["slot_button"].clone().set_position(35, 27),
            sprites["slot_button"].clone().set_position(35, 40),
            sprites["bg_tile"].clone().set_position(7, 0),
            sprites["bg_tile"].clone().set_position(14, 0),
            sprites["bg_tile"].clone().set_position(21, 0),
            sprites["bg_tile"].clone().set_position(28, 0),
            sprites["bg_tile"].clone().set_position(35, 0),
            sprites["bg_tile"].clone().set_position(42, 0),
            sprites["bg_tile"].clone().set_position(49, 0),
            sprites["nested_tile"].clone().set_position(46, 56).color_remap(None, 14),
            sprites["nested_tile"].clone().set_position(53, 56).color_remap(None, 9),
            sprites["divider_line"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
    ),
    # Level 8
    Level(
        sprites=[
            sprites["color_tile"].clone().set_position(39, 56).color_remap(None, 14),
            sprites["color_tile"].clone().set_position(25, 56).color_remap(None, 8),
            sprites["color_tile"].clone().set_position(32, 56).color_remap(None, 9),
            sprites["color_tile"].clone().set_position(18, 56).color_remap(None, 12),
            sprites["color_tile"].clone().set_position(11, 56).color_remap(None, 11),
            sprites["color_tile"].clone().set_position(4, 56).color_remap(None, 15),
            sprites["frame_4slot"].clone().set_position(18, 22),
            sprites["frame_4slot"].clone().set_position(18, 36).color_remap(None, 9),
            sprites["target_box"].clone().set_position(11, 1).color_remap(None, 8),
            sprites["target_box"].clone().set_position(18, 1).color_remap(None, 11),
            sprites["target_box"].clone().set_position(25, 1).color_remap(None, 12),
            sprites["target_box"].clone().set_position(32, 1).color_remap(None, 9),
            sprites["target_box"].clone().set_position(39, 1).color_remap(None, 14),
            sprites["target_box"].clone().set_position(46, 1).color_remap(None, 15),
            sprites["target_box"].clone().set_position(11, 8).color_remap(None, 8),
            sprites["target_box"].clone().set_position(18, 8).color_remap(None, 11),
            sprites["target_box"].clone().set_position(25, 8).color_remap(None, 12),
            sprites["target_box"].clone().set_position(32, 8).color_remap(None, 9),
            sprites["target_box"].clone().set_position(39, 8).color_remap(None, 14),
            sprites["target_box"].clone().set_position(46, 8).color_remap(None, 15),
            sprites["slot_button"].clone().set_position(20, 24),
            sprites["slot_button"].clone().set_position(26, 24),
            sprites["slot_button"].clone().set_position(32, 24),
            sprites["slot_button"].clone().set_position(26, 38),
            sprites["slot_button"].clone().set_position(20, 38),
            sprites["slot_button"].clone().set_position(38, 24),
            sprites["slot_button"].clone().set_position(38, 38),
            sprites["slot_button"].clone().set_position(32, 38),
            sprites["bg_tile"].clone().set_position(10, 0),
            sprites["bg_tile"].clone().set_position(17, 0),
            sprites["bg_tile"].clone().set_position(24, 0),
            sprites["bg_tile"].clone().set_position(31, 0),
            sprites["bg_tile"].clone().set_position(38, 0),
            sprites["bg_tile"].clone().set_position(45, 0),
            sprites["bg_tile"].clone().set_position(10, 7),
            sprites["bg_tile"].clone().set_position(17, 7),
            sprites["bg_tile"].clone().set_position(24, 7),
            sprites["bg_tile"].clone().set_position(31, 7),
            sprites["bg_tile"].clone().set_position(38, 7),
            sprites["bg_tile"].clone().set_position(45, 7),
            sprites["nested_tile"].clone().set_position(46, 56).color_remap(None, 8),
            sprites["nested_tile"].clone().set_position(53, 56).color_remap(None, 9),
            sprites["divider_line"].clone().set_position(0, 53),
        ],
        grid_size=(64, 64),
    ),
]
BACKGROUND_COLOR = 4
PADDING_COLOR = 3
DIVIDER_Y       = 53   # row index of energy bar / divider line
COLOR_ENERGY_FILL = 2  # red: fill color for energy bar
COLOR_ENERGY_BG   = 3  # green: background color for energy bar
COLOR_BLACK       = 0  # black: used as "empty" / transparent-ish
SLOT_SPACING      = 6  # pixel spacing between slots within a frame
UNUSED_0          = 0  # unused variable
COLOR_BRACKET     = 3  # green: bracket highlight color
COLOR_GRAY        = 8  # azure/gray: flash / error highlight color
COLOR_CURSOR      = 5  # gray: cursor / selected highlight color


class EnergyBarDisplay(RenderableUserDisplay):
    def __init__(self, game: "Sb26") -> None:
        self.game = game

    def render_interface(self, frame: np.ndarray) -> np.ndarray:
        """Render the energy bar at row DIVIDER_Y across the full width."""
        energy_ratio = self.game.energy / self.game.initial_energy
        bar_width = math.ceil(frame.shape[1] * energy_ratio)
        frame[DIVIDER_Y, :] = COLOR_ENERGY_BG
        frame[DIVIDER_Y, 0:bar_width] = COLOR_ENERGY_FILL
        return frame


class Sb26(ARCBaseGame):
    def __init__(self) -> None:
        camera = Camera(
            background=BACKGROUND_COLOR,
            letter_box=PADDING_COLOR,
            interfaces=[EnergyBarDisplay(self)],
        )
        # Action logs (reset each step)
        # ActionLogState holds the log buffers and the event flags.
        # super().__init__() calls set_level(0) -> on_set_level(), which ends with
        # _emit_initial_layout() -> _set_event(), so it is created first.
        # The sb26 aggregator (built on default_aggregator) is used; see sb26_aggregator.
        # Colors the anchor (bracket_box) actually drew during the action.
        # key = "dx_dy" (display position) / value = set of color names. Used by _compose_summary.
        self._anchor_seen: dict[str, set] = {}
        # Color the anchor drew just before it was hidden: id(spr) -> color name.
        # Popped when it is revealed; a changed color is added to the revealed line.
        # An anchor can stay hidden across actions, so reset_logs does not clear it.
        self._anchor_hidden_color: dict[int, str | None] = {}
        # For each [change] line of a background-color fade, whether the sprite was
        # actually visible (result of _sprite_shown). Used by _sb26_collapse_bg_fade
        # to decide the conversion to [appear]/[disappear].
        # key = (frame_idx, sname, "dx_dy", from_color, to_color) / value = bool
        self._fade_vis: dict[tuple, bool] = {}
        self._log_state = ActionLogState(aggregator=self._aggregate_action_log,
                                         post_process=self._compose_summary)
        super().__init__(game_id="sb26", levels=levels, camera=camera, available_actions=[5, 6, 7])
        # Per-frame logs (appended each frame)
        self._frame_sprite_log:       list[list[dict]] = []
        self._frame_nonsprite_log:    list[list[dict]] = []

    def on_set_level(self, level: Level) -> None:
        self._anchor_hidden_color = {}
        self._levels[self._current_level_index] = self._clean_levels[self._current_level_index].clone()
        self.initial_energy = 64
        self.energy = self.initial_energy
        self.current_level.remove_sprite(self.current_level.get_sprites_by_name("divider_line")[0])
        self.frames = self.current_level.get_sprites_by_tag("frame")
        self.frames.sort(key=lambda spr: (spr.y, spr.x))
        self.frame_slots: dict[Sprite, list[Sprite]] = {}
        self.targets = self.current_level.get_sprites_by_name("target_box")
        self.targets.sort(key=lambda spr: (spr.y, spr.x))
        self.color_tiles = self.current_level.get_sprites_by_tag("color_tile")
        for tile in self.color_tiles:
            if tile.y > DIVIDER_Y:
                # Color tile is in the staging area -> create a hidden slot beneath it
                slot = sprites["slot_button"].clone().set_position(tile.x, tile.y).set_visible(False)
                self.current_level.add_sprite(slot)
            else:
                # Color tile is in the frame area -> remove click target (player can't pick these up)
                tile.tags.remove("sys_click")
        self.slot_buttons = self.current_level.get_sprites_by_tag("slot_button")
        self.selected_tile: Sprite | None = None
        self.cursor_boxes = [sprites["cursor_box"].clone() for i in range(2)]
        for i, frame_spr in enumerate(self.cursor_boxes):
            frame_spr.color_remap(None, BACKGROUND_COLOR).set_position(-10, -10).set_layer(1 - i)
            self.current_level.add_sprite(frame_spr)
        self.swap_anim_timer = -1
        self.frame_cursor_spr = sprites["frame_cursor"].clone()
        self._reposition_frame(self.frame_cursor_spr, self.frames[0], self.frames[0], 0)
        self.current_level.add_sprite(self.frame_cursor_spr)
        self.slot_cursor_spr = sprites["cursor_box"].clone().set_layer(10)
        self.slot_cursor_spr.color_remap(None, BACKGROUND_COLOR).set_visible(False)
        self.current_level.add_sprite(self.slot_cursor_spr)
        self.delay_timer = 0
        self.frame_stack: list[tuple[Sprite, int]] = []
        self.bracket_trail: list[Sprite] = []
        self.is_backtracking = False
        self.target_idx = 0
        self.answer_cursor_spr = sprites["selected_highlight"].clone().color_remap(None, COLOR_CURSOR).set_layer(10)
        self.current_level.add_sprite(self.answer_cursor_spr.set_position(-100, -100))
        self.flash_timer = -1
        self.color_anim_targets: dict[Sprite, int] = {}
        self.lerp_queue: list[tuple[Sprite, Sprite, Sprite]] = []
        self.lerp_timer = -1
        self.lerp_duration = 6
        blank_pixels = [[-1 for _ in range(64)] for _ in range(64)]
        self.snapshot_sprite = Sprite(pixels=blank_pixels, visible=False, collidable=False, name="snapshot_overlay")
        self.current_level.add_sprite(self.snapshot_sprite)
        self.hidden_sprites: list[Sprite] = []
        # IDs of sprites whose visibility was changed by _toggle_game_view in this step.
        # Showing / hiding the snapshot does not change what is seen, so no
        # appear/disappear lines are written for them.
        self._toggle_hidden_ids_this_step: set[int] = set()
        # Set in the frame of the wrong-answer cleanup in which the frame_cursor has
        # faded to the background color and is placed back at its start position.
        # That frame is not a continuous move, so no [move] is written.
        self._fc_reset_jump = False
        self.reveal_anim_timer = -1
        self.cleanup_anim_timer = -1
        self.win_anim_timer = -1
        self.bg_tiles = self.current_level.get_sprites_by_name("bg_tile")
        self.wrong_anim_timer = -1
        overlay_name = "overlay_medium" if len(self.targets) < 12 else "overlay_wide"
        self.wrong_overlay_spr = sprites[overlay_name].clone().set_visible(False)
        self.current_level.add_sprite(self.wrong_overlay_spr)
        self.undo_history: list[list[tuple[Sprite, int, int, bool]]] = []
        # Logical bright state of the cursor sprites (id(spr) -> "on" | "off").
        # _emit_diff_and_frame_logs writes off/selected only when the state changes,
        # so intermediate fade colors do not flicker.
        self._cursor_bright_state: dict[int, str] = {}
        # Cursors that are already visible start as "on"
        for spr in self.current_level.get_sprites():
            if any(spr.name.startswith(p) for p in ("cursor_box", "frame_cursor", "selected_highlight")):
                if spr.is_visible and int(spr.pixels[0, 0]) != BACKGROUND_COLOR:
                    self._cursor_bright_state[id(spr)] = "on"
        self._emit_initial_layout()
        self._save_state()

    # [layout] lines (initial placement)
    def _emit_initial_layout(self) -> None:
        """Declare the placement of the key sprites at the start of the level as [layout] lines.

        Always called at the end of on_set_level (no flag is read); the wrapper
        removes the lines from the action log when the layout option is off.

        Only the items needed to solve the puzzle are listed:
          piece  : color tiles the player rearranges
          slot   : slots where a tile can be placed
          frame  : frames that give the order of the slots
          target : reference boxes (no tag, found by name)
          energy : remaining energy bar (nonsprite)
        The background (bg_tile) and the cursors (cursor_box / frame_cursor /
        selected_highlight) are not listed.
        """
        _layout_rows: list[dict] = []

        # Sprites found by tag
        for _tag, _role in (
            ("color_tile",  "piece"),
            ("slot_button", "slot"),
            ("frame",       "frame"),
        ):
            for _spr in self.current_level.get_sprites_by_tag(_tag):
                if not _spr.is_visible:
                    continue
                _dx, _dy, _dw, _dh = self._to_display_bbox(_spr)
                _layout_rows.append({
                    "role":    _role,
                    "sname":   _spr.name,
                    "dx":      _dx, "dy": _dy,
                    "dw":      _dw, "dh": _dh,
                })

        # target_box has no tag (found by name)
        for _spr in self.current_level.get_sprites_by_name("target_box"):
            if not _spr.is_visible:
                continue
            _dx, _dy, _dw, _dh = self._to_display_bbox(_spr)
            _layout_rows.append({
                "role":    "target",
                "sname":   _spr.name,
                "dx":      _dx, "dy": _dy,
                "dw":      _dw, "dh": _dh,
            })

        # Energy bar (nonsprite; x/y/width/height are already 64x64 display coordinates)
        try:
            _ns_status = self.get_nonsprite_status() or []
        except Exception:
            _ns_status = []
        for _ns in _ns_status:
            if _ns.get("name") != "energy_bar":
                continue
            _layout_rows.append({
                "role":    "energy",
                "sname":   "energy_bar",
                "dx":      int(_ns.get("x", 0)),
                "dy":      int(_ns.get("y", 0)),
                "dw":      int(_ns.get("width", 0)),
                "dh":      int(_ns.get("height", 0)),
            })

        if _layout_rows:
            self._set_event("initial_layout", _layout_rows)

    def step(self) -> None:
        # Reset per-step action log
        self.action_log    = []

        if self.action.id not in [
            GameAction.ACTION5,
            GameAction.ACTION6,
            GameAction.ACTION7,
        ]:
            self.complete_action()
            return

        # Before-snapshot for diff detection
        # pixels_bytes: detects color changes (color_remap / in-place pixel writes)
        # pixels_top_left: bright on/off of the cursors (off at the background color)
        # display_bbox: tight visible bbox (dx, dy, dw, dh) as in _to_display_bbox(spr),
        # so that FROM and TO positions agree for sprites with transparent padding
        # such as color_tile.
        _before = {
            id(spr): {
                "x": spr.x, "y": spr.y,
                "width": spr.width, "height": spr.height,
                "visible": spr.is_visible, "name": spr.name,
                "pixels_bytes": spr.pixels.tobytes(),
                "pixels_top_left": int(spr.pixels[0, 0]),
                "primary_color": self._primary_color_name(spr.pixels),
                # color name only when the visible pixels have one color
                "uniform_color": self._uniform_color_name(spr.pixels),
                "display_bbox": self._to_display_bbox(spr),
            }
            for spr in self.current_level.get_sprites()
        }
        # For the anchor (bracket_box) also record whether it was shown / covered,
        # used to write it as hidden / revealed (the check scans all sprites, so it
        # is limited to bracket_box).
        for _spr in self.current_level.get_sprites():
            if _spr.name != "bracket_box":
                continue
            _shown, _cov, _own, _vbb = self._sprite_shown(_spr)
            _before[id(_spr)]["shown"]       = _shown
            _before[id(_spr)]["covered"]     = _cov
            _before[id(_spr)]["cover_owner"] = _own
            _before[id(_spr)]["shown_bbox"]  = _vbb
        _before_energy = self.energy
        # color_anim_targets before the animation tick, for the bright intent of the
        # cursors (an entry is deleted when it reaches its target in the tick)
        self._before_anim_targets: dict[int, int] = {
            id(spr): tgt for spr, tgt in self.color_anim_targets.items()
        }
        # Sprites in a continuous lerp move (written as [move] by the diff).
        # lerp_queue is cleared when the lerp ends, so it is captured before the tick.
        self._before_lerp_ids: set[int] = {id(s) for s, _, _ in self.lerp_queue}
        # Clear the sprite IDs changed by _toggle_game_view in this step
        self._toggle_hidden_ids_this_step = set()
        # The frame_cursor jump back to its start position is checked per step
        self._fc_reset_jump = False

        # Animate color transitions (each sprite steps one color value toward its target)
        if len(self.color_anim_targets) > 0:
            for sprite, target_color in list(self.color_anim_targets.items()):
                color = sprite.pixels[0, 0] + np.sign(target_color - sprite.pixels[0, 0])
                sprite.color_remap(None, color)
                if color == target_color:
                    del self.color_anim_targets[sprite]
        if self.wrong_anim_timer >= 0:
            blink = self.wrong_anim_timer // 3 % 2
            self.wrong_overlay_spr.set_visible(blink == 0)
            self.wrong_anim_timer += 1
            if self.wrong_anim_timer >= 18:
                self.wrong_anim_timer = -1
                self.cleanup_anim_timer = 0
            self._emit_diff_and_frame_logs(_before, _before_energy)
            return
        if self.win_anim_timer >= 0:
            self.win_anim_timer += 1
            if self.win_anim_timer > 15:
                self.win_anim_timer = -1
                self.complete_action()
                self.next_level()
            self._emit_diff_and_frame_logs(_before, _before_energy)
            return
        if self.reveal_anim_timer >= 0:
            row_i = self.reveal_anim_timer % 4
            cur_frame, slot_idx = self.frame_stack[-1]
            target = self.targets[self.target_idx]
            color = COLOR_BLACK if self.reveal_anim_timer < 4 else target.pixels[0, 0]
            # Pixel values before the write (for the "from" color)
            before_pixels = [
                int(spr.pixels[row_i + 1, 1])  # representative interior cell
                for spr in (target, self.frame_slots[cur_frame][slot_idx])
            ]
            for sprite in (target, self.frame_slots[cur_frame][slot_idx]):
                sprite.pixels[row_i + 1, 1:-1] = color
            # Explicit log of the row-by-row interior painting (the border color
            # dominates, so _primary_color_name does not see it; [change]:color is
            # written here).
            # First half (timer<4): covered with COLOR_BLACK (palette 0, drawn white)
            # Second half (timer>=4): white -> painted with the target's border color (answer shown)
            after_name = COLOR_PALETTE.get(int(color), f"color{int(color)}")
            phase_en = "covers" if self.reveal_anim_timer < 4 else "reveals"
            for sprite, before_px in zip(
                (target, self.frame_slots[cur_frame][slot_idx]),
                before_pixels,
            ):
                if not sprite.is_visible:
                    continue
                # A transparent (-1) interior shows the black backing (palette 5),
                # not the screen background BACKGROUND_COLOR=4 (dark gray).
                resolved_before = 5 if before_px == -1 else before_px
                before_name = COLOR_PALETTE.get(resolved_before, f"color{resolved_before}")
                dx, dy, dw, dh = self._to_display_bbox(sprite)
                self.action_log.append(
                    f"[change]:[{sprite.name}]:[sname({sprite.name});color({before_name})_({after_name});position({dx}_{dy});bbox({dw}_{dh})]:"
                    f"{sprite.name} at ({dx},{dy}) {phase_en} interior row {row_i+1} from the top: {before_name} to {after_name}."
                    f"|The Object at ({dx},{dy}) {phase_en} interior row {row_i+1} from the top: {before_name} to {after_name}."
                )
            self.reveal_anim_timer += 1
            if self.reveal_anim_timer == 8:
                self.reveal_anim_timer = -1
                self.delay_timer = 5
            self._emit_diff_and_frame_logs(_before, _before_energy)
            return
        if self.cleanup_anim_timer >= 0:
            row_i = min(self.cleanup_anim_timer, 3)
            for target in self.targets:
                before_px = int(target.pixels[row_i + 1, 1])
                target.pixels[row_i + 1, 1:-1] = -1
                # As for the reveal, the clearing of a painted interior row is logged.
                if target.is_visible and before_px != -1:
                    before_name = COLOR_PALETTE.get(before_px, f"color{before_px}")
                    # A cleared (-1) row shows the black backing (palette 5), not
                    # the screen background BACKGROUND_COLOR=4.
                    after_name = COLOR_PALETTE[5]
                    dx, dy, dw, dh = self._to_display_bbox(target)
                    self.action_log.append(
                        f"[change]:[{target.name}]:[sname({target.name});color({before_name})_({after_name});position({dx}_{dy});bbox({dw}_{dh})]:"
                        f"{target.name} at ({dx},{dy}) clears interior row {row_i+1} from the top: {before_name} to {after_name}."
                        f"|Interior row {row_i+1} from the top of the Object at ({dx},{dy}) changes from {before_name} to {after_name}."
                    )
            if self.frame_cursor_spr.pixels[0, 0] == BACKGROUND_COLOR:
                # The frame has faded to the background color and is no longer seen;
                # it is placed at its start position and lights up again there. This
                # is not a continuous move, so no [move] is written for this frame.
                self._fc_reset_jump = True
                self._reposition_frame(self.frame_cursor_spr, self.frames[0], self.frames[0], 0)
                self.frame_cursor_spr.color_remap(None, BACKGROUND_COLOR - 1)
                self.color_anim_targets[self.frame_cursor_spr] = COLOR_BLACK
            self.cleanup_anim_timer += 1
            if self.cleanup_anim_timer >= 8:
                self.cleanup_anim_timer = -1
                for bracket in self.bracket_trail:
                    self.current_level.remove_sprite(bracket)
                self.bracket_trail.clear()
                self.slot_cursor_spr.set_visible(False)
                self._toggle_game_view(False)
                self.complete_action()
                if self.energy == 0:
                    self.lose()
                    self._set_event("gameover", {
                        "en": "[gameover]:[game]:[]:The light gray step bar at y=53 is fully depleted and the game ends.|The Object at y=53 is fully depleted and the game ends.",
                    })
            self._emit_diff_and_frame_logs(_before, _before_energy)
            return
        if self.flash_timer >= 0:
            blink = self.flash_timer // 3 % 2
            color = COLOR_GRAY if blink == 0 else COLOR_BLACK
            self.slot_cursor_spr.color_remap(None, color)
            self.answer_cursor_spr.color_remap(None, color)
            self.flash_timer += 1
            if self.flash_timer >= 18:
                self.flash_timer = -1
                self.cleanup_anim_timer = 0
                cur_frame = self.frame_stack[-1][0]
                for s in [
                    self.frame_cursor_spr,
                    self.slot_cursor_spr,
                ] + self.bracket_trail:
                    if s == self.frame_cursor_spr and cur_frame == self.frames[0]:
                        continue
                    self.color_anim_targets[s] = BACKGROUND_COLOR
                self.color_anim_targets[self.answer_cursor_spr] = COLOR_CURSOR
            self._emit_diff_and_frame_logs(_before, _before_energy)
            return
        if self.lerp_queue:
            self.lerp_timer += 1
            t = self.lerp_timer / self.lerp_duration
            t = 1 - (1 - t) * (1 - t)   # ease-out quadratic
            for sprite, from_spr, to_spr in self.lerp_queue:
                if sprite.name == "selected_highlight":
                    self._move_sprite_lerp(sprite, from_spr, to_spr, t, 1)
                else:
                    self._reposition_frame(sprite, from_spr, to_spr, t)
            if self.lerp_timer == self.lerp_duration:
                self.lerp_queue.clear()
                self.lerp_timer = -1
                cur_frame, slot_idx = self.frame_stack[-1]
                tile = self.frame_slots[cur_frame][slot_idx]
                self.delay_timer = 10 if slot_idx == 0 or tile.name == "nested_tile" or self.is_backtracking else 5
            self._emit_diff_and_frame_logs(_before, _before_energy)
            return
        if self.delay_timer > 0:
            self.delay_timer -= 1
            if self.delay_timer == 0:
                self._on_slot_resolved()
            self._emit_diff_and_frame_logs(_before, _before_energy)
            return
        if self.swap_anim_timer >= 0:
            for frame_spr in self.cursor_boxes:
                frame_spr.color_remap(None, max(0, self.swap_anim_timer - 1))
            self.swap_anim_timer += 1
            if self.cursor_boxes[0].pixels[0, 0] == BACKGROUND_COLOR:
                self.swap_anim_timer = -1
                self.complete_action()
                if self.energy == 0:
                    self.lose()
                    self._set_event("gameover", {
                        "en": "[gameover]:[game]:[]:The light gray step bar at y=53 is fully depleted and the game ends.|The Object at y=53 is fully depleted and the game ends.",
                    })
            self._emit_diff_and_frame_logs(_before, _before_energy)
            return
        if self.action.id == GameAction.ACTION5:
            # Confirm action: spend energy and show the snapshot.
            # The visible changes (energy bar, snapshot) are logged by the diff at the end of the step.
            self.energy -= 1
            for sprite in (self.frame_cursor_spr, self.cursor_boxes[0]):
                sprite.set_visible(False)
            self.snapshot_sprite.pixels = self.camera.render(self.current_level.get_sprites())
            for sprite in (self.frame_cursor_spr, self.cursor_boxes[0]):
                sprite.set_visible(True)
            if self.selected_tile:
                self.color_anim_targets[self.cursor_boxes[0]] = BACKGROUND_COLOR
                self.selected_tile = None
            self._start_round()
            self._emit_diff_and_frame_logs(_before, _before_energy)
            return
        elif self.action.id == GameAction.ACTION7:
            self._undo()
        else:
            click_x, click_y = (
                self.action.data.get("x", -1),
                self.action.data.get("y", -1),
            )
            if clicked_spr := self.current_level.get_sprite_at(click_x, click_y, "sys_click"):
                self._on_tile_clicked(clicked_spr)
                if self.swap_anim_timer == 0:
                    self._save_state()
                    self._emit_diff_and_frame_logs(_before, _before_energy)
                    return
        self.complete_action()
        self._emit_diff_and_frame_logs(_before, _before_energy)

    def _emit_anchor_occlusion(self, _before: dict, _after_sprs: dict, _is_offscreen) -> None:
        """Describe the anchor (bracket_box) only by whether it is actually seen.

        Seen / not seen is written as hidden / revealed when a sprite moves over
        it or away from it. "Seen" means that it contributes at least one pixel
        to the arcengine rendering (_sprite_shown); not being covered is not
        enough, because an anchor fades to BACKGROUND_COLOR at the end.

        Cases:
          - An anchor is created under a cursor_box, so nothing changes on screen
            and no line is written; it becomes visible when the cover moves away
            ([appear] state(revealed)).
          - becomes not seen:
              fully covered by another sprite      -> [disappear] state(hidden)
              removed while seen                   -> [disappear]
                  (not written when it had faded to the background color)
              faded into the background            -> not written (the fade
                  is written as [disappear] state(fade_out))
              removed or covered while not seen    -> not written
          - becomes seen:
              cover moved away                     -> [appear] state(revealed)
              color returned from the background  -> not written (the fade
                  is written as [appear] state(fade_in))
        """
        for spr_id in set(_before) | set(_after_sprs):
            b   = _before.get(spr_id)
            spr = _after_sprs.get(spr_id)
            if (b is None or b["name"] != "bracket_box") and \
               (spr is None or spr.name != "bracket_box"):
                continue
            if spr_id in self._toggle_hidden_ids_this_step:
                continue
            # Shown in the previous frame?
            pre_shown, bdx, bdy, bdw, bdh = False, 0, 0, 0, 0
            if b is not None and b["visible"]:
                bdx, bdy, bdw, bdh = b["display_bbox"]
                pre_shown = (b.get("shown", False)
                             and not _is_offscreen(bdx, bdy, bdw, bdh))
            # Shown in this frame?
            post_shown, post_cov, post_owner = False, False, None
            adx = ady = adw = adh = 0
            if spr is not None:
                post_shown, post_cov, post_owner, _ = self._sprite_shown(spr)
                adx, ady, adw, adh = self._to_display_bbox(spr)
                post_shown = post_shown and not _is_offscreen(adx, ady, adw, adh)
            if pre_shown == post_shown:
                continue

            if post_shown:
                # Became seen
                col  = self._uniform_color_name(spr.pixels)
                if b is not None and b["visible"] and not b.get("covered", False):
                    # Not uncovered: the color returned from the background color.
                    # The change is logged by the [change] lines of this frame.
                    continue
                prev = self._anchor_hidden_color.pop(spr_id, None)
                if b is None or not b["visible"]:
                    # Created without a cover: a plain appear
                    _e, _s = _sb26_subject("bracket_box", col)
                    self.action_log.append(
                        f"[appear]:[bracket_box]:[sname(bracket_box);position({adx}_{ady});bbox({adw}_{adh})]:"
                        f"{_sb26_cap(_e)} appears at ({adx},{ady}).|{_sb26_cap(_s)} appears at ({adx},{ady}).")
                    continue
                owner_en = self._cover_phrase(
                    b.get("cover_owner") or post_owner)
                changed = prev is not None and col is not None and prev != col
                # If the color changed, the subject has no color and the change is stated at the end
                _e, _s = _sb26_subject("bracket_box", None if changed else col)
                col_par = f";color({prev})_({col})" if changed else ""
                if changed:
                    tail_en = (f" is revealed as {owner_en} moves away"
                               f" — its color changed from {prev} (before hidden) to {col}.")
                    tail_se = (f" is revealed as another Object moves away"
                               f" — its color changed from {prev} (before hidden) to {col}.")
                else:
                    tail_en = f" is revealed as {owner_en} moves away."
                    tail_se = " is revealed as another Object moves away."
                self.action_log.append(
                    f"[appear]:[bracket_box]:[sname(bracket_box);position({adx}_{ady});bbox({adw}_{adh})"
                    f";state(revealed){col_par}]:"
                    f"{_sb26_cap(_e)} at ({adx},{ady}){tail_en}"
                    f"|{_sb26_cap(_s)} at ({adx},{ady}){tail_se}")
                continue

            # Became not seen
            _bcol = b["uniform_color"]
            _e, _s = _sb26_subject("bracket_box", _bcol)
            if spr is None or not spr.is_visible:
                # The sprite itself was removed while seen -> plain [disappear].
                # The box is limited to the pixels that were actually shown.
                if b.get("shown_bbox"):
                    bdx, bdy, bdw, bdh = b["shown_bbox"]
                self._anchor_hidden_color.pop(spr_id, None)
                if _bcol is not None:
                    self._anchor_seen.setdefault(f"{bdx}_{bdy}", set()).add(_bcol)
                # An anchor that had faded to the background color (dark gray) is
                # already reported by [disappear] state(fade_out) in the same action;
                # it counts as gone regardless of the pixels, so no second line.
                if _bcol == _sb26_bg_name("bracket_box"):
                    continue
                self.action_log.append(
                    f"[disappear]:[bracket_box]:[sname(bracket_box);position({bdx}_{bdy});bbox({bdw}_{bdh})]:"
                    f"{_sb26_cap(_e)} disappears from ({bdx},{bdy})."
                    f"|{_sb26_cap(_s)} disappears from ({bdx},{bdy}).")
                continue
            if not post_cov:
                # Not covered: its own color became the background color.
                # The change is logged by the [change] lines of this frame.
                continue
            # Fully covered by a sprite that moved over it -> hidden
            self._anchor_hidden_color[spr_id] = _bcol
            # The color just before hiding was on screen in the previous frame, so
            # it is added to the seen colors (kept by _compose_summary)
            if _bcol is not None:
                self._anchor_seen.setdefault(f"{bdx}_{bdy}", set()).add(_bcol)
            owner_en = self._cover_phrase(post_owner)
            self.action_log.append(
                f"[disappear]:[bracket_box]:[sname(bracket_box);position({bdx}_{bdy});bbox({bdw}_{bdh})"
                f";state(hidden);ssub({post_owner or 'unknown'})]:"
                f"{_sb26_cap(_e)} at ({bdx},{bdy}) is hidden as {owner_en} moves over it."
                f"|{_sb26_cap(_s)} at ({bdx},{bdy}) is hidden as another Object moves over it.")

    @staticmethod
    def _cover_phrase(name: str | None) -> str:
        """Name of the covering sprite -> its role phrase."""
        role = _SB26_ROLE_PHRASE.get(name or "")
        if role is None:
            return "another sprite"
        return f"the {role}"

    def _emit_diff_and_frame_logs(self, _before: dict, _before_energy: int) -> None:
        """Diff detection and per-frame log of one step; called on every return path of step().

        It is also called on the early returns of the animation timers, so the
        color changes of the animations (color_anim_targets, wrong/win/reveal/
        cleanup/flash) are logged too. The energy bar is logged only when its
        filled pixels change.

        Special handling by sprite kind:
        - cursor_box : a highlight; appear -> [bright] state(selected) /
          disappear -> [bright] state(off)
        - slot_button : its visibility changes when a tile covers / uncovers it;
          the slot itself does not change, so appear / disappear are not written
        - wrong_overlay and similar flashes : blinking -> [bright] state(flash)
        """
        # Name prefixes of sprites handled as highlights.
        # cursor_box / selected_highlight are selection highlights that move between
        # the background color and the highlight color with color_remap (a
        # continuous fade). The intermediate palette colors are a side effect of
        # the animation, so:
        #   - a jump move -> [bright] off (old position) + [bright] selected (new position)
        #   - a color change -> [bright] state(off/selected) only when crossing the
        #     background color; intermediate fade colors are not written as bright
        # frame_cursor is not a highlight: it moves while changing its width and is
        # handled by its own [move] + size branch.
        _BRIGHT_AS_HIGHLIGHT = ("cursor_box", "selected_highlight")
        _BRIGHT_AS_FLASH     = ("wrong_overlay", "overlay_medium", "overlay_wide")
        # slot_button always exists; its visibility depends on whether a tile lies
        # on it. A tile being placed on / taken from a slot is described by the
        # [move]:[color_tile] line, so appear/disappear of slot_button are not written.
        _SUPPRESS_APPEAR     = ("slot_button",)
        _SUPPRESS_DISAPPEAR  = ("slot_button",)
        # selected_highlight writes no [bright] lines: while it slides and fades,
        # its pixels can match BACKGROUND_COLOR for one frame, which branch (2)
        # below would read as an off. Its appearance is described by
        # [move]:[selected_highlight] and [change]:[selected_highlight] (color fade).
        # It stays a highlight (its move/change handling is kept); only the
        # [bright] output is skipped.
        _BRIGHT_NO_EMIT      = ("selected_highlight",)

        def _emit_bright(spr_name: str, dx: int, dy: int, dw: int, dh: int, state_en: str, desc_en: str) -> None:
            if spr_name.startswith(_BRIGHT_NO_EMIT):
                # no [bright] line (the caller keeps tracking the state)
                return
            self.action_log.append(
                f"[bright]:[{spr_name}]:[sname({spr_name});position({dx}_{dy});bbox({dw}_{dh});state({state_en})]:{desc_en}"
            )

        def _is_offscreen(dx: int, dy: int, dw: int, dh: int) -> bool:
            """True if the sprite is entirely outside the 64x64 display area."""
            return dx + dw <= 0 or dy + dh <= 0 or dx >= 64 or dy >= 64

        _after_sprs = {id(spr): spr for spr in self.current_level.get_sprites()}
        # The anchor (bracket_box) is handled separately (hidden / revealed).
        self._emit_anchor_occlusion(_before, _after_sprs, _is_offscreen)
        # Appear (not in before, or hidden -> visible)
        for spr_id, spr in _after_sprs.items():
            if spr.name == "bracket_box":
                continue                       # handled by _emit_anchor_occlusion
            b = _before.get(spr_id)
            if b is None or (not b["visible"] and spr.is_visible):
                # Snapshot toggle: the gameplay sprites are hidden, but the snapshot
                # shows the same frozen frame, so the screen does not change.
                # -> nothing is written (including snapshot_overlay itself)
                if spr_id in self._toggle_hidden_ids_this_step:
                    continue
                if spr.name == "snapshot_overlay":
                    continue
                dx, dy, dw, dh = self._to_display_bbox(spr)
                if _is_offscreen(dx, dy, dw, dh):
                    if spr.name.startswith(_BRIGHT_AS_HIGHLIGHT):
                        # update the state from the pixels for the later steps
                        self._cursor_bright_state[spr_id] = "on" if int(spr.pixels[0, 0]) != BACKGROUND_COLOR else "off"
                    continue
                if spr.name.startswith(_SUPPRESS_APPEAR):
                    # only uncovered by a moved tile; the slot itself did not change
                    continue
                _col = self._uniform_color_name(spr.pixels)
                if spr.name.startswith(_BRIGHT_AS_HIGHLIGHT):
                    # At the background color an appear changes nothing visible; the
                    # line is written by (3) below when the pixels cross the background color.
                    if int(spr.pixels[0, 0]) != BACKGROUND_COLOR:
                        _emit_bright(
                            spr.name, dx, dy, dw, dh,
                            "selected",
                            _lit_up_texts(spr.name, dx, dy, _col),
                        )
                        self._cursor_bright_state[spr_id] = "on"
                    else:
                        self._cursor_bright_state[spr_id] = "off"
                elif spr.name.startswith(_BRIGHT_AS_FLASH):
                    _e, _s = _sb26_subject(spr.name, _col)
                    _emit_bright(
                        spr.name, dx, dy, dw, dh,
                        "flash",
                        f"{_sb26_cap(_e)} at ({dx},{dy}) flashes on."
                        f"|{_sb26_cap(_s)} at ({dx},{dy}) flashes on.",
                    )
                else:
                    _e, _s = _sb26_subject(spr.name, _col)
                    self.action_log.append(f"[appear]:[{spr.name}]:[sname({spr.name});position({dx}_{dy});bbox({dw}_{dh})]:{_sb26_cap(_e)} appears at ({dx},{dy}).|{_sb26_cap(_s)} appears at ({dx},{dy}).")
        # Disappear (not in after, or visible -> hidden)
        # The bbox comes from the snapshot dict (the sprite may already be removed)
        _arc_scale_d = min(64 // self.camera.width, 64 // self.camera.height)
        for spr_id, b in _before.items():
            spr = _after_sprs.get(spr_id)
            gone = spr is None and b["visible"]
            hid  = spr is not None and b["visible"] and not spr.is_visible
            if gone or hid:
                bname = b["name"]
                if bname == "bracket_box":
                    continue                   # handled by _emit_anchor_occlusion
                # Snapshot toggle: the screen does not change, nothing is written
                if spr_id in self._toggle_hidden_ids_this_step:
                    continue
                if bname == "snapshot_overlay":
                    continue
                # Tight visible bbox of the snapshot (raw spr.x/spr.width would include
                # the transparent padding and differ from _to_display_bbox)
                bdx, bdy, bdw, bdh = b["display_bbox"]
                if bname.startswith(_SUPPRESS_DISAPPEAR):
                    # A slot_button covered by a color tile; the slot itself is not gone.
                    continue
                if _is_offscreen(bdx, bdy, bdw, bdh):
                    if bname.startswith(_BRIGHT_AS_HIGHLIGHT):
                        self._cursor_bright_state[spr_id] = "off"
                    continue
                _bcol = b["uniform_color"]
                if bname.startswith(_BRIGHT_AS_HIGHLIGHT):
                    # Already at the background color: no visible change, only the state is updated
                    if b["pixels_top_left"] != BACKGROUND_COLOR:
                        _emit_bright(
                            bname, bdx, bdy, bdw, bdh,
                            "off",
                            _lit_off_texts(bname, bdx, bdy, _bcol),
                        )
                    self._cursor_bright_state[spr_id] = "off"
                    continue
                if bname.startswith(_BRIGHT_AS_FLASH):
                    _e, _s = _sb26_subject(bname, _bcol)
                    _emit_bright(
                        bname, bdx, bdy, bdw, bdh,
                        "off",
                        f"{_sb26_cap(_e)} at ({bdx},{bdy}) flashes off."
                        f"|{_sb26_cap(_s)} at ({bdx},{bdy}) flashes off.",
                    )
                    continue
                _e, _s = _sb26_subject(bname, _bcol)
                self.action_log.append(f"[disappear]:[{bname}]:[sname({bname});position({bdx}_{bdy});bbox({bdw}_{bdh})]:{_sb26_cap(_e)} disappears from ({bdx},{bdy}).|{_sb26_cap(_s)} disappears from ({bdx},{bdy}).")
        # Moves and color changes (visible sprites only)
        for spr_id, spr in _after_sprs.items():
            if not spr.is_visible:
                continue
            b = _before.get(spr_id)
            if b is None or not b["visible"]:
                continue
            # Highlights (_BRIGHT_AS_HIGHLIGHT): moves / changes become [bright] lines.
            # [bright] is written only in frames where pixels[0,0] crosses between
            # the background color and another color. The animation target
            # (intent) gives the direction of the fade, so that passing through the
            # background color in the middle of a fade is not read as an off.
            # Cases:
            #   (1) continuous lerp move (in _before_lerp_ids, pixels unchanged) -> [move]
            #   (2) jump move (set_position + color_remap) -> bright pair
            #   (3) same position, pixels cross the background color -> bright on/off
            #   (4) intermediate fade color / no crossing -> [change]:color only
            #   - sprites entirely off screen are skipped
            # frame_cursor: a move while changing width. During a lerp
            # _reposition_frame changes position and width together, so a [move] is
            # written when the tight visible bbox changes. Color changes (white ->
            # dark gray fade) are written by the [change] below.
            if spr.name == "frame_cursor":
                bdx, bdy, bdw, bdh = b["display_bbox"]
                adx, ady, adw, adh = self._to_display_bbox(spr)
                # In the wrong-answer cleanup the frame fades to the background color
                # in place and lights up again at its start position. The bbox change
                # of that frame (self._fc_reset_jump) is not a move, so no [move] is
                # written.
                if (bdx, bdy, bdw, bdh) != (adx, ady, adw, adh) and not self._fc_reset_jump and not (
                        _is_offscreen(bdx, bdy, bdw, bdh)
                        and _is_offscreen(adx, ady, adw, adh)):
                    _fcol = self._uniform_color_name(spr.pixels)
                    self.action_log.append(_sb26_fc_line(
                        bdx, bdy, adx, ady, bdw, bdh, adw, adh, _fcol))
                if spr.pixels.tobytes() != b["pixels_bytes"]:
                    after_color = self._primary_color_name(spr.pixels)
                    before_color = b["primary_color"]
                    if after_color != before_color and not _is_offscreen(adx, ady, adw, adh):
                        self._note_fade_vis(spr, before_color, after_color, adx, ady)
                        _e, _s = _sb26_subject(spr.name, None)
                        self.action_log.append(f"[change]:[{spr.name}]:[sname({spr.name});color({before_color})_({after_color});position({adx}_{ady});bbox({adw}_{adh})]:{_sb26_cap(_e)} at ({adx},{ady}) changes color from {before_color} to {after_color}.|{_sb26_cap(_s)} at ({adx},{ady}) changes color from {before_color} to {after_color}.")
                continue
            if spr.name.startswith(_BRIGHT_AS_HIGHLIGHT):
                target = self.color_anim_targets.get(spr)
                if target is None:
                    target = self._before_anim_targets.get(spr_id)
                # intent: where the animation is heading ("on" / "off" / None)
                if target is None:
                    intent = None
                elif target == BACKGROUND_COLOR:
                    intent = "off"
                else:
                    intent = "on"
                before_at_bg = b["pixels_top_left"] == BACKGROUND_COLOR
                after_at_bg  = int(spr.pixels[0, 0]) == BACKGROUND_COLOR
                pos_changed = (spr.x, spr.y) != (b["x"], b["y"])
                pixels_changed = spr.pixels.tobytes() != b["pixels_bytes"]

                # tight visible bbox of the snapshot (consistent with _to_display_bbox)
                bdx, bdy, bdw, bdh = b["display_bbox"]
                adx, ady, adw, adh = self._to_display_bbox(spr)
                before_offscreen = _is_offscreen(bdx, bdy, bdw, bdh)
                after_offscreen  = _is_offscreen(adx, ady, adw, adh)

                # (1) continuous lerp: position changed, color unchanged, was in lerp_queue
                if pos_changed and not pixels_changed and spr_id in self._before_lerp_ids:
                    if not (before_offscreen and after_offscreen):
                        _col = self._uniform_color_name(spr.pixels)
                        _e, _s = _sb26_subject(spr.name, _col)
                        self.action_log.append(
                            f"[move]:[{spr.name}]:[sname({spr.name});position({bdx}_{bdy})_({adx}_{ady});bbox({adw}_{adh})]:"
                            f"{_sb26_cap(_e)} moves from ({bdx},{bdy}) to ({adx},{ady})."
                            f"|{_sb26_cap(_s)} moves from ({bdx},{bdy}) to ({adx},{ady})."
                        )
                    continue

                # (2) jump move: bright lines from the pixel state at the old / new position
                if pos_changed:
                    if (not before_at_bg) and not before_offscreen:
                        # was on at the old position (not the background color) -> bright(off) at old
                        _emit_bright(
                            spr.name, bdx, bdy, bdw, bdh,
                            "off",
                            _lit_off_texts(spr.name, bdx, bdy, b["uniform_color"]),
                        )
                    if (not after_at_bg) and not after_offscreen:
                        # on at the new position (not the background color) -> bright(selected) at new
                        _emit_bright(
                            spr.name, adx, ady, adw, adh,
                            "selected",
                            _lit_up_texts(spr.name, adx, ady,
                                          self._uniform_color_name(spr.pixels)),
                        )
                    self._cursor_bright_state[spr_id] = "off" if after_at_bg else "on"
                    continue

                # (3) same position: bright only in frames where the pixels cross the
                #     background color, only in the direction of the intent, and only
                #     when it differs from the stored _cursor_bright_state
                prev_state = self._cursor_bright_state.get(spr_id, "off")
                crossed_to_bg   = (not before_at_bg) and after_at_bg
                crossed_from_bg = before_at_bg and (not after_at_bg)
                new_state = prev_state
                if crossed_to_bg and intent != "on":
                    new_state = "off"
                elif crossed_from_bg and intent != "off":
                    new_state = "on"
                if new_state != prev_state and not after_offscreen:
                    if new_state == "on":
                        _emit_bright(
                            spr.name, adx, ady, adw, adh,
                            "selected",
                            _lit_up_texts(spr.name, adx, ady,
                                          self._uniform_color_name(spr.pixels)),
                        )
                    else:
                        _emit_bright(
                            spr.name, adx, ady, adw, adh,
                            "off",
                            _lit_off_texts(spr.name, adx, ady, b["uniform_color"]),
                        )
                self._cursor_bright_state[spr_id] = new_state

                # (4) intermediate fade color / direct color change: [change]:color per
                #     frame (on screen only); the fade itself is described by these lines.
                if pixels_changed and not after_offscreen:
                    after_color = self._primary_color_name(spr.pixels)
                    before_color = b["primary_color"]
                    if after_color != before_color:
                        self._note_fade_vis(spr, before_color, after_color, adx, ady)
                        self.action_log.append(f"[change]:[{spr.name}]:[sname({spr.name});color({before_color})_({after_color});position({adx}_{ady});bbox({adw}_{adh})]:{spr.name} at ({adx},{ady}) changes color from {before_color} to {after_color}.|Object at ({adx},{ady}) changes color from {before_color} to {after_color}.")
                continue
            # Other sprites
            if spr.name == "bracket_box" and self._is_fully_covered(spr):
                # Changes while fully covered are not written; the net color
                # change is given by the [appear] state(revealed) line.
                continue
            if (spr.x, spr.y) != (b["x"], b["y"]):
                # FROM is the tight visible bbox of the snapshot (agrees with
                # _to_display_bbox for sprites with transparent padding such as color_tile)
                bdx, bdy = b["display_bbox"][0], b["display_bbox"][1]
                adx, ady, adw, adh = self._to_display_bbox(spr)
                if spr.name == "color_tile":
                    # Drawn color = solid color of the inner 4x4 (the border is
                    # transparent, so the dominant color); subject "<color> block".
                    color_name = self._primary_color_name(spr.pixels)
                    color_param = f";color({color_name})"
                    subject_en, subject_secret_en = _sb26_subject(spr.name, color_name)
                    subject_en = _sb26_cap(subject_en)
                    subject_secret_en = _sb26_cap(subject_secret_en)
                else:
                    # Sprites whose visible pixels have one color (nested_tile,
                    # bracket_box, ...) get that color; otherwise no color word.
                    color_param = ""
                    _ucol = self._uniform_color_name(spr.pixels)
                    subject_en, subject_secret_en = _sb26_subject(spr.name, _ucol)
                    subject_en = _sb26_cap(subject_en)
                    subject_secret_en = _sb26_cap(subject_secret_en)
                self.action_log.append(f"[move]:[{spr.name}]:[sname({spr.name}){color_param};position({bdx}_{bdy})_({adx}_{ady});bbox({adw}_{adh})]:{subject_en} moves from ({bdx},{bdy}) to ({adx},{ady}).|{subject_secret_en} moves from ({bdx},{bdy}) to ({adx},{ady}).")
            if spr.pixels.tobytes() != b["pixels_bytes"]:
                after_color = self._primary_color_name(spr.pixels)
                before_color = b["primary_color"]
                if after_color != before_color:
                    adx, ady, adw, adh = self._to_display_bbox(spr)
                    self._note_fade_vis(spr, before_color, after_color, adx, ady)
                    self.action_log.append(f"[change]:[{spr.name}]:[sname({spr.name});color({before_color})_({after_color});position({adx}_{ady});bbox({adw}_{adh})]:{spr.name} at ({adx},{ady}) changes color from {before_color} to {after_color}.|Object at ({adx},{ady}) changes color from {before_color} to {after_color}.")
        # Energy bar change (only when the filled pixels change)
        if self.energy != _before_energy:
            before_px = self._energy_bar_pixel_len(_before_energy)
            after_px  = self._energy_bar_pixel_len(self.energy)
            if before_px != after_px:
                # Named "step bar"; the numbers are drawn pixels (_energy_bar_pixel_len,
                # same ceil formula as the renderer). count keeps the internal value.
                if self.energy < _before_energy:
                    self.action_log.append(f"[change]:[energy]:[sname(energy_bar);count({_before_energy})_({self.energy})]:The light gray step bar at the middle (y={DIVIDER_Y}) shrinks from the right ({before_px}→{after_px} px).|The light gray Object at the middle (y={DIVIDER_Y}) shrinks from the right ({before_px}→{after_px} px).")
                else:
                    self.action_log.append(f"[change]:[energy]:[sname(energy_bar);count({_before_energy})_({self.energy})]:The light gray step bar at the middle (y={DIVIDER_Y}) extends to the right ({before_px}→{after_px} px).|The light gray Object at the middle (y={DIVIDER_Y}) extends to the right ({before_px}→{after_px} px).")
        # Record the color the anchor (bracket_box) actually drew in this frame;
        # _compose_summary uses it for the color words of appear/disappear lines.
        for _spr in self.current_level.get_sprites():
            if _spr.name != "bracket_box" or not _spr.is_visible:
                continue
            _c = self._uniform_color_name(_spr.pixels)
            if _c is None or self._is_fully_covered(_spr):
                continue
            _ax, _ay, _aw, _ah = self._to_display_bbox(_spr)
            self._anchor_seen.setdefault(f"{_ax}_{_ay}", set()).add(_c)
        if hasattr(self, "_frame_sprite_log"):
            self._frame_sprite_log.append(self.get_sprite_status())
        if hasattr(self, "_frame_nonsprite_log"):
            self._frame_nonsprite_log.append(self.get_nonsprite_status())
        # Role names are substituted here, once for all lines of the step
        # (applies to both the per-frame log and the action log).
        st = self._log_state
        st._step_log    = [_sb26_label_desc(e) for e in st._step_log]
        self._log_state.snapshot_step()

    def _energy_bar_pixel_len(self, energy: int) -> int:
        """Filled pixels of the energy bar, same formula as EnergyBarDisplay.render_interface.

        Formula: math.ceil(64 * energy / initial_energy). Before and after are
        compared, and no bar line is written when the pixel count is the same.
        """
        if self.initial_energy <= 0:
            return 0
        ratio = max(0.0, min(1.0, energy / self.initial_energy))
        return math.ceil(64 * ratio)

    def _on_slot_resolved(self) -> None:
        """Check the current slot against the active target and advance or handle branching."""
        cur_frame, slot_idx = self.frame_stack[-1]
        tile = self.frame_slots[cur_frame][slot_idx]
        target = self.targets[self.target_idx]
        is_filled = target.pixels[1, 1] != -1
        # color_tile: match its inner color against the target
        if not is_filled and tile.name == "color_tile":
            if tile.pixels[1, 1] == target.pixels[0, 0]:
                self.reveal_anim_timer = 0
            else:
                self._flash_error()
            return
        # All targets consumed -> level complete
        if self.target_idx == len(self.targets) - 1 and is_filled:
            self.win_anim_timer = 0
            self._set_event("win", {
                "en": (
                    "[win]:[game]:[]:The blocks match the whole reference sequence at the top and "
                    "every reference mark is now filled in, the level is cleared."
                    "|The Objects match the whole sequence at the top and every Object there is now "
                    "filled in, the level is cleared."
                ),
            })
            self.color_anim_targets[self.frame_cursor_spr] = BACKGROUND_COLOR
            self.color_anim_targets[self.slot_cursor_spr] = BACKGROUND_COLOR
            for background in self.bg_tiles:
                self.color_anim_targets[background] = COLOR_BLACK
            self._toggle_game_view(False)
            return
        if self.is_backtracking or tile.name == "color_tile":
            if self.is_backtracking:
                self.is_backtracking = False
                self.current_level.remove_sprite(self.bracket_trail.pop())
            slot_idx += 1
            if slot_idx < int(re.search(r"frame_(\d+)slot", cur_frame.name).group(1)):
                # Advance to next slot within same frame
                self.lerp_queue.append((self.slot_cursor_spr, tile, self.frame_slots[cur_frame][slot_idx]))
                self.target_idx += 1
                next_target = self.targets[self.target_idx]
                self.lerp_queue.append((self.answer_cursor_spr, target, next_target))
                self.lerp_timer = 0
                self.frame_stack[-1] = (cur_frame, slot_idx)
            elif len(self.frame_stack) > 1:
                # Return to parent frame
                self.frame_stack.pop()
                self.is_backtracking = True
                parent_frame, slot_idx = self.frame_stack[-1]
                self.lerp_queue.append((self.frame_cursor_spr, cur_frame, parent_frame))
                self.lerp_queue.append(
                    (
                        self.slot_cursor_spr,
                        tile,
                        self.frame_slots[parent_frame][slot_idx],
                    )
                )
                self.lerp_timer = 0
                if len(self.bracket_trail) > 1:
                    self.color_anim_targets[self.bracket_trail[-2]] = COLOR_BRACKET
            else:
                # Sequence exhausted but not all targets done -> wrong answer overlay
                self.color_anim_targets[self.frame_cursor_spr] = BACKGROUND_COLOR
                self.color_anim_targets[self.slot_cursor_spr] = BACKGROUND_COLOR
                self.color_anim_targets[self.answer_cursor_spr] = COLOR_CURSOR
                target = self.targets[self.target_idx + 1]
                pos_x, pos_y = (target.x - 1, target.y - 1)
                if self.wrong_overlay_spr.name == "overlay_medium":
                    width = 7 * (len(self.targets) - self.target_idx - 1) + 1
                    self._resize_frame(self.wrong_overlay_spr, width)
                else:
                    pos_x -= 28
                self.wrong_overlay_spr.set_position(pos_x, pos_y).set_visible(True)
                self.wrong_anim_timer = 0
                return
        elif tile.name == "nested_tile":
            # Enter sub-frame (nested reference)
            if slot_idx == 0 and (cur_frame, slot_idx) in self.frame_stack[:-1] and (self.frame_stack[-2][1] == 0):
                self._flash_error()
                return
            if len(self.bracket_trail) > 0:
                self.color_anim_targets[self.bracket_trail[-1]] = BACKGROUND_COLOR
            bracket = sprites["bracket_box"].clone().set_position(tile.x, tile.y)
            self.bracket_trail.append(bracket)
            self.current_level.add_sprite(bracket)
            parent_frame = next((spr for spr in self.frames if spr.pixels[0, 0] == tile.pixels[1, 1]))
            self.frame_stack.append((parent_frame, 0))
            self.lerp_queue.append((self.frame_cursor_spr, cur_frame, parent_frame))
            first_slot = self.frame_slots[parent_frame][0]
            self.lerp_queue.append((self.slot_cursor_spr, tile, first_slot))
            self.lerp_timer = 0
        else:
            self._flash_error()

    def _flash_error(self) -> None:
        """Start the error flash animation (slot_cursor and answer_cursor flash red)."""
        for cursor in (self.slot_cursor_spr, self.answer_cursor_spr):
            if not cursor.is_visible:
                continue
            dx, dy, dw, dh = self._to_display_bbox(cursor)
            # Role name from the role phrase table instead of the sprite name.
            _wa_en = _SB26_ROLE_PHRASE.get(
                cursor.name, cursor.name)
            self.action_log.append(
                f"[bright]:[wrong_answer_flash]:[sname({cursor.name});position({dx}_{dy});bbox({dw}_{dh});state(flash)]:"
                f"The {_wa_en} at ({dx},{dy}) flashes red (for a wrong answer).|The Object at ({dx},{dy}) flashes red."
            )
        self.slot_cursor_spr.color_remap(None, COLOR_GRAY)
        self.answer_cursor_spr.color_remap(None, COLOR_GRAY)
        self.flash_timer = 0

    def _start_round(self) -> None:
        """Scan all frames for their contained tiles/slots, initialize the frame_stack
        and cursor positions, then show the snapshot view."""
        frame_pad = 2  # pixel padding inside frame border
        for frame in self.frames:
            self.frame_slots[frame] = []
            for i in range(int(re.search(r"frame_(\d+)slot", frame.name).group(1))):
                x, y = (frame.x + frame_pad + i * SLOT_SPACING, frame.y + frame_pad)
                if tile := self._find_tile_at(x, y):
                    self.frame_slots[frame].append(tile)
                elif slot := self._find_slot_at(x, y):
                    self.frame_slots[frame].append(slot)
                else:
                    raise ValueError(f"No item or spot found at expected position ({x}, {y}) for frame {frame.name}")
        self.frame_stack = [(self.frames[0], 0)]
        for frame_spr in (self.slot_cursor_spr, self.answer_cursor_spr):
            frame_spr.set_visible(True)
            self.color_anim_targets[frame_spr] = COLOR_BLACK
        first_slot = self.frame_slots[self.frames[0]][0]
        self._reposition_frame(self.slot_cursor_spr, first_slot, first_slot, 0)
        self.is_backtracking = False
        self.target_idx = 0
        first_target = self.targets[self.target_idx]
        self.answer_cursor_spr.set_visible(True).set_position(first_target.x - 1, first_target.y - 1)
        self._toggle_game_view(True)
        self.delay_timer = 15

    def _toggle_game_view(self, show_snapshot: bool) -> None:
        """Toggle between the live game view and the snapshot (frozen frame) view.

        When show_snapshot=True: hide all non-cursor sprites and reveal the snapshot.
        When show_snapshot=False: restore all previously hidden sprites.

        The toggle changes the visibility of many gameplay sprites at once; their
        ids are recorded in _toggle_hidden_ids_this_step so that the diff writes
        no [appear]/[disappear] lines for them.
        """
        if show_snapshot:
            for sprite in self.current_level.get_sprites():
                if sprite.name in [
                    "frame_cursor",
                    "cursor_box",
                    "selected_highlight",
                    "target_box",
                ]:
                    continue
                if sprite.is_visible:
                    sprite.set_visible(False)
                    self.hidden_sprites.append(sprite)
                    self._toggle_hidden_ids_this_step.add(id(sprite))
        else:
            for sprite in self.hidden_sprites:
                sprite.set_visible(True)
                self._toggle_hidden_ids_this_step.add(id(sprite))
            self.hidden_sprites.clear()
        self.snapshot_sprite.set_visible(show_snapshot)

    def _on_tile_clicked(self, clicked_spr: Sprite) -> None:
        """Handle a click on a color_tile or slot_button.

        First click: selects the tile (highlights it with cursor_boxes[0]).
        Second click on another tile: swaps them (costs 1 energy).
        Second click on a slot: moves the tile into the slot (costs 1 energy).
        Click on same tile: deselects.
        """
        if not self.selected_tile:
            if "color_tile" in clicked_spr.tags:
                self.selected_tile = clicked_spr
                self._snap_cursor(self.cursor_boxes[0], (clicked_spr.x, clicked_spr.y))
                # The selection highlight (cursor_boxes[0]) is logged by the diff at the end of the step.
            return
        if "color_tile" in clicked_spr.tags:
            if clicked_spr == self.selected_tile:
                # Deselect
                self.selected_tile = None
                self.cursor_boxes[0].color_remap(None, BACKGROUND_COLOR)
                # cursor_boxes[0] turns to BACKGROUND_COLOR and is no longer seen.
            elif self.selected_tile.y > DIVIDER_Y and clicked_spr.y > DIVIDER_Y:
                # Both tiles in the lower (staging) area -> just move cursor
                self.selected_tile = clicked_spr
                self.cursor_boxes[0].set_position(clicked_spr.x, clicked_spr.y)
                # The cursor move is logged by the diff at the end of the step
            else:
                # Swap the two tiles
                old_pos = (self.selected_tile.x, self.selected_tile.y)
                self._snap_cursor(self.cursor_boxes[1], (clicked_spr.x, clicked_spr.y))
                self.selected_tile.set_position(clicked_spr.x, clicked_spr.y)
                clicked_spr.set_position(*old_pos)
                self.swap_anim_timer = 0
                self.selected_tile = None
                self.energy -= 1
        elif "slot_button" in clicked_spr.tags:
            # Move selected tile into slot (the slot becomes the tile's new home)
            hidden_slot = self.current_level.get_sprite_at(self.selected_tile.x, self.selected_tile.y, "slot_button")
            assert hidden_slot
            hidden_slot.set_visible(True)
            clicked_spr.set_visible(False)
            self.selected_tile.set_position(clicked_spr.x, clicked_spr.y)
            self.swap_anim_timer = 0
            self.selected_tile = None
            self._snap_cursor(self.cursor_boxes[1], (clicked_spr.x, clicked_spr.y))
            self.energy -= 1

    def _save_state(self) -> None:
        """Snapshot the current positions/visibility of all color_tiles and slot_buttons
        for use by _undo()."""
        state: list[tuple[Sprite, int, int, bool]] = []
        for sprite in self.color_tiles + self.slot_buttons:
            state.append((sprite, sprite.x, sprite.y, sprite.is_visible))
        self.undo_history.append(state)

    def _undo(self) -> None:
        """Restore the previous saved state (undo last move). No-op if at initial state."""
        if len(self.undo_history) < 2:
            return
        self.selected_tile = None
        self.cursor_boxes[0].color_remap(None, BACKGROUND_COLOR)
        self.undo_history.pop()
        prev_state = self.undo_history[-1]
        for sprite, x, y, is_visible in prev_state:
            sprite.set_position(x, y).set_visible(is_visible)

    def _find_tile_at(self, x: int, y: int) -> Sprite | None:
        """Return the color_tile at grid position (x, y), or None if not found."""
        for tile in self.color_tiles:
            if tile.x == x and tile.y == y:
                return tile
        return None

    def _find_slot_at(self, x: int, y: int) -> Sprite | None:
        """Return the slot_button at grid position (x, y), or None if not found."""
        for slot in self.slot_buttons:
            if slot.x == x and slot.y == y:
                return slot
        return None

    def _snap_cursor(self, frame_spr: Sprite, pos: tuple[int, int]) -> None:
        """Snap a cursor sprite to position pos and color it COLOR_BLACK."""
        frame_spr.set_position(*pos).color_remap(None, COLOR_BLACK)

    def _move_sprite_lerp(
        self,
        sprite: Sprite,
        from_spr: Sprite,
        to_spr: Sprite,
        t: float,
        offset: int,
    ) -> None:
        """Move sprite along the lerp path from from_spr to to_spr (adjusted by offset)."""
        from_x, from_y = (from_spr.x - offset, from_spr.y - offset)
        to_x, to_y = (to_spr.x - offset, to_spr.y - offset)
        x = round(from_x + t * (to_x - from_x))
        y = round(from_y + t * (to_y - from_y))
        sprite.set_position(x, y)

    def _reposition_frame(
        self,
        frame_spr: Sprite,
        from_spr: Sprite,
        to_spr: Sprite,
        t: float,
    ) -> None:
        """Move and resize the frame cursor sprite to track from_spr -> to_spr at lerp t."""
        pad = 1 if frame_spr.name == "frame_cursor" else 0
        self._move_sprite_lerp(frame_spr, from_spr, to_spr, t, offset=pad)
        from_w = from_spr.pixels.shape[1] + 2 * pad
        to_w   = to_spr.pixels.shape[1]   + 2 * pad
        new_w  = round(from_w + t * (to_w - from_w))
        if frame_spr.pixels[1, new_w - 1] != 1:
            self._resize_frame(frame_spr, new_w, rounded=True)

    def _resize_frame(self, frame_spr: Sprite, width: int, rounded: bool = False) -> None:
        """Resize a frame sprite's pixel mask to the given width.

        If rounded=True, trims corners to give a rounded-rectangle look.
        """
        color = frame_spr.pixels[0, 0]
        frame_spr.pixels[:] = -1
        frame_spr.pixels[:, 0] = color
        frame_spr.pixels[:, width - 1] = color
        frame_spr.pixels[0, :width] = color
        frame_spr.pixels[-1, :width] = color
        if rounded:
            corner = 3
            frame_spr.pixels[corner:-corner, 0] = -1
            frame_spr.pixels[corner:-corner, width - 1] = -1
            frame_spr.pixels[0, corner : width - corner] = -1
            frame_spr.pixels[-1, corner : width - corner] = -1

    def _to_display_xy(self, x: int, y: int) -> tuple[int, int]:
        """Grid coordinates -> 64x64 display coordinates (same integer formula as the arcengine camera).

        All positions in action log params and descriptions are 64x64 display
        coordinates. get_sprite_status() returns grid coordinates.
        """
        cam = self.camera
        arc_scale = min(64 // cam.width, 64 // cam.height)
        x_off = (64 - cam.width  * arc_scale) // 2
        y_off = (64 - cam.height * arc_scale) // 2
        return (x - cam.x) * arc_scale + x_off, (y - cam.y) * arc_scale + y_off


    def _to_display_bbox(self, spr) -> tuple[int, int, int, int]:
        """Return the sprite bbox in 64x64 display coordinates: (dx, dy, dw, dh).
        Used for the position + bbox params of the action log.

        Uses the tight bounding box of the non-transparent pixels, because some
        sprites (e.g. frame_cursor, 48x12 array) change their drawn width with
        _resize_frame.
        """
        cam = self.camera
        arc_scale = min(64 // cam.width, 64 // cam.height)
        x_off = (64 - cam.width  * arc_scale) // 2
        y_off = (64 - cam.height * arc_scale) // 2
        # local bbox of the non-transparent pixels (x_off_local, y_off_local, w, h)
        visible_mask = spr.pixels >= 0
        if visible_mask.any():
            cols = visible_mask.any(axis=0)
            rows = visible_mask.any(axis=1)
            col_idx = np.where(cols)[0]
            row_idx = np.where(rows)[0]
            lx = int(col_idx[0])
            ly = int(row_idx[0])
            lw = int(col_idx[-1] - lx + 1)
            lh = int(row_idx[-1] - ly + 1)
        else:
            lx, ly, lw, lh = 0, 0, int(spr.width), int(spr.height)
        dx = (spr.x + lx - cam.x) * arc_scale + x_off
        dy = (spr.y + ly - cam.y) * arc_scale + y_off
        dw = lw * arc_scale
        dh = lh * arc_scale
        return dx, dy, dw, dh

    def _primary_color_name(self, pixels: np.ndarray) -> str:
        """Return the most common non-transparent color name for a sprite's pixel array.

        Used to describe color changes (color_remap / in-place pixel writes) in action_log.
        """
        flat = pixels.flatten()
        visible = flat[flat >= 0]
        if visible.size == 0:
            return "transparent"
        values, counts = np.unique(visible, return_counts=True)
        dominant = int(values[np.argmax(counts)])
        return COLOR_PALETTE.get(dominant, f"color{dominant}")

    def _uniform_color_name(self, pixels: np.ndarray) -> str | None:
        """Return the color name only when the visible pixels have one color (else None).

        Lines whose color is not unique get no color word. cursor_box /
        frame_cursor / selected_highlight / bracket_box / bg_tile consist of one
        color plus transparency.
        """
        flat = pixels.flatten()
        visible = flat[flat >= 0]
        if visible.size == 0:
            return None
        uniq = np.unique(visible)
        if uniq.size != 1:
            return None
        return COLOR_PALETTE.get(int(uniq[0]))

    # Sprites checked for being shown in every frame (hidden / revealed).
    # The check scans all sprites, so it is limited to bracket_box (anchor).
    _COVER_CHECK_NAMES = ("bracket_box",)

    def _cover_mask(self, spr):
        """(fully covered, name of the sprite covering most pixels, mask of the remaining pixels).

        arcengine draws in ascending layer order (same layer: get_sprites() order),
        so the opaque pixels drawn later are removed in the order of camera._raw_render.
        """
        sprs = list(self.current_level.get_sprites())
        idx = next((i for i, s in enumerate(sprs) if s is spr), -1)
        if idx < 0:
            return False, None, None
        order = sorted(range(len(sprs)), key=lambda i: sprs[i].layer)
        pos = order.index(idx)
        remaining = spr.pixels >= 0
        if not remaining.any():
            return True, None, None
        remaining = remaining.copy()
        h, w = spr.pixels.shape
        best_name, best_hit = None, 0
        for j in order[pos + 1:]:
            o = sprs[j]
            if o is spr or not o.is_visible:
                continue
            ox, oy = o.x - spr.x, o.y - spr.y
            oh, ow = o.pixels.shape
            x0, x1 = max(0, ox), min(w, ox + ow)
            y0, y1 = max(0, oy), min(h, oy + oh)
            if x1 <= x0 or y1 <= y0:
                continue
            opaque = (o.pixels[y0 - oy:y1 - oy, x0 - ox:x1 - ox] >= 0)
            hit = int((remaining[y0:y1, x0:x1] & opaque).sum())
            if hit > best_hit:
                best_name, best_hit = o.name, hit
            remaining[y0:y1, x0:x1] &= ~opaque
            if not remaining.any():
                return True, best_name, None
        return False, best_name, remaining

    def _cover_owner(self, spr) -> tuple[bool, str | None]:
        """Whether spr is fully covered by higher layers, and the sprite covering most of it."""
        cov, name, _ = self._cover_mask(spr)
        return cov, name

    def _is_fully_covered(self, spr) -> bool:
        """Whether the visible pixels of spr are fully covered by sprites drawn later."""
        return self._cover_mask(spr)[0]

    def _sprite_shown(self, spr):
        """Whether spr contributes at least one pixel to the screen.

        Returns (shown, fully covered, name of the sprite covering most pixels,
                 display bbox (dx,dy,dw,dh) of the pixels actually shown or None).

        Not being covered is not enough: the anchor fades to BACKGROUND_COLOR
        (4, dark gray) and then is gone without being covered. The colors that
        would be drawn without spr are composed as in camera._raw_render, and spr
        is shown if at least one of its pixels differs.
        """
        if not spr.is_visible:
            return False, False, None, None
        covered, owner, remaining = self._cover_mask(spr)
        if covered or remaining is None:
            return False, covered, owner, None
        # Composite without spr (lower layers first)
        sprs = list(self.current_level.get_sprites())
        idx = next((i for i, s in enumerate(sprs) if s is spr), -1)
        order = sorted(range(len(sprs)), key=lambda i: sprs[i].layer)
        pos = order.index(idx)
        h, w = spr.pixels.shape
        base = np.full((h, w), self.camera.background, dtype=np.int16)
        for j in order[:pos]:
            o = sprs[j]
            if o is spr or not o.is_visible:
                continue
            ox, oy = o.x - spr.x, o.y - spr.y
            oh, ow = o.pixels.shape
            x0, x1 = max(0, ox), min(w, ox + ow)
            y0, y1 = max(0, oy), min(h, oy + oh)
            if x1 <= x0 or y1 <= y0:
                continue
            sub = o.pixels[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
            opaque = sub >= 0
            region = base[y0:y1, x0:x1]
            base[y0:y1, x0:x1] = np.where(opaque, sub.astype(np.int16), region)
        vis = remaining & (spr.pixels.astype(np.int16) != base)
        if not vis.any():
            return False, False, owner, None
        cam = self.camera
        arc_scale = min(64 // cam.width, 64 // cam.height)
        x_off = (64 - cam.width  * arc_scale) // 2
        y_off = (64 - cam.height * arc_scale) // 2
        col_idx = np.where(vis.any(axis=0))[0]
        row_idx = np.where(vis.any(axis=1))[0]
        lx, ly = int(col_idx[0]), int(row_idx[0])
        lw = int(col_idx[-1] - lx + 1)
        lh = int(row_idx[-1] - ly + 1)
        bbox = ((spr.x + lx - cam.x) * arc_scale + x_off,
                (spr.y + ly - cam.y) * arc_scale + y_off,
                lw * arc_scale, lh * arc_scale)
        return True, False, owner, bbox

    def _get_hidden_state(self) -> np.ndarray:
        return np.array([self.energy])

    def _get_valid_actions(self) -> list[ActionInput]:
        """Return the list of valid ActionInputs for the current state."""
        actions = [ActionInput(id=GameAction.ACTION5)]
        if self.selected_tile:
            # A tile is selected -> offer all valid slot destinations
            slot_at_sel = self.current_level.get_sprite_at(self.selected_tile.x, self.selected_tile.y, "slot_button")
            assert slot_at_sel
            for slot in self.current_level.get_sprites_by_tag("slot_button"):
                if slot == slot_at_sel or (slot_at_sel.y > DIVIDER_Y and slot.y > DIVIDER_Y):
                    continue
                actions.append(
                    ActionInput(
                        id=GameAction.ACTION6,
                        data={"x": slot.x + 1, "y": slot.y + 1},
                    )
                )
        else:
            # No tile selected -> offer all clickable color tiles
            for tile in self.current_level.get_sprites_by_tag("color_tile"):
                if "sys_click" in tile.tags:
                    actions.append(
                        ActionInput(
                            id=GameAction.ACTION6,
                            data={"x": tile.x + 1, "y": tile.y + 1},
                        )
                    )
        return actions

    def _set_event(self, key: str, value) -> None:
        """Set a semantic event flag (not in the per-frame log; read by the
        post_process of get_action_log())."""
        self._log_state.set_event(key, value)

    # Access to the ActionLogState buffers
    @property
    def action_log(self) -> list[str]:
        return self._log_state._step_log
    @action_log.setter
    def action_log(self, value: list[str]) -> None:
        self._log_state._step_log = value

    @property
    def _frame_action_logs(self) -> list[list[str]]:
        return self._log_state._frames
    @_frame_action_logs.setter
    def _frame_action_logs(self, value: list[list[str]]) -> None:
        self._log_state._frames = value

    def reset_logs(self) -> None:
        self._log_state.reset()
        self._anchor_seen = {}
        self._fade_vis = {}

    def _aggregate_action_log(self, frame_logs: list) -> list:
        """Aggregator called by ActionLogState (passes the recorded _fade_vis)."""
        return sb26_aggregator(frame_logs, fade_vis=self._fade_vis)

    def _note_fade_vis(self, spr, before_color: str, after_color: str,
                       dx: int, dy: int) -> None:
        """Record for a [change] line of a background-color fade whether the sprite is actually shown.

        _sprite_shown checks whether the sprite contributes at least one pixel to
        the arcengine rendering. At dark gray (background color) cursor_box /
        frame_cursor are gone, except where something is drawn below them, so the
        aggregator converts only runs that are really gone into [disappear].

        Not recorded for selected_highlight and bracket_box (see
        _SB26_FADE_VIS_SNAMES): a run that reaches their background color is
        always a disappear.
        """
        if spr.name not in _SB26_FADE_VIS_SNAMES:
            return
        if not (_sb26_in_ramp(spr.name, before_color)
                and _sb26_in_ramp(spr.name, after_color)):
            return
        key = (len(self._log_state._frames), spr.name, f"{dx}_{dy}",
               before_color, after_color)
        try:
            self._fade_vis[key] = bool(self._sprite_shown(spr)[0])
        except Exception:
            pass

    def _compose_summary(self, agg_en: list[str],
                         events: dict) -> list[str]:
        """post_process: default summary lines, then a color filter for anchor lines.

        _emit_anchor_occlusion writes appear/disappear of the anchor (bracket_box)
        only while it is shown, so the color word normally stays. A color word
        is removed from a line if the anchor never drew that color during the
        action. _anchor_seen holds the colors drawn in each frame and the color
        drawn just before hiding / removal.
        """
        en = compose_default_summary(agg_en, events)
        seen = self._anchor_seen
        for i, line in enumerate(en):
            m = re.match(r'^\[(?:appear|disappear)\]:\[bracket_box\]:\[([^\]]*)\]:(.*)$', line)
            if not m:
                continue
            kv = dict(_RE_SB26_PARAM_KV.findall(m.group(1)))
            ok = seen.get(kv.get("position", ""), ())
            desc = m.group(2)
            new = _RE_SB26_ANCHOR_COL_EN.sub(
                lambda mm: mm.group(0) if mm.group(1) in ok else f"The {mm.group(2)}", desc)
            if new != desc:
                en[i] = line[:len(line) - len(desc)] + new
        return en

    def get_action_log_frame(self) -> list[list[str]]:
        return self._log_state.get_frame_logs()

    def get_action_log(self) -> list[str]:
        return self._log_state.get_action_log()

    def get_sprite_status(self) -> list[dict]:
        """Return visible sprite state (sprite_status of the session record).

        Each dict: { spr_id, name, label, tags, x, y, width, height, rotation }
        spr_id = id(spr), stable within session.
        """
        result = []
        for spr in self.current_level.get_sprites():
            if not spr.is_visible:
                continue
            tags     = list(spr._tags) if spr._tags else []
            label    = next(
                (TAG_DISPLAY_NAMES[t] for t in tags if t in TAG_DISPLAY_NAMES),
                spr.name,
            )
            result.append({
                "spr_id":   id(spr),
                "name":     spr.name,
                "label":    label,
                "tags":     tags,
                "x":        spr.x,
                "y":        spr.y,
                "width":    spr.width,
                "height":   spr.height,
                "rotation": spr.rotation,
            })
        return result

    def get_nonsprite_status(self) -> list[dict]:
        """Return non-sprite UI element state (nonsprite_status of the session record).

        Currently: the energy bar rendered at y=DIVIDER_Y.
        Each dict: { name, label, value, max, x, y, width, height }
        """
        result = []
        result.append({
            "name":     "energy_bar",
            "label":    "Energy",
            "value":    self.energy,
            "max":      self.initial_energy,
            "x":        0,
            "y":        DIVIDER_Y,
            "width":    64,
            "height":   1,
        })
        return result

    def get_game_knowledge(self) -> dict:
        """Return GAME_KNOWLEDGE (the description of the game; not sent to the agents or the judges)."""
        return GAME_KNOWLEDGE
