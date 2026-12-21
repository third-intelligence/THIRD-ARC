"""Session records of the game server as written to sessions/ (the server's layout: header keys indented by 2, one frame
per line). Only the fields listed below are written."""
import json
import re

# Header fields that are written. The other header fields of the server's record (session id, start and end time, and
# game_knowledge: the description of the game kept in its source code, sent neither to the agent nor to the judges) are
# not written.
SESSION_FIELDS = ('game_id', 'format_version', 'total_frames', 'final_state', 'frames')
# Fields of each frame that are written (the reasoning field of the recorded actions is not written).
FRAME_FIELDS = (
    'frame_index',
    'action_index',
    'action',
    'state',
    'levels',
    'action_log',
    'action_log_frame',
    'sprite_status',
    'nonsprite_status',
    'sprite_masks',
    'nonsprite_masks',
    'frame',
    'click_x',
    'click_y',
)
# Fields of the entries of sprite_status and nonsprite_status that are written.
STATUS_FIELDS = ('spr_id', 'name', 'label', 'value', 'max', 'tags', 'x', 'y', 'width', 'height', 'rotation', 'selected')
STATUS_LISTS = ('sprite_status', 'nonsprite_status')


def keep_fields(frame):
    """The frame with only FRAME_FIELDS, and with only STATUS_FIELDS in the entries of its status lists."""
    out = {}
    for k, v in frame.items():
        if k not in FRAME_FIELDS:
            continue
        if k in STATUS_LISTS and isinstance(v, list):
            v = [{f: x for f, x in e.items() if f in STATUS_FIELDS} if isinstance(e, dict) else e for e in v]
        out[k] = v
    return out


def dump_frame(frame):
    return json.dumps(keep_fields(frame), ensure_ascii=False, separators=(',', ':'))


def dump_session(obj):
    parts = []
    for k, v in obj.items():
        if k == 'frames' and isinstance(v, list):
            if v:
                body = ',\n'.join('    ' + json.dumps(f, ensure_ascii=False, separators=(',', ':')) for f in v)
                parts.append(f'  "{k}": [\n{body}\n  ]')
            else:
                parts.append(f'  "{k}": []')
        else:
            s = json.dumps(v, indent=2, ensure_ascii=False)
            s = s.replace('\n', '\n  ')
            parts.append(f'  "{k}": {s}')
    return '{\n' + ',\n'.join(parts) + '\n}\n'


_KV = re.compile(r'^(\s*)"([^"]+)": (.*?)(,?)$')


def _closing(lines, i, indent):
    """Index of the line that closes the structure opened on line i (same indentation)."""
    for j in range(i + 1, len(lines)):
        if lines[j].startswith(indent) and lines[j][len(indent):len(indent) + 1] in ('}', ']') and \
                (len(lines[j]) == len(indent) + 1 or lines[j][len(indent) + 1] == ','):
            return j
    raise ValueError('unbalanced')


def clean_session_lines(text):
    """Keep SESSION_FIELDS of the header and the listed fields of each frame (keep_fields), keeping the server's
    layout of the other lines byte for byte. Falls back to dump_session when the layout is not recognized."""
    obj = json.loads(text)
    expected = {k: v for k, v in obj.items() if k in SESSION_FIELDS}
    if isinstance(expected.get('frames'), list):
        expected['frames'] = [keep_fields(f) if isinstance(f, dict) else f for f in expected['frames']]
    lines = text.split('\n')
    out = []
    i = 0
    try:
        while i < len(lines):
            line = lines[i]
            m = _KV.match(line)
            if m:
                ind, key, val, comma = m.groups()
                if len(ind) == 2 and key not in SESSION_FIELDS:
                    if val in ('{', '['):
                        j = _closing(lines, i, ind)
                        comma = ',' if lines[j].endswith(',') else ''
                        i = j
                    if not comma and out and out[-1].endswith(','):
                        out[-1] = out[-1][:-1]
                    i += 1
                    continue
                if key == 'frames' and val not in ('{', '['):
                    v = [keep_fields(f) if isinstance(f, dict) else f for f in json.loads(val)]
                    line = f'{ind}"{key}": ' + json.dumps(v, ensure_ascii=False, separators=(',', ':')) + comma
            elif line.lstrip().startswith('{"frame_index"'):
                ind = line[:len(line) - len(line.lstrip())]
                body = line.strip()
                comma = ',' if body.endswith(',') else ''
                line = ind + dump_frame(json.loads(body[:-1] if comma else body)) + comma
            out.append(line)
            i += 1
        new = '\n'.join(out)
        if json.loads(new) == expected:
            return new
    except (ValueError, IndexError):
        pass
    return dump_session(expected)
