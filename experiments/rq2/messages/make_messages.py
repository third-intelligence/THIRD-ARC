"""Make the RQ2 intervention message of each condition from its GT event.

For Target+Change, for the selected GT event e of a condition, the intervention message is z = g(e) with the template g (Section 3.4).
TEMPLATES holds the message templates, and TEMPLATE_OF gives the template used for each condition. The template is
filled with values of the GT event line (position, bbox, color, angle, and the change stated in the event text).
The message keeps the entity's visible appearance (size, position, color, shape) and its
before/after change; it names no role, rule, correct action or future state.

The conditions are those of ../continuation/conditions.json (model, game, source run, observation step, GT event ID).
The GT event is line `event_id` of the GT of the observation, i.e. of the row of action `step - 1` in
results/rq1/inputs/<source run>/gt.jsonl. The templates `pattern_rows` and `intermediate_region_extent` also use grid values
from the saved frames, stored in frame_values.json per condition (model, game, source_run, step, gt_event_id): the
cells of the event's bbox at its position before and after the action. For `intermediate_region_extent`, `after` is
the first of the grids produced by the action and `value` is the grid value of the region.

    python make_messages.py                      # the message of every condition (CSV on stdout)
    python make_messages.py --compare            # compare with the message recorded in each target_change run
    python make_messages.py --arm target_only --compare  # compare the unchanged cue with each target_only run

With --arm target_only, the message is the cue from conditions_target_only.json, used unchanged.
With --compare, every run of the selected message condition (target_change by default, or target_only) of each condition
must hold the message as `intervention_message` in the `resume.json` of its run archive; the script prints the number
of equal conditions and exits with status 0 only if all are equal.

The message is inserted once, in the first resumed observation request, as a block after the frame and before the
"# TURN:" line (continuation/harness/code/runtime/frame_events.py):

    # Frame events:
    <frame_events>
    - <message line>
    </frame_events>
"""
import argparse
import csv
import io
import json
import re
import string
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO.parent

VERIFIED = ('Verified observation: The following statement accurately describes a visible change '
            'caused by your previous action.\n')
TEMPLATES = {
    'object_move': 'The {w}-by-{h} object moved from ({x},{y}) to ({x1},{y1}).',
    'object_orientation': 'The {w}-by-{h} object at ({x},{y}) changed orientation from {a0} to {a1} degrees.',
    'object_appear': 'A {w}-by-{h} object appeared at ({x},{y}).',
    'region_color': 'The {w}-by-{h} region at ({x},{y}) changed color from {c0} to {c1}.',
    'center_color': 'The center of the {w}-by-{h} object at ({x},{y}) changed color from {c0} to {c1}.',
    'region_change': 'The {w}-by-{h} region at ({x},{y}) changed from {from_color} to {to_color}.',
    'square_lit': 'The {w}-by-{h} square-shaped object at ({x},{y}) lit up {lit_color}.',
    'cross_center_spot_hidden': ('The {spot_color} center spot of the {color} cross-shaped object at ({x},{y}), '
                                 'within its {w}-by-{h} region, changed from visible to not visible.'),
    'shape_orientation_turn': 'The displayed shape at ({x},{y}) changed orientation from {a0}° to {a1}° ({turn}).',
    'region_end_extend': ('The {color} region with its fixed end at ({anchor}) extended; '
                          'its other end moved from ({tip0}) to ({tip1}).'),
    'region_shorten_right': ('The horizontal rectangular region starting at ({x},{y}), {h_word} cells high, '
                             'shortened from {len0_word} cells wide to {len1_word} cells wide; '
                             'its right edge moved left.'),
    'pattern_rows': ('The {w}-by-{h} pattern at ({x},{y}) changed. In the same grid color-number notation, '
                     'its rows before were {rows_before}; its rows after were {rows_after}.'),
    'intermediate_region_extent': ('In an intermediate grid produced by your previous action, the {color} region '
                                   '(grid value {value}) at columns {columns} expanded vertically from rows {rows0} '
                                   'to rows {rows1}: its height changed from {height0} to {height1} cells, '
                                   'while its width remained {width} cells.'),
    'verified_marker_rotation': VERIFIED + 'The {w}×{h} marker at ({x},{y}) rotated {turn}, from {a0}° to {a1}°.',
    'verified_object_move': VERIFIED + 'The {w}×{h} {color} object moved from ({x},{y}) to ({x1},{y1}).',
}

COLOR = r'off white|dark gray|light blue|dark blue|white|black|blue|orange|green|red|yellow|purple|gray|pink|brown'
WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten'}
KEY = ('model', 'game', 'source_run', 'step', 'gt_event_id')


class Event:
    """A GT event line `[type]:[entity]:[attributes]:text` and the frame values of its condition."""

    def __init__(self, line, frames=None):
        m = re.fullmatch(r'\[(\w+)\]:\[([^\]]*)\]:\[([^\]]*)\]:(.*)', line, re.S)
        if not m:
            raise ValueError('not a GT event line')
        self.type, self.entity, attrs, self.text = m.groups()
        self.attrs = {a.split('(')[0]: re.findall(r'\(([^)]*)\)', a) for a in attrs.split(';')}
        self.frames = frames

    def attr(self, name, n):
        values = self.attrs.get(name, [])
        if len(values) < n:
            raise ValueError(f'{name} with {n} value(s) required')
        return values

    def bbox(self):
        w, h = self.attr('bbox', 1)[0].split('_')
        return int(w), int(h)

    def point(self, i):
        x, y = self.attr('position', i + 1)[i].split('_')
        return int(x), int(y)

    def stated(self, pattern):
        m = re.search(pattern, self.text, re.I)
        if not m:
            raise ValueError(f'event text does not match {pattern!r}')
        return [g.lower() for g in m.groups()]

    def patch(self, which):
        if not self.frames:
            raise ValueError('frame values required')
        grid = self.frames[which]
        w, h = self.bbox()
        if len(grid) != h or any(len(r) != w for r in grid):
            raise ValueError('frame values do not match the bbox')
        return grid


def positive(n):
    if n <= 0:
        raise ValueError('positive bbox required')
    return n


def rows(grid):
    return ' / '.join(' '.join(map(str, r)) for r in grid)


def vertical_expansion(e):
    """Extent of the cells holding `value` before and after; the region must keep its columns and grow in height."""
    x, y = e.point(0)
    ext = []
    for which in ('before', 'after'):
        cells = [(x + i, y + j) for j, r in enumerate(e.patch(which)) for i, v in enumerate(r) if v == e.frames['value']]
        cols, rws = sorted({c for c, _ in cells}), sorted({r for _, r in cells})
        if not cells or len(cells) != len(cols) * len(rws) or cols[-1] - cols[0] + 1 != len(cols) \
                or rws[-1] - rws[0] + 1 != len(rws):
            raise ValueError('region is not a filled rectangle')
        ext.append((cols, rws))
    (c0, r0), (c1, r1) = ext
    if c0 != c1 or not (r1[0] <= r0[0] and r0[-1] <= r1[-1] and len(r1) > len(r0)):
        raise ValueError('region did not expand vertically with the same columns')
    span = lambda v: f'{v[0]}–{v[-1]}'
    return dict(columns=span(c0), rows0=span(r0), rows1=span(r1), height0=len(r0), height1=len(r1), width=len(c0))


TIP = r'tip moves from \((\d+,\d+)\) to \((\d+,\d+)\), anchor at \((\d+,\d+)\)'
LENGTHS = r'running right, shrinks from length (\d+) to (\d+)'
FIELDS = {
    'w': lambda e: positive(e.bbox()[0]),
    'h': lambda e: positive(e.bbox()[1]),
    'x': lambda e: e.point(0)[0],
    'y': lambda e: e.point(0)[1],
    'x1': lambda e: e.point(1)[0],
    'y1': lambda e: e.point(1)[1],
    'c0': lambda e: e.attr('color', 2)[0],
    'c1': lambda e: e.attr('color', 2)[1],
    'a0': lambda e: e.attr('angle', 2)[0],
    'a1': lambda e: e.attr('angle', 2)[1],
    'color': lambda e: e.stated(rf'\b({COLOR})\b')[0],
    'from_color': lambda e: e.stated(rf'from ({COLOR}) to ({COLOR})')[0],
    'to_color': lambda e: e.stated(rf'from ({COLOR}) to ({COLOR})')[1],
    'lit_color': lambda e: e.stated(rf'lights up ({COLOR})')[0],
    'spot_color': lambda e: e.stated(rf'its ({COLOR}) center marker turns off')[0],
    'turn': lambda e: e.stated(r'rotates (\d+° (?:counter)?clockwise)')[0],
    'tip0': lambda e: e.stated(TIP)[0],
    'tip1': lambda e: e.stated(TIP)[1],
    'anchor': lambda e: e.stated(TIP)[2],
    'h_word': lambda e: WORDS[positive(e.bbox()[1])],
    'len0_word': lambda e: WORDS[int(e.stated(LENGTHS)[0])],
    'len1_word': lambda e: WORDS[int(e.stated(LENGTHS)[1])],
    'rows_before': lambda e: rows(e.patch('before')),
    'rows_after': lambda e: rows(e.patch('after')),
    'value': lambda e: e.frames['value'],
    **{k: (lambda e, k=k: vertical_expansion(e)[k]) for k in ('columns', 'rows0', 'rows1', 'height0', 'height1', 'width')},
}


# template of each condition (model, game)
TEMPLATE_OF = {
    ('qwen38max', 'ar25'): 'object_move',
    ('qwen38max', 'cd82'): 'object_move',
    ('qwen38max', 'dc22'): 'object_orientation',
    ('qwen38max', 'ft09'): 'region_color',
    ('qwen38max', 'ka59'): 'center_color',
    ('qwen38max', 'lp85'): 'object_move',
    ('qwen38max', 'ls20'): 'verified_marker_rotation',
    ('qwen38max', 'm0r0'): 'object_move',
    ('qwen38max', 'r11l'): 'object_move',
    ('qwen38max', 're86'): 'object_move',
    ('qwen38max', 's5i5'): 'region_shorten_right',
    ('qwen38max', 'sb26'): 'square_lit',
    ('qwen38max', 'sc25'): 'object_orientation',
    ('qwen38max', 'sk48'): 'object_move',
    ('qwen38max', 'su15'): 'object_move',
    ('qwen38max', 'tn36'): 'region_color',
    ('qwen38max', 'tr87'): 'pattern_rows',
    ('qwen38max', 'tu93'): 'object_orientation',
    ('qwen38max', 'vc33'): 'verified_object_move',
    ('qwen38max', 'wa30'): 'object_orientation',
    ('opus5', 'ar25'): 'object_move',
    ('opus5', 'cd82'): 'object_move',
    ('opus5', 'dc22'): 'object_orientation',
    ('opus5', 'ft09'): 'region_color',
    ('opus5', 'ka59'): 'object_move',
    ('opus5', 'lp85'): 'object_move',
    ('opus5', 'ls20'): 'shape_orientation_turn',
    ('opus5', 'm0r0'): 'object_move',
    ('opus5', 'r11l'): 'region_change',
    ('opus5', 're86'): 'cross_center_spot_hidden',
    ('opus5', 's5i5'): 'object_move',
    ('opus5', 'sb26'): 'square_lit',
    ('opus5', 'sc25'): 'object_orientation',
    ('opus5', 'sk48'): 'intermediate_region_extent',
    ('opus5', 'su15'): 'object_appear',
    ('opus5', 'tn36'): 'region_color',
    ('opus5', 'tr87'): 'object_move',
    ('opus5', 'tu93'): 'object_orientation',
    ('opus5', 'vc33'): 'region_end_extend',
    ('opus5', 'wa30'): 'object_move',
}


def render(template, gt_event, frames=None):
    """Message of one GT event line with the named template."""
    fmt = TEMPLATES[template]
    e = Event(gt_event, frames)
    names = {f for _, f, _, _ in string.Formatter().parse(fmt) if f}
    return fmt.format(**{n: FIELDS[n](e) for n in names})


def conditions(root=REPO, arm='target_change'):
    """The conditions with their GT event, template and message (GT from results/rq1/inputs/)."""
    frames = {tuple(str(f[k]) for k in KEY): f for f in json.loads((HERE / 'frame_values.json').read_text(encoding='utf-8'))}
    out = []
    filename = 'conditions_target_only.json' if arm == 'target_only' else 'conditions.json'
    for c in json.loads((root / 'rq2/continuation' / filename).read_text(encoding='utf-8'))['conditions']:
        trial = c['source_cell'].rsplit('_s', 1)[1]
        rows = [json.loads(l) for l in (ROOT / 'results/rq1/inputs' / c['source_cell'] / 'gt.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
        gt_row = next(r for r in rows if r['action_idx'] == c['step'] - 1)
        x = dict(model=c['model'], game=c['game'], mechanic=c['mechanic'], source_run=trial, step=str(c['step']),
                 gt_event_id=str(c['event_id']), gt_event=gt_row['action_log'][c['event_id'] - 1],
                 template=TEMPLATE_OF[(c['model'], c['game'])])
        x['message'] = c['cue'] if arm == 'target_only' else render(x['template'], x['gt_event'], frames.get(tuple(x[k] for k in KEY)))
        out.append(x)
    return out


def recorded(model, game, arm='target_change'):
    """Message sent in every run of the selected message condition of a condition (resume.json of the run archive in logs/rq2/)."""
    texts = []
    for r in csv.DictReader((ROOT / 'results/rq2/aggregate/inputs/rq2_runs.csv').open(newline='')):
        if r['model'] == model and r['game'] == game and r['arm'] == arm:
            with tarfile.open(ROOT / r['path']) as tf:
                resume = json.load(io.TextIOWrapper(tf.extractfile('resume.json'), encoding='utf-8'))
            texts.append(resume['intervention_message'])
    return texts


def main():
    ap = argparse.ArgumentParser(description='Make Target+Change messages from GT events or use the Target-only cue unchanged.')
    ap.add_argument('--arm', choices=['target_change', 'target_only'], default='target_change', help='message condition; target_only uses the cue unchanged from conditions_target_only.json')
    ap.add_argument('--compare', action='store_true', help='compare with the messages recorded in every run of the message condition selected by --arm')
    a = ap.parse_args()
    conds = conditions(arm=a.arm)
    if not a.compare:
        w = csv.DictWriter(sys.stdout, fieldnames=list(conds[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(conds)
        return 0
    equal = runs = 0
    for c in conds:
        texts = recorded(c['model'], c['game'], a.arm)
        runs += len(texts)
        if texts and all(t == c['message'] for t in texts):
            equal += 1
        else:
            print(f"{c['model']} {c['game']}: {c['message']!r} != {sorted(set(map(repr, texts)))}", file=sys.stderr)
    print(f'{equal}/{len(conds)} conditions ({runs} {a.arm} runs)')
    return 0 if conds and equal == len(conds) else 1


if __name__ == '__main__':
    sys.exit(main())
