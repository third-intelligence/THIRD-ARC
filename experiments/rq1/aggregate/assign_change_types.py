#!/usr/bin/env python3
"""Assign each mechanic one type of change from its description in the illustrated guide (Appendix E.8; Appendix G.5).

The descriptions are read from mechanic_descriptions.csv (column observed_change). Keywords are matched by stem, case-insensitively, in this
order: movement, color/state, counter/size, appear/disappear; the first type with a matching keyword is assigned.
A keyword of several words matches consecutive words of the description, each word containing the corresponding stem.

By default the result is checked row by row against change_types.csv (the table used by rq1_statistics.py);
--out writes the built table.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

KEYWORDS = [  # (type, stems), in matching order
    ('movement', ['move', 'shift', 'rotat', 'fall', 'push', 'chang position']),
    ('color_state', ['color', 'turn on', 'turn off', 'light up', 'flash', 'becom', 'chang shape']),
    ('counter_size', ['shorten', 'grow', 'fill', 'empt', 'count', 'by one']),
    ('appear_disappear', ['appear', 'disappear', 'add', 'remov']),
]
PATTERNS = [(t, [re.compile(r'\b' + r'\s+'.join(rf'\w*{re.escape(w)}\w*' for w in stem.split()) + r'\b', re.I) for stem in stems])
            for t, stems in KEYWORDS]


def assign(description):
    for change_type, patterns in PATTERNS:
        if any(p.search(description) for p in patterns):
            return change_type
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--guide', type=Path, default=HERE / 'mechanic_descriptions.csv')
    ap.add_argument('--check', type=Path, default=HERE / 'change_types.csv', help='table to compare with')
    ap.add_argument('--events', type=Path, default=HERE.parents[2] / 'results/rq1/aggregate/derived/events.csv', help='encountered game-mechanic pairs')
    ap.add_argument('--out', type=Path, help='write the built table here')
    a = ap.parse_args()
    encountered = {(r['game'], r['gimmick']) for r in csv.DictReader(a.events.open(newline=''))}
    guide = [r for r in csv.DictReader(a.guide.open(newline='')) if (r['game'], r['mechanic']) in encountered]
    order = [t for t, _ in KEYWORDS]
    rows = [{'game': r['game'], 'mechanic': r['mechanic'], 'change_type': assign(r['observed_change'])} for r in guide]
    unmatched = [f"{r['game']} {r['mechanic']}" for r in rows if r['change_type'] is None]
    if unmatched:
        sys.exit(f'no keyword matched: {unmatched}')
    rows.sort(key=lambda r: order.index(r['change_type']))  # stable: guide order within each type
    if a.out:
        with a.out.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['game', 'mechanic', 'change_type'], lineterminator='\n')
            w.writeheader(); w.writerows(rows)
    counts = {t: sum(r['change_type'] == t for r in rows) for t in order}
    print(f'{len(rows)} mechanics: ' + ', '.join(f'{t} {n}' for t, n in counts.items()))
    if a.check:
        ref = list(csv.DictReader(a.check.open(newline='')))
        diff = [(i + 2, r, s) for i, (r, s) in enumerate(zip(rows, ref)) if r != s]
        if len(ref) != len(rows) or diff:
            for line, r, s in diff:
                print(f'line {line}: built {r}, table {s}', file=sys.stderr)
            sys.exit(f'differs from {a.check} ({len(rows)} built, {len(ref)} in table, {len(diff)} rows differ)')
        print(f'identical to {a.check.name}, row by row')


if __name__ == '__main__':
    main()
