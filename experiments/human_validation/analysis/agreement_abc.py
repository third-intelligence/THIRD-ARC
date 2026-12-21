#!/usr/bin/env python3
"""Aggregate event-side agreement from the supplied human-validation labels.

Run from the repository root:
  python3 experiments/human_validation/analysis/agreement_abc.py
Only the Python standard library is required.
"""
import argparse
from collections import Counter
from fractions import Fraction
import csv
import json
from pathlib import Path

FIELDS = ('reported', 'entity', 'content')
KEYS = ['sample_id', 'game', *FIELDS, 'candidates', 'target_gt',
        'reasoning_log', 'all_gt', 'sol', 'glm']
METRICS = ('reported', 'entity', 'content', 'tuple', 'full')
NAMES = {'reported': 'Reported', 'entity': 'Entity*', 'content': 'Content*',
         'tuple': 'Exact tuple', 'full': 'Fully correct'}


def triple(row):
    t = tuple(row[k] for k in FIELDS)
    assert all(x is None or type(x) is int for x in t)
    assert t in ((0, None, None), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1))
    return t


def measure(items, metric):
    eligible = [(sid, a, b) for sid, a, b in items
                if metric not in ('entity', 'content') or a[0] == b[0] == 1]
    def project(t):
        if metric == 'tuple':
            return t
        if metric == 'full':
            return int(t == (1, 1, 1))
        return t[FIELDS.index(metric)]
    left = [project(a) for _, a, _ in eligible]
    right = [project(b) for _, _, b in eligible]
    n = len(eligible)
    k = sum(a == b for a, b in zip(left, right))
    po = Fraction(k, n) if n else None
    result = dict(k=k, n=n, agreement=float(po) if n else None,
                  percent=float(100 * po) if n else None)
    if metric in ('reported', 'tuple', 'full'):
        ac, bc = Counter(left), Counter(right)
        pe = Fraction(sum(ac[c] * bc[c] for c in ac.keys() | bc.keys()), n*n) if n else None
        kap = (po - pe) / (1 - pe) if n and pe != 1 else None
        result.update(expected=float(pe) if pe is not None else None,
                      kappa=float(kap) if kap is not None else None)
    return result


def pair_name(a, b):
    names = {'A': 'Rater A', 'B': 'Rater B', 'C': 'Rater C', 'sol': 'Sol', 'glm': 'GLM'}
    return names[a] + '–' + names[b] + (' (reference)' if (a, b) == ('glm', 'sol') else '')


def aggregate(labels):
    results = {}
    for q in (1, 2):
        rows = labels['B', q]
        ids = list(rows)
        assert set(ids) == set(labels['C', q]) and len(ids) == 50
        pairs = [('B', 'C')]
        if q == 1:
            assert set(ids) <= set(labels['A', 1])
            pairs += [('A', 'B'), ('A', 'C'), ('A', 'sol'), ('A', 'glm')]
        pairs += [('B', 'sol'), ('B', 'glm'), ('C', 'sol'), ('C', 'glm'), ('glm', 'sol')]
        for sid in ids:
            for letter in (('A', 'C') if q == 1 else ('C',)):
                assert all(rows[sid][k] == labels[letter, q][sid][k]
                           for k in KEYS if k not in FIELDS)
        def get(sid, who):
            return triple(labels[who, q][sid] if who in 'ABC' else rows[sid][who])
        comparisons = []
        for a, b in pairs:
            items = [(sid, get(sid, a), get(sid, b)) for sid in ids]
            comparisons.append(dict(pair=pair_name(a, b), left=a, right=b, N=len(items),
                                    metrics={m: measure(items, m) for m in METRICS}))
        games = dict(sorted(Counter(r['game'] for r in rows.values()).items()))
        assert len(games) == 20 and min(games.values()) == 2 and max(games.values()) == 4
        section = dict(N=50, games=20, items_per_game=games, sample_ids=ids, comparisons=comparisons)
        if q == 2:
            arms = Counter()
            for row in rows.values():
                cell = row['candidates'][0]['cell']
                assert ('_none_' in cell) != ('_target_change_' in cell)
                arms['baseline' if '_none_' in cell else 'intervention'] += 1
            section['conditions'] = dict(sorted(arms.items()))
        results['RQ' + str(q)] = section
    rows = labels['A', 1]
    assert len(rows) == 200
    comparisons = []
    for judge in ('sol', 'glm'):
        items = [(sid, triple(r), triple(r[judge])) for sid, r in rows.items()]
        comparisons.append(dict(pair=pair_name('A', judge), left='A', right=judge, N=200,
                                metrics={m: measure(items, m) for m in METRICS}))
    results['A_RQ1_200'] = dict(N=200, games=20, sample_ids=list(rows), comparisons=comparisons)
    return dict(parameters=dict(weighting='pooled items', kappa='unweighted Cohen',
                                conditional='entity/content: both reported=1',
                                tuple='exact reported/entity/content tuple',
                                full='binary indicator of tuple (1,1,1)'), results=results)


def write_outputs(data, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'agreement_abc.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    columns = ['scope', 'pair', 'metric', 'k', 'n', 'percent', 'kappa']
    records = []
    md = ['| Scope | Pair | Judgment | k/n | % | κ |', '|---|---|---|---:|---:|---:|']
    tex = []
    for scope, section in data['results'].items():
        for pair in section['comparisons']:
            for metric, d in pair['metrics'].items():
                pct = 'NA' if d['percent'] is None else f"{d['percent']:.1f}"
                kap = '--' if 'kappa' not in d else 'NA' if d['kappa'] is None else f"{d['kappa']:.3f}"
                records.append(dict(scope=scope, pair=pair['pair'], metric=metric, k=d['k'], n=d['n'],
                                    percent=d['percent'], kappa=d.get('kappa')))
                md.append(f"| {scope} | {pair['pair']} | {NAMES[metric]} | {d['k']}/{d['n']} | {pct} | {kap} |")
                tex.append(' & '.join([scope.replace('_', r'\_'), pair['pair'].replace('–', '--'),
                                       NAMES[metric].replace('*', r'$^*$'), f"{d['k']}/{d['n']} ({pct})", kap]) + r' \\')
    md += ['', 'Entity* and Content* use only items with reported=1 for both members of the pair.',
           'RQ1 uses 50 shared items. A_RQ1_200 reports Rater A on all 200 RQ1 items.',
           'Exact tuple compares all three labels; fully correct compares whether the tuple is (1,1,1).']
    (out / 'agreement_abc.md').write_text('\n'.join(md) + '\n')
    (out / 'table_rows_abc.tex').write_text('\n'.join(tex) + '\n')
    with (out / 'agreement_abc.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(records)


def main():
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--labels', type=Path, default=root / 'results/human_validation/labels')
    ap.add_argument('--out', type=Path, default=root / 'results/human_validation')
    args = ap.parse_args()
    labels = {}
    for letter, q in [('A', 1), ('B', 1), ('B', 2), ('C', 1), ('C', 2)]:
        rows = json.loads((args.labels / f'joined_rater_{letter}_rq{q}.json').read_text())
        assert all(list(r) == KEYS for r in rows)
        assert len(rows) == len({r['sample_id'] for r in rows})
        for r in rows:
            for t in (r, r['sol'], r['glm']):
                triple(t)
        labels[letter, q] = {r['sample_id']: r for r in rows}
    write_outputs(aggregate(labels), args.out)
    print('Wrote agreement tables for RQ1, RQ2, and the 200-item Rater A sample.')


if __name__ == '__main__':
    main()
