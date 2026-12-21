"""Compare the explain runs with the paired RQ1 runs (no model calls).

Reads <aggregate>/{rq1,explain}/derived/events.csv and outputs/primary_summary.csv (aggregate.sh), the paper's
results/rq1/aggregate/derived/events.csv (for the 50 game-mechanic pairs of the main results), and the recordings in
logs/explain/ and logs/rq1/ (levels completed). Writes to <aggregate>/:
  table_rq1_format.csv   per judge and model: fully correct, unreported and misreported rates (RQ1 aggregation),
                         rq1 and explain, over the same runs
  points.csv             per judge, model and game: the same rates and the levels completed in 50 actions
  denominators.csv       per judge, model and condition: games, main game-mechanic pairs and GT events, and the fully
                         correct rate over the pairs observed in both conditions (shared support)
Misreported = reported with a wrong entity or a wrong content (entity_error + content_error).
"""
import argparse, csv, gzip, io, json
from pathlib import Path
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--aggregate', type=Path, default=Path('work/explain/aggregate'))
a = ap.parse_args(); A = a.aggregate
H = Path(__file__).resolve().parent
MOD = ['gemma', 'qwen27b', 'qwen38max', 'opus5']
LAB = {'gemma': 'Gemma4 31B', 'qwen27b': 'Qwen3.8-27B', 'qwen38max': 'Qwen3.8-Max', 'opus5': 'Opus5'}
runs = list(csv.DictReader((H / 'runs.csv').open()))
conds = [c for c in ('rq1', 'explain') if (A / c / 'derived/events.csv').exists()]
paper = pd.read_csv('results/rq1/aggregate/derived/events.csv')

def rates(cond):
    e = pd.read_csv(A / cond / 'derived/events.csv'); rows = []
    for j in ('sol', 'glm'):
        g = paper[paper.judge == j].groupby(['game', 'gimmick']).model.nunique(); common = set(g[g == 4].index)
        ej = e[(e.judge == j).to_numpy() & np.array([(x, y) in common for x, y in zip(e.game, e.gimmick)], dtype=bool)].copy()
        ej['misreported'] = ((ej.reported == 1) & ((ej.entity == 0) | (ej.content == 0))).astype(int)
        for (m, gm), d in ej.groupby(['model', 'game']):
            r = d.groupby('gimmick')[['full', 'unreported', 'misreported']].mean().mean()
            rows.append(dict(judge=j, model=m, game=gm, **{f'{k}_{cond}': r[k] for k in ('full', 'unreported', 'misreported')},
                             **{f'events_{cond}': len(d)}))
    return pd.DataFrame(rows)

def levels(path):
    with gzip.open(path, 'rt') as f:
        return max(int(json.loads(l)['data'].get('levels_completed') or 0) for l in f if '"frame"' in l)

lv = pd.DataFrame([dict(model=r['model'], game=r['game'],
                        levels_rq1=levels(f"logs/rq1/{r['rq1_run_id']}/recording.jsonl.gz"),
                        levels_explain=levels(f"logs/explain/{r['run_id']}/recording.jsonl.gz")) for r in runs])
pts = None
for c in conds:
    d = rates(c); pts = d if pts is None else pts.merge(d, on=['judge', 'model', 'game'], how='outer')
lvj = pd.concat([lv.assign(judge=j) for j in ('sol', 'glm')])
pts = pts.merge(lvj, on=['judge', 'model', 'game'], how='outer').sort_values(['judge', 'model', 'game'])
pts.to_csv(A / 'points.csv', index=False, float_format='%.6f')
tab = []
for c in conds:
    s = pd.read_csv(A / c / 'outputs/primary_summary.csv')
    s['misreported'] = s.entity_error + s.content_error
    for r in s.itertuples():
        tab.append(dict(judge=r.judge, model=r.model, condition=c, runs=pd.read_csv(A / c / 'derived/events.csv').query('judge == @r.judge and model == @r.model').cell.nunique(),
                        fully_correct=r.full, unreported=r.unreported, misreported=r.misreported))
pd.DataFrame(tab).sort_values(['judge', 'model', 'condition']).to_csv(A / 'table_rq1_format.csv', index=False, float_format='%.6f')
if conds == ['rq1', 'explain']:
    # denominators: games, main pairs and events per model x condition x judge
    den = []
    ev = {c: pd.read_csv(A / c / 'derived/events.csv') for c in conds}
    for j in ('sol', 'glm'):
        g = paper[paper.judge == j].groupby(['game', 'gimmick']).model.nunique(); common = set(g[g == 4].index)
        sub = {c: ev[c][(ev[c].judge == j).to_numpy() & np.array([(x, y) in common for x, y in zip(ev[c].game, ev[c].gimmick)], dtype=bool)] for c in conds}
        for m in sorted(set(sub['rq1'].model) | set(sub['explain'].model)):
            pairs = {c: set(zip(sub[c][sub[c].model == m].game, sub[c][sub[c].model == m].gimmick)) for c in conds}
            shared = pairs['rq1'] & pairs['explain']
            for c in conds:
                d = sub[c][sub[c].model == m]
                ds = d[[(x, y) in shared for x, y in zip(d.game, d.gimmick)]]
                den.append(dict(judge=j, model=m, condition=c, games=d.game.nunique(), main_pairs=len(pairs[c]), events=len(d),
                                fully_correct=d.groupby(['game', 'gimmick']).full.mean().groupby('game').mean().mean(),
                                shared_games=ds.game.nunique(), shared_pairs=len(shared), shared_events=len(ds),
                                fully_correct_shared=ds.groupby(['game', 'gimmick']).full.mean().groupby('game').mean().mean()))
    pd.DataFrame(den).to_csv(A / 'denominators.csv', index=False, float_format='%.6f')
# Keep point estimates in the explain comparison outputs.
interval_columns = {'unreported_lo', 'unreported_hi', 'full_lo', 'full_hi', 'lo', 'hi'}
for c in conds:
    for name in ('primary_summary.csv', 'selective_summary.csv'):
        path = A / c / 'outputs' / name
        raw = path.read_bytes()
        rows = list(csv.reader(io.StringIO(raw.decode(), newline='')))
        keep = [i for i, col in enumerate(rows[0]) if col not in interval_columns]
        if len(keep) != len(rows[0]):
            out = io.StringIO(newline='')
            writer = csv.writer(out, lineterminator='\r\n' if b'\r\n' in raw else '\n')
            writer.writerows([[row[i] for i in keep] for row in rows])
            path.write_bytes(out.getvalue().encode())
print('wrote', A)
