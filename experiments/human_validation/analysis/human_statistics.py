"""Agreement among the human evaluator, GLM and Sol on the 200 items (Appendix F.3,
Tables 40-41, Figures 22-23): Po, Pe and unweighted kappa with equal game weights, event-level
stratified and run-level cluster bootstrap (10,000 draws, seed 20260918),
conditional entity/content agreement, paired GLM-minus-Sol differences.
Reads results/human_validation/labels/joined_rater_A_rq1.json and writes statistics.json and
per_game.csv to work/human_validation/analysis/out (or --out)."""

from pathlib import Path
import json, numpy as np, collections

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
import argparse

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument('--labels', type=Path, default=REPO / 'results/human_validation/labels/joined_rater_A_rq1.json')
_ap.add_argument('--out', type=Path, default=REPO / 'work/human_validation/analysis/out', help='output directory')
_args = _ap.parse_args()
OUT = _args.out
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads(_args.labels.read_text())
N = len(R)
B = 10000
seed = 20260918
G = np.array([r['game'] for r in R])
games = sorted(set(G))
cells = np.array([r['candidates'][0]['cell'] for r in R])
fields = ['reported', 'entity', 'content']
tuples = {
    j: [tuple(r[k] for k in fields) if j == 'human' else tuple(r[j][k] for k in fields) for r in R]
    for j in ['human', 'glm', 'sol']
}
levels = [(0, None, None), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
lab = {j: np.array([levels.index(t) for t in ts]) for j, ts in tuples.items()}
V = {j: {'reported': (a > 0).astype(int), 'tuple': a, 'full': (a == 4).astype(int)} for j, a in lab.items()}
rng = np.random.default_rng(seed)
W = np.zeros((B, N))
C = np.zeros_like(W)
# Each weight row assigns 1/20 mass to each game.
for g in games:
    ix = np.flatnonzero(G == g)
    assert len(ix) == 10
    W[:, ix] = rng.multinomial(10, np.repeat(0.1, 10), size=B) / 200
    cs = np.unique(cells[ix])
    draw = rng.multinomial(len(cs), np.repeat(1 / len(cs), len(cs)), size=B)
    cw = draw[:, np.searchsorted(cs, cells[ix])]
    C[:, ix] = cw / cw.sum(1)[:, None] / 20
w0 = np.ones((1, N)) / N
pairs = [('glm', 'sol'), ('sol', 'human'), ('glm', 'human')]


def stats(a, b, w):
    po = w @ (a == b)
    pe = np.zeros(len(w))
    for k in np.union1d(a, b):
        pe += (w @ (a == k)) * (w @ (b == k))
    return po, pe, (po - pe) / (1 - pe)


def interval(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


result = []
for ja, jb in pairs:
    for m in ['reported', 'tuple', 'full']:
        a, b = V[ja][m], V[jb][m]
        point = stats(a, b, w0)
        ev = stats(a, b, W)
        cl = stats(a, b, C)
        result.append(
            dict(
                pair=ja + '-' + jb,
                metric=m,
                agreement=float(point[0][0]),
                expected=float(point[1][0]),
                kappa=float(point[2][0]),
                ci_event=interval(ev[0]),
                kappa_ci_event=interval(ev[2]),
                ci_cluster=interval(cl[0]),
                kappa_ci_cluster=interval(cl[2]),
            )
        )
diffs = []
for m in ['reported', 'tuple', 'full']:
    h = V['human'][m]
    diff = (V['glm'][m] == h).astype(int) - (V['sol'][m] == h).astype(int)
    diffs.append(
        dict(
            metric=m,
            difference=float(diff.mean()),
            glm_only=int((diff == 1).sum()),
            sol_only=int((diff == -1).sum()),
            ci_event=interval(W @ diff),
            ci_cluster=interval(C @ diff),
        )
    )
# Conditional entity/content rates: pooled and game-macro, with eligibility recomputed in every draw.
conditionals = []
for ja, jb in pairs:
    for k, name in [(1, 'entity'), (2, 'content')]:
        eligible = np.array([a[0] == b[0] == 1 for a, b in zip(tuples[ja], tuples[jb])])
        agree = np.array([a[k] == b[k] for a, b in zip(tuples[ja], tuples[jb])])
        rates = []
        omit = []
        for ww in [w0, W, C]:
            numer = np.stack([ww[:, G == g] @ (agree & eligible)[G == g] for g in games], axis=1)
            denom = np.stack([ww[:, G == g] @ eligible[G == g] for g in games], axis=1)
            with np.errstate(invalid='ignore', divide='ignore'):
                game_rates = numer / denom
            assert np.isfinite(np.nanmean(game_rates, axis=1)).all()
            rates.append(np.nanmean(game_rates, axis=1))
            omit.append(int((denom == 0).any(1).sum()))
        conditionals.append(
            dict(
                pair=ja + '-' + jb,
                metric=name,
                numerator=int((agree & eligible).sum()),
                denominator=int(eligible.sum()),
                pooled=float(agree[eligible].mean()),
                macro=float(rates[0][0]),
                ci_event=interval(rates[1]),
                ci_cluster=interval(rates[2]),
                draws_omitting_empty_games_event=omit[1],
                draws_omitting_empty_games_cluster=omit[2],
            )
        )
conf = {}
for j in ['sol', 'glm']:
    conf[j] = {
        m: [[int(((V['human'][m] == a) & (V[j][m] == b)).sum()) for b in range(2)] for a in range(2)]
        for m in ['reported', 'full']
    }
out = dict(
    n=N,
    games=20,
    runs=len(set(cells)),
    observations=len(set((r['candidates'][0]['cell'], r['candidates'][0]['step']) for r in R)),
    B=B,
    seed=seed,
    metrics=result,
    paired_differences=diffs,
    conditional=conditionals,
    confusion=conf,
    distribution={j: collections.Counter(str(t) for t in ts) for j, ts in tuples.items()},
    runs_per_game={g: len(set(cells[G == g])) for g in games},
)
(OUT / 'statistics.json').write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ['n', 'runs', 'observations', 'metrics', 'paired_differences']}, indent=2))

import pandas as pd

bygame = []
for ja, jb in pairs:
    for game in games:
        ix = G == game
        for metric in ['reported', 'tuple', 'full']:
            a, b = V[ja][metric][ix], V[jb][metric][ix]
            same = a == b
            bygame.append(
                dict(
                    pair=ja + '-' + jb,
                    metric=metric,
                    game=game,
                    numerator=int(same.sum()),
                    denominator=len(same),
                    agreement=float(same.mean()),
                )
            )
pd.DataFrame(bygame).to_csv(OUT / 'per_game.csv', index=False)
