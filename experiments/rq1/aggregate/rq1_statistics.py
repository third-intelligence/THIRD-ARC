"""RQ1 aggregate statistics, tables, and figure data from the derived judgment tables (no model calls).

Run build_records.py first. Requires numpy, pandas, scipy.
Reads work/rq1/aggregate/derived/ (or --data) and writes CSV/JSON files to work/rq1/aggregate/outputs/ (or --out;
file names follow the paper's tables and figures).
With --own-runs (on the output of build_records.py --own-runs), the models are those of --data, and the main rates use
the game-mechanic pairs of the paper's main results (the 50 pairs that all four models of the paper encounter, read
from --paper-data), so that they compare with Figure 2 (left) and Table 39.
"""
import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ap = argparse.ArgumentParser()
ap.add_argument('--data', type=Path, default=REPO / 'work/rq1/aggregate/derived')
ap.add_argument('--out', type=Path, default=REPO / 'work/rq1/aggregate/outputs')
ap.add_argument('--own-runs', action='store_true', help='aggregate the runs of --data (build_records.py --own-runs)')
ap.add_argument('--paper-data', type=Path, default=REPO / 'results/rq1/aggregate/derived', help="with --own-runs: the paper's derived tables")
args = ap.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ['gemma', 'qwen27b', 'qwen38max', 'opus5']
JUDGES = ['sol', 'glm']

e = pd.read_csv(args.data / 'events.csv')
cl = pd.read_csv(args.data / 'claims.csv')
st = pd.read_csv(args.data / 'steps.csv')
pa = pd.read_csv(args.data / 'event_agreement.csv')
for c in ['event_gimmicks', 'unsupported_gimmicks']:
    st[c] = st[c].map(ast.literal_eval)
types = pd.read_csv(HERE / 'change_types.csv').rename(columns={'mechanic': 'gimmick'})
if args.own_runs:
    from assign_change_types import assign
    known = set(zip(types.game, types.gimmick))
    encountered = set(zip(e.game, e.gimmick))
    extra = [dict(game=r['game'], gimmick=r['mechanic'], change_type=assign(r['observed_change']))
             for r in csv.DictReader((HERE / 'mechanic_descriptions.csv').open())
             if (r['game'], r['mechanic']) in encountered - known]
    types = pd.concat([types, pd.DataFrame(extra)], ignore_index=True)
e = e.merge(types, on=['game', 'gimmick'], how='left')
assert e.change_type.notna().all()
if args.own_runs:
    MODELS = [m for m in MODELS if m in set(e.model)] + sorted(set(e.model) - set(MODELS))


def write(df, name, index=False):
    df.to_csv(OUT / name, index=index)


def dump(obj, name):
    (OUT / name).write_text(json.dumps(obj, indent=2) + '\n')


# ---------------------------------------------------------------- per game x mechanic x model
group = e.groupby(['judge', 'model', 'game', 'gimmick']).agg(
    n=('full', 'size'), full=('full', 'sum'), reported=('reported', 'sum'), unreported=('unreported', 'sum')).reset_index()
group['full_rate'] = group.full / group.n
group['unreported_rate'] = group.unreported / group.n
write(group, 'game_mechanic_scores.csv')  # Figures 25-29

# common set: game x mechanic pairs with GT events for all four models (per judge)
common = {}
paper = pd.read_csv(args.paper_data / 'events.csv') if args.own_runs else None
for j in JUDGES:
    g = (paper[paper.judge == j] if args.own_runs else group[group.judge == j]).groupby(['game', 'gimmick']).model.nunique()
    common[j] = set(g[g == 4].index)
selmask = np.array([(r.game, r.gimmick) in common[r.judge] for r in e.itertuples()])
primary = e[selmask].copy()
primary['unreported_no_prior'] = ((primary.reported == 0) & (primary.prior == 0)).astype(int)
primary['unreported_prior'] = ((primary.reported == 0) & (primary.prior == 1)).astype(int)
primary['entity_error'] = ((primary.reported == 1) & (primary.entity == 0)).astype(int)
primary['content_error'] = ((primary.reported == 1) & (primary.entity == 1) & (primary.content == 0)).astype(int)
METRIC = ['unreported', 'full', 'unreported_no_prior', 'unreported_prior', 'entity_error', 'content_error']


def agg(df, cols):
    """Pool events within game x mechanic, then average over mechanics, then over games."""
    return df.groupby(['game', 'gimmick'])[cols].mean().groupby('game').mean().mean()


def boot(df, cols, nboot=1000):
    """Run-cluster bootstrap: resample the five runs within each game, same weights for all mechanics of a game."""
    rng = np.random.default_rng(20260918)
    blocks = []
    for game, gdf in df.groupby('game', sort=True):
        sums = gdf.groupby(['gimmick', 'seed'])[cols].sum()
        cnt = gdf.groupby(['gimmick', 'seed']).size()
        gims = sorted(gdf.gimmick.unique()); seeds = [1, 2, 3, 4, 5]
        ind = pd.MultiIndex.from_product([gims, seeds], names=['gimmick', 'seed'])
        num = sums.reindex(ind, fill_value=0).to_numpy().reshape(len(gims), 5, len(cols))
        den = cnt.reindex(ind, fill_value=0).to_numpy().reshape(len(gims), 5)
        draw = rng.integers(0, 5, size=(nboot, 5))
        weights = np.array([(draw == i).sum(axis=1) for i in range(5)]).T
        bn = np.einsum('gsc,bs->bgc', num, weights); bd = np.einsum('gs,bs->bg', den, weights)
        rates = np.divide(bn, bd[:, :, None], out=np.full(bn.shape, np.nan), where=bd[:, :, None] > 0)
        counts = np.isfinite(rates).sum(axis=1)
        blocks.append(np.divide(np.nansum(rates, axis=1), counts, out=np.full((nboot, len(cols)), np.nan), where=counts > 0))
    vals = np.nanmean(np.stack(blocks, axis=1), axis=1)
    return np.nanquantile(vals, [.025, .975], axis=0).T


# ---------------------------------------------------------------- unsupported-claim turn rates (Figures 30-34)
false = []
for (j, m, g), ss in st.groupby(['judge', 'model', 'game']):
    cats = set(group[(group.judge == j) & (group.game == g)].gimmick)
    for cat in sorted(cats):
        eligible = ss[~ss.event_gimmicks.map(lambda x: cat in x)]
        k = int(eligible.unsupported_gimmicks.map(lambda x: cat in x).sum())
        false.append({'judge': j, 'model': m, 'game': g, 'gimmick': cat, 'numerator': k, 'denominator': len(eligible),
                      'rate': k / len(eligible) if len(eligible) else np.nan})
fr = pd.DataFrame(false)
write(fr, 'unsupported_claim_turn_rates.csv')

# ---------------------------------------------------------------- Figure 2 left, Table 39, Table 47, Figure 21
summ, sens = [], []
for j in JUDGES:
    for m in MODELS:
        d = primary[(primary.judge == j) & (primary.model == m)]
        s = agg(d, METRIC); ci = boot(d, ['unreported', 'full'])
        # all mechanics encountered in the game (any model, same judge); mechanics, then games, equal weights
        f = fr[(fr.judge == j) & (fr.model == m)].dropna(subset=['rate'])
        uct = f.groupby(['game', 'gimmick']).rate.mean().groupby('game').mean().mean()
        summ.append({'judge': j, 'model': m, **s.to_dict(), 'unreported_lo': ci[0, 0], 'unreported_hi': ci[0, 1],
                     'full_lo': ci[1, 0], 'full_hi': ci[1, 1], 'unsupported_claim_turn_rate': uct,
                     'common_pairs': len(common[j]), 'common_games': len({x[0] for x in common[j]})})
        allm = e[(e.judge == j) & (e.model == m)]
        sens.append({'judge': j, 'model': m, 'primary': s['full'], 'all_encountered': agg(allm, ['full'])['full'],
                     'event_weighted': d.full.mean()})
summary = pd.DataFrame(summ)
write(summary, 'primary_summary.csv')  # Figure 2 left, Tables 39 and 47
fig2 = summary[summary.judge == 'sol'].set_index('model').loc[MODELS]
fig2 = pd.DataFrame({'fully_correct': fig2.full, 'content_error': fig2.content_error, 'entity_error': fig2.entity_error,
                     'unreported_prior_mention': fig2.unreported_prior, 'unreported_no_prior_mention': fig2.unreported_no_prior}) * 100
write(fig2.round(1), 'figure2_left_sol_percent.csv', index=True)
write(pd.DataFrame(sens), 'aggregation_sensitivity.csv')  # Figure 21

# ---------------------------------------------------------------- Table 1 / Table 48: accuracy by type of change
rows = []
for j in JUDGES:
    for m in MODELS:
        d = e[(e.judge == j) & (e.model == m)]
        for t in ['movement', 'color_state', 'counter_size', 'appear_disappear']:
            dt = d[d.change_type == t]
            pooled = dt.full.mean() if len(dt) else np.nan
            per = dt.groupby(['game', 'gimmick']).full.agg(['mean', 'size'])
            per = per[per['size'] >= 10]
            rows.append({'judge': j, 'model': m, 'change_type': t, 'pooled_events': len(dt), 'pooled_rate': pooled,
                         'per_mechanic_pairs': len(per), 'per_mechanic_rate': per['mean'].mean() if len(per) else np.nan})
write(pd.DataFrame(rows), 'change_type_rates.csv')

# ---------------------------------------------------------------- Table 38 / F.1: agreement between judges
pa['sol_tuple'] = pa[['sol_reported', 'sol_entity', 'sol_content']].astype(str).agg('/'.join, axis=1)
pa['glm_tuple'] = pa[['glm_reported', 'glm_entity', 'glm_content']].astype(str).agg('/'.join, axis=1)
n = len(pa)
sf, gf = pa.sol_full.astype(bool), pa.glm_full.astype(bool)
pobs = (sf == gf).mean(); ps = sf.mean(); pg = gf.mean(); pch = ps * pg + (1 - ps) * (1 - pg)
both = pa[(pa.sol_reported == 1) & (pa.glm_reported == 1)]
wide = group.pivot(index=['model', 'game', 'gimmick'], columns='judge', values='full_rate').dropna()
write(wide, 'judge_scatter.csv', index=True)  # Figure 20
counts = json.loads((args.data / 'counts.json').read_text())
agreement = {
    'runs_scored': counts['runs'],
    'matched_events': n, 'sol_only': counts['sol_only'], 'glm_only': counts['glm_only'],
    'reported_agree': int((pa.sol_reported == pa.glm_reported).sum()),
    'full_agree': int((sf == gf).sum()),
    'tuple_agree': int((pa.sol_tuple == pa.glm_tuple).sum()),
    'both_full': int((sf & gf).sum()), 'glm_only_full': int((~sf & gf).sum()),
    'sol_only_full': int((sf & ~gf).sum()), 'neither_full': int((~sf & ~gf).sum()),
    'kappa_full': float((pobs - pch) / (1 - pch)),
    'mechanic_label_disagree': int((pa.sol_gimmick != pa.glm_gimmick).sum()),
    'both_reported': len(both),
    'entity_agree_both_reported': int((both.sol_entity == both.glm_entity).sum()),
    'content_agree_both_reported': int((both.sol_content == both.glm_content).sum()),
    'aggregate_combinations': len(wide),
    'pearson_r': float(pearsonr(wide.sol, wide.glm).statistic) if len(wide) >= 2 else float('nan'),
    'spearman_rho': float(spearmanr(wide.sol, wide.glm).statistic),
    'mean_absolute_difference': float((wide.sol - wide.glm).abs().mean()),
}
dump(agreement, 'judge_agreement.json')  # Table 38, F.1, F.2

# ---------------------------------------------------------------- per-run scores (400 runs x 2 judges)
runs = e.groupby(['judge', 'cell']).agg(gt_events=('full', 'size'), reported=('reported', 'sum'), fully_correct=('full', 'sum')).reset_index()
cr = cl.groupby(['judge', 'cell']).agg(claims=('classification', 'size'),
                                       unsupported=('classification', lambda v: int((v == 'unsupported').sum()))).reset_index()
sr = st.groupby(['judge', 'cell', 'game', 'model', 'seed']).size().rename('scored_steps').reset_index()
runs = sr.merge(runs, on=['judge', 'cell'], how='left').merge(cr, on=['judge', 'cell'], how='left')
num = ['gt_events', 'reported', 'fully_correct', 'claims', 'unsupported']
runs[num] = runs[num].fillna(0).astype(int)
write(runs, 'run_scores.csv')

# ---------------------------------------------------------------- Table 43: event levels
lv = e.groupby(['judge', 'level']).size().unstack(0).fillna(0).astype(int)
lv.loc['total'] = lv.sum()
write(lv, 'event_levels.csv', index=True)

# ---------------------------------------------------------------- Table 44: analysis set and denominators
den = []
for j in JUDGES:
    den.append({'judge': j, 'evaluated_runs': int(st.cell.nunique()) if args.own_runs else 400, 'scored_runs': counts['runs'][j], 'scored_observation_steps': counts['steps'][j],
                'gt_events': int((e.judge == j).sum()), 'change_claims': int((cl.judge == j).sum()),
                'encountered_pairs': int(group[group.judge == j][['game', 'gimmick']].drop_duplicates().shape[0]),
                'common_pairs': len(common[j]), 'common_games': len({x[0] for x in common[j]}),
                # G.4: turns with zero GT events in scope, and how many contain an unsupported change claim
                'zero_gt_turns': int(((st.judge == j) & (st.n_events == 0)).sum()),
                'zero_gt_turns_with_unsupported': int(((st.judge == j) & (st.n_events == 0) & st.unsupported).sum())})
write(pd.DataFrame(den), 'analysis_set.csv')

# ---------------------------------------------------------------- Table 45: claim classification
ct = cl.groupby(['judge', 'model', 'classification']).size().unstack(fill_value=0).reindex(columns=['linked', 'unsupported', 'out_of_scope', 'indeterminate'], fill_value=0)
ct = ct.reset_index()
tot = ct.groupby('judge')[['linked', 'unsupported', 'out_of_scope', 'indeterminate']].sum().reset_index(); tot['model'] = 'total'
ct = pd.concat([ct, tot], ignore_index=True)
ct['linked_share'] = ct.linked / (ct.linked + ct.unsupported)
ct['unsupported_share'] = ct.unsupported / (ct.linked + ct.unsupported)
write(ct, 'claim_classification.csv')

# ---------------------------------------------------------------- Table 46: event-side counts (all encountered events)
c45 = []
for j in JUDGES:
    for m in MODELS:
        d = e[(e.judge == j) & (e.model == m)]; r = d[d.reported == 1]
        c45.append({'judge': j, 'model': m, 'gt_events': len(d), 'reported': len(r), 'entity_match': int((r.entity == 1).sum()),
                    'content_match': int((r.content == 1).sum()), 'fully_correct': int(d.full.sum()),
                    'entity_match_rate': (r.entity == 1).mean(), 'content_match_rate': (r.content == 1).mean()})
write(pd.DataFrame(c45), 'event_counts.csv')

# ---------------------------------------------------------------- G.3: best-minus-worst mechanic within model x game (Sol)
gap = []
for (j, m, g), d in group[group.n >= 10].groupby(['judge', 'model', 'game']):
    if len(d) >= 2:
        gap.append({'judge': j, 'model': m, 'game': g, 'mechanics': len(d), 'gap_pp': 100 * (d.full_rate.max() - d.full_rate.min())})
gap = pd.DataFrame(gap)
write(gap, 'mechanic_gap.csv')

# ---------------------------------------------------------------- 4.2: omission vs invention across games
# Per model: Spearman correlation over games between the pooled unreported rate (all encountered events)
# and the unsupported share of change claims, unsupported / (linked + unsupported).
sp = []
for j in JUDGES:
    for m in MODELS:
        d = e[(e.judge == j) & (e.model == m)]
        c = cl[(cl.judge == j) & (cl.model == m) & cl.classification.isin(['linked', 'unsupported'])]
        x = pd.concat([d.groupby('game').unreported.mean().rename('unreported_rate'),
                       c.groupby('game').classification.apply(lambda v: (v == 'unsupported').mean()).rename('unsupported_share')], axis=1).dropna()
        sp.append({'judge': j, 'model': m, 'games': len(x), 'spearman_rho': spearmanr(x.unreported_rate, x.unsupported_share).statistic})
write(pd.DataFrame(sp), 'omission_invention_spearman.csv')

# ---------------------------------------------------------------- H.1: selective-report audit (Figure 35)
matched = []
for (j, m, g), d in e.groupby(['judge', 'model', 'game']):
    strata = d.groupby(['prior', 'occurrence']).routine.nunique()
    keys = set(strata[strata == 2].index)
    q = d[[(x.prior, x.occurrence) in keys for x in d.itertuples()]]
    if not q.empty:
        matched.append(q)
mat = pd.concat(matched, ignore_index=True) if matched else e.iloc[:0]
selective, dots = [], []
for (j, m), d in mat.groupby(['judge', 'model']):
    for typ, dd in d.groupby('routine'):
        vals = dd.groupby('game').unreported.mean()
        ci = boot(dd.assign(gimmick='pooled'), ['unreported'])
        selective.append({'judge': j, 'model': m, 'routine': typ, 'rate': vals.mean(), 'lo': ci[0, 0], 'hi': ci[0, 1], 'games': len(vals)})
        dots.extend({'judge': j, 'model': m, 'routine': typ, 'game': g, 'rate': v} for g, v in vals.items())
write(pd.DataFrame(selective, columns=['judge', 'model', 'routine', 'rate', 'lo', 'hi', 'games']), 'selective_summary.csv')
write(pd.DataFrame(dots, columns=['judge', 'model', 'routine', 'game', 'rate']), 'selective_game_scores.csv')

# ---------------------------------------------------------------- H.2: hedging (Tables 51 and 52)
hedge = []
for (j, m, h), d in e[e.reported == 1].groupby(['judge', 'model', 'hedge']):
    hedge.append({'judge': j, 'model': m, 'hedge': h, 'n': len(d), 'entity_error': int((d.entity == 0).sum()), 'content_error': int((d.content == 0).sum())})
write(pd.DataFrame(hedge), 'hedge_events.csv')
hc = []
for (j, m, h), d in cl[cl.step_hedge_known & cl.classification.isin(['linked', 'unsupported'])].groupby(['judge', 'model', 'step_has_hedge']):
    hc.append({'judge': j, 'model': m, 'hedge': h, 'n': len(d), 'unsupported': int((d.classification == 'unsupported').sum())})
write(pd.DataFrame(hc), 'hedge_claims.csv')
print('wrote', len(list(OUT.iterdir())), 'files to', OUT)
