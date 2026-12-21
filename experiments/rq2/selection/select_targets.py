"""Select one RQ2 intervention point per model and game (common rule, Appendix I.1).

Inputs (no API calls):
  ../catalog/rq1_scope_pairs_with_rq2_eligibility.csv   99 RQ1 pairs, 78 RQ2-eligible
  results/rq2/selection/inputs/rq1_sol_event_judgments_qwen38max_opus5.csv
                                                        RQ1 Sol event judgments

Rule:
  1. For each model, game and eligible mechanic, compute the Sol fully correct event
     rate separately within each original run (seed) that encountered the mechanic,
     and average these rates with equal weight across the encountered runs.
  2. Select the mechanic with the lowest mean; ties are broken by mechanic name.
  3. For that mechanic, select the earliest observation (step) with a reporting
     failure across the five original runs; ties by seed, then GT event ID.
  Fully correct: reported = entity = content = 1. Failure: any of the three is 0.
  Missing judgments are neither correct nor failures. No minimum event count.

Outputs (work/rq2/selection/, or --out):
  selected_conditions.csv   40 rows (model, game, mechanic, source run, step, GT event ID)
  mechanic_means.csv        every eligible mechanic encountered by each model
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODELS = ['qwen38max', 'opus5']


def load(args):
    catalog = list(csv.DictReader(open(args.catalog)))
    eligible = {(r['game'], r['mechanic']) for r in catalog if r['rq2_eligible'] == '1'}
    events = list(csv.DictReader(open(args.events)))
    return catalog, eligible, events


def is_correct(e):
    return e['reported'] == '1' and e['entity'] == '1' and e['content'] == '1'


def is_failure(e):
    return '0' in (e['reported'], e['entity'], e['content'])


def is_judged(e):
    return e['reported'] in ('0', '1')


def select(eligible, events):
    by_run = defaultdict(list)
    for e in events:
        if (e['game'], e['mechanic']) in eligible and is_judged(e):
            by_run[(e['model'], e['game'], e['mechanic'], int(e['seed']))].append(e)
    rates = defaultdict(list)
    for (model, game, mech, seed), ee in by_run.items():
        rates[(model, game, mech)].append((seed, sum(map(is_correct, ee)) / len(ee), len(ee)))
    means, selected = [], []
    for model in MODELS:
        for game in sorted({g for g, _ in eligible}):
            cands = []
            for (m, g, mech), rr in rates.items():
                if m == model and g == game:
                    mean = statistics.mean(r for _, r, _ in rr)
                    cands.append((mean, mech))
                    means.append(dict(model=model, game=game, mechanic=mech, encountered_runs=len(rr),
                                      events=sum(n for _, _, n in rr), mean_fully_correct=f'{mean:.6f}'))
            if not cands:
                continue
            mean, mech = min(cands)
            fails = sorted((int(e['step']), int(e['seed']), int(e['gt_event_id']))
                           for key, ee in by_run.items() if key[:3] == (model, game, mech)
                           for e in ee if is_failure(e))
            if not fails:
                continue
            step, seed, gt = fails[0]
            selected.append(dict(model=model, game=game, mechanic=mech, source_run=seed, step=step,
                                 gt_event_id=gt, mean_fully_correct=f'{mean:.6f}',
                                 encountered_runs=len(rates[(model, game, mech)])))
    means.sort(key=lambda r: (MODELS.index(r['model']), r['game'], float(r['mean_fully_correct']), r['mechanic']))
    for i, r in enumerate(means):
        prev = means[i - 1] if i else None
        r['rank'] = 1 if not prev or (prev['model'], prev['game']) != (r['model'], r['game']) else prev['rank'] + 1
    return selected, means


def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--catalog', default=HERE.parent / 'catalog/rq1_scope_pairs_with_rq2_eligibility.csv')
    p.add_argument('--events', default=REPO / 'results/rq2/selection/inputs/rq1_sol_event_judgments_qwen38max_opus5.csv')
    p.add_argument('--out', default=REPO / 'work/rq2/selection')
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    _, eligible, events = load(args)
    selected, means = select(eligible, events)
    write(Path(args.out) / 'selected_conditions.csv', selected)
    write(Path(args.out) / 'mechanic_means.csv', means)
    print(f'selected {len(selected)} conditions')


if __name__ == '__main__':
    main()
