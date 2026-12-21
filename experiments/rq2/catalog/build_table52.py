"""Build the RQ2 candidate catalog (Table 53) from the 99 RQ1 game-mechanic pairs.

Input:  rq1_scope_pairs_with_rq2_eligibility.csv
        (game, mechanic, rq2_eligible, rq2_exclusion)
        rq2_exclusion is one of: life_durability, energy, step_time,
        action_budget_click_count (resource and counter displays kept in RQ1
        but excluded from RQ2 for both models).
Output: table52_eligible_pairs.csv  (game, count, eligible mechanics)
        rq2_exclusions_by_category.csv
        written to --out (default: work/rq2/catalog/)
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=REPO / 'work/rq2/catalog', help='output directory (default: work/rq2/catalog/)')
    out_dir = ap.parse_args().out
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(HERE / 'rq1_scope_pairs_with_rq2_eligibility.csv')))
    assert len(rows) == 99, len(rows)
    eligible = defaultdict(list)
    for r in rows:
        if r['rq2_eligible'] == '1':
            eligible[r['game']].append(r['mechanic'])
    out = [dict(game=g.upper(), count=len(m), eligible_mechanics=', '.join(x.replace('_', ' ') for x in sorted(m)))
           for g, m in sorted(eligible.items())]
    out.append(dict(game='Total', count=sum(len(m) for m in eligible.values()), eligible_mechanics=''))
    with open(out_dir / 'table52_eligible_pairs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    cats = Counter(r['rq2_exclusion'] for r in rows if r['rq2_eligible'] == '0')
    with open(out_dir / 'rq2_exclusions_by_category.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['category', 'pairs', 'game_mechanics'])
        for c in ['life_durability', 'energy', 'step_time', 'action_budget_click_count']:
            pairs = sorted(f"{r['game']}:{r['mechanic']}" for r in rows if r['rq2_exclusion'] == c)
            w.writerow([c, len(pairs), ' '.join(pairs)])
        w.writerow(['total', sum(cats.values()), ''])
    print(f"RQ1 pairs {len(rows)}; RQ2 excluded {sum(cats.values())} {dict(cats)}; eligible {out[-1]['count']}")


if __name__ == '__main__':
    main()
