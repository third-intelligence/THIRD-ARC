"""Select the saved judgments of the RQ1 runs paired with the explain runs. No model calls."""
import argparse, csv, shutil
from pathlib import Path

H = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--out', type=Path, default=Path('work/explain/rq1_judgments'))
a = ap.parse_args()
src, dst = Path('results/rq1/judgments'), a.out
rq1 = {r['rq1_run_id'] for r in csv.DictReader((H / 'runs.csv').open())}
rows = [r for r in csv.DictReader((src / 'judgments_manifest.csv').open()) if r['cell_id'] in rq1]
assert len(rows) == 2 * len(rq1)
for r in rows:
    (dst / r['path']).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / r['path'], dst / r['path'])
with (dst / 'judgments_manifest.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader(); w.writerows(rows)
print(len(rows), 'judgment files of', len(rq1), 'RQ1 runs')
