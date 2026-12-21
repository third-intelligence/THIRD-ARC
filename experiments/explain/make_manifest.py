"""Write a scoring manifest of the explain runs from runs.csv. No model calls."""
import argparse, csv, json, os
from pathlib import Path

H = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--out', type=Path, default=Path('work/explain/manifest.json'))
ap.add_argument('--inputs', type=Path, default=Path('results/explain/inputs'))
a = ap.parse_args()
cells = [dict(cell_id=r['run_id'], game=r['game'], model=r['model'], seed=int(r['replicate']),
              predictions=os.path.relpath(a.inputs / r['run_id'] / 'predictions.json', a.out.parent),
              gt=os.path.relpath(a.inputs / r['run_id'] / 'gt.jsonl', a.out.parent))
         for r in csv.DictReader((H / 'runs.csv').open())]
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps({'cells': cells}, indent=1) + '\n')
print(len(cells), 'runs')
