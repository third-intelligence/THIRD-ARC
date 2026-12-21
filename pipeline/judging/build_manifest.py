#!/usr/bin/env python3
"""Build the RQ1 scoring manifest (one entry per run) from the files of the paper's runs.

Each entry lists, with paths relative to the repository root and their SHA-256:
  predictions / gt   results/rq1/inputs/<run>/predictions.json, gt.jsonl
  prompt             evaluation prompt of the game (pipeline/prompts/judge/rq1_prompts.csv)
  glm / sol          saved judgments (results/rq1/judgments/<run>/{glm,sol}.json)
  mapping or validator, scope_variant, declared   from pipeline/judging/game_config.json

Usage:
  python pipeline/judging/build_manifest.py --out rq1_manifest.json
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def game_prompts(root=ROOT):
    """game -> path of its evaluation prompt, from pipeline/prompts/judge/rq1_prompts.csv (one row per game)."""
    prompts = {}
    with open(root / 'pipeline/prompts/judge/rq1_prompts.csv', newline='') as f:
        for r in csv.DictReader(f):
            assert r['game'] not in prompts, 'more than one evaluation prompt for ' + r['game']
            prompts[r['game']] = 'pipeline/prompts/judge/' + r['file']
    return prompts


def build(root=ROOT):
    config = json.loads((root / 'pipeline/judging/game_config.json').read_text())
    prompts = game_prompts(root)
    runs = {}
    for r in csv.DictReader(open(root / 'results/rq1/judgments/judgments_manifest.csv')):
        e = runs.setdefault(r['cell_id'], {'cell_id': r['cell_id'], 'game': r['game'], 'model': r['model'], 'seed': int(r['seed'])})
        e[r['judge']] = 'results/rq1/judgments/' + r['path']
    cells = []
    for cell_id in sorted(runs):
        e = runs[cell_id]
        g = config[e['game']]
        e.update(predictions=f'results/rq1/inputs/{cell_id}/predictions.json', gt=f'results/rq1/inputs/{cell_id}/gt.jsonl',
                 prompt=prompts[e['game']], scope_variant=g['scope_variant'], declared=g['declared'])
        for k in ('mapping', 'validator'):
            if g.get(k):
                e[k] = g[k]
        for k in ('predictions', 'gt', 'prompt', 'mapping', 'validator', 'glm', 'sol'):
            if e.get(k):
                e[k + '_sha256'] = hashlib.sha256((root / e[k]).read_bytes()).hexdigest()
        cells.append(e)
    return {'cells': cells}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    m = build()
    a.out.write_text(json.dumps(m, indent=1) + '\n')
    print(json.dumps({'runs': len(m['cells']), 'out': str(a.out)}))


if __name__ == '__main__':
    main()
