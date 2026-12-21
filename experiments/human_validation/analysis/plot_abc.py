#!/usr/bin/env python3
"""Plot human-validation agreement tables (requires matplotlib and numpy)."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ORDER = [('B', 'C'), ('A', 'B'), ('A', 'C'), ('B', 'sol'), ('B', 'glm'),
         ('C', 'sol'), ('C', 'glm'), ('A', 'sol'), ('A', 'glm'), ('glm', 'sol')]
METRICS = ['reported', 'entity', 'content', 'tuple', 'full']


def main():
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=root/'results/human_validation/agreement_abc.json')
    parser.add_argument('--out', type=Path, default=root/'results/human_validation')
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(15.3, 8.4), sharey=True)
    names = {'A': 'A', 'B': 'B', 'C': 'C', 'sol': 'Sol', 'glm': 'GLM'}
    for q, ax in zip(('RQ1', 'RQ2'), axes):
        comparisons = {(p['left'], p['right']): p for p in data['results'][q]['comparisons']}
        arr = np.full((len(ORDER), len(METRICS)), np.nan)
        for i, pair in enumerate(ORDER):
            for j, metric in enumerate(METRICS):
                if pair not in comparisons:
                    continue
                d = comparisons[pair]['metrics'][metric]
                if d['n']:
                    arr[i, j] = d['percent']
        ax.imshow(arr, cmap='Blues', vmin=0, vmax=100, aspect='auto')
        ax.set_facecolor('#eeeeee')
        for i, pair in enumerate(ORDER):
            for j, metric in enumerate(METRICS):
                if pair not in comparisons:
                    label = 'N/A'
                else:
                    d = comparisons[pair]['metrics'][metric]
                    label = f"{d['percent']:.1f}%\n{d['k']}/{d['n']}" if d['n'] else 'N/A'
                ax.text(j, i, label, ha='center', va='center', fontsize=10,
                        color='white' if arr[i, j] >= 55 else '#333333')
        ax.set_xticks(range(5), ['Reported', 'Entity*', 'Content*', 'Exact tuple', 'Fully correct'])
        ax.xaxis.tick_top()
        ax.tick_params(axis='both', length=0, pad=9)
        ax.set_yticks(range(len(ORDER)), [names[a]+'–'+names[b] for a, b in ORDER])
        ax.tick_params(axis='y', labelleft=True)
        ax.set_xticks(np.arange(-.5, 5), minor=True)
        ax.set_yticks(np.arange(-.5, len(ORDER)), minor=True)
        ax.grid(which='minor', color='white', linewidth=2)
        ax.tick_params(which='minor', bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(('(a) ' if q == 'RQ1' else '(b) ') + q + ' · 50 shared items', pad=44, fontsize=15, fontweight='bold')
    fig.text(.5, .98, 'Agreement among human evaluators and judges', ha='center', va='top', fontsize=20)
    fig.text(.07, .08, 'Human evaluators: RQ1 A, B, C; RQ2 B, C. Each cell shows agreement (%) and agreements / eligible items.', fontsize=10)
    fig.text(.07, .055, '* Entity and content: both members assigned reported=1. Exact tuple: all three labels agree.', fontsize=10)
    fig.text(.07, .03, 'Fully correct: agreement on whether the tuple is (1,1,1). GLM–Sol is a reference.', fontsize=10)
    fig.subplots_adjust(left=.07, right=.99, top=.83, bottom=.14, wspace=.18)
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(args.out/f'fig_human_abc.{ext}', dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
