#!/usr/bin/env python3
"""Render the matched-item comparison figure (numpy and matplotlib)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results/human_validation/alignment'
DATA=json.loads((OUT/'alignment.json').read_text())['results']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(11.2,7.6),gridspec_kw={'height_ratios':[1.45,1]})
colors={'Human–human':'#444444','Sol–human':'#0072B2','GLM–human':'#D55E00','Sol–GLM':'#6A51A3'}
for col,scope in enumerate(('RQ1','RQ2')):
    d=DATA[scope]; ax=axes[0,col]
    rows=[r for r in d['groups'] if r['metric']=='tuple']
    for y,r in enumerate(rows):
        v=r['agreement']; x=100*v['estimate']; low=100*v['ci_low']; high=100*v['ci_high']
        ax.errorbar(x,y,xerr=[[x-low],[high-x]],fmt='o',capsize=4,color=colors[r['group']],ms=7)
        ax.text(108,y,f'{x:.1f}%',ha='right',va='center',fontsize=10)
    ax.set_yticks(range(4),[r['group'] for r in rows]);ax.set_ylim(3.6,-.65); ax.set_xlim(45,110)
    ax.set_xticks([50,60,70,80,90,100]);ax.grid(axis='x',alpha=.18)
    ax.set_xlabel('Exact-tuple agreement (%)')
    ax.set_title(f"{scope}: 50 shared items\n"+('Humans A, B, C' if scope=='RQ1' else 'Humans B, C'),fontweight='bold')
    ax=axes[1,col]
    rows=[r for r in d['differences'] if r['metric']=='tuple' and r['statistic']=='agreement']
    for y,r in enumerate(rows):
        x=100*r['estimate']; lo=100*r['ci_low']; hi=100*r['ci_high']
        ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',capsize=4,color=colors[r['judge']+'–human'],ms=7)
        ax.text(-29,y+.24,f'{x:+.1f} pp [{lo:+.1f}, {hi:+.1f}]',fontsize=9)
    ax.axvline(0,color='#555555',ls='--',lw=1)
    ax.set_yticks([0,1],['Sol − humans','GLM − humans']);ax.set_ylim(1.6,-.5);ax.set_xlim(-30,15);ax.set_xticks([-30,-20,-10,0,10]);ax.grid(axis='x',alpha=.18)
    ax.set_xlabel('Judge–human minus human–human (pp)')
fig.suptitle('Agreement with human judgments on the same items',fontweight='bold',fontsize=14)
fig.subplots_adjust(left=.14, right=.97, top=.84, bottom=.16, hspace=.42, wspace=.48)
fig.text(.5,.015,'Points: means over rater pairs. Bars: 95% item-bootstrap intervals.',ha='center',fontsize=9)
for suffix in ('pdf','png'):
    fig.savefig(OUT/f'fig_alignment.{suffix}',dpi=200,bbox_inches='tight')
plt.close(fig)
print('Wrote matched-item agreement figure.')
