#!/usr/bin/env python3
"""Agreement on matched items, paired item bootstrap, and descriptive sensitivity analyses.
Requires numpy. Run from repository root; uses only supplied label files.
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
import numpy as np

FIELDS = ('reported', 'entity', 'content')
METRICS = ('tuple', 'reported', 'entity', 'content', 'full')
TUPLES = [(0,None,None),(1,0,0),(1,0,1),(1,1,0),(1,1,1)]

def safe_div(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)

def interval(point, draws):
    valid=np.asarray(draws)[np.isfinite(draws)]
    return {'estimate':float(point) if np.isfinite(point) else None,
            'ci_low':float(np.quantile(valid,.025)) if len(valid) else None,
            'ci_high':float(np.quantile(valid,.975)) if len(valid) else None,
            'valid_bootstrap':int(len(valid))}

def project(t,metric):
    if metric=='tuple': return t
    if metric=='full': return (t==4).astype(int)
    lookup={'reported':[-1,1,1,1,1], 'entity':[-1,0,0,1,1], 'content':[-1,0,1,0,1]}[metric]
    if metric=='reported': lookup[0]=0
    return np.asarray(lookup)[t]

def pair_stats(x,y,weights,metric):
    a,b=project(x,metric),project(y,metric)
    mask=((x!=0)&(y!=0)) if metric in ('entity','content') else np.ones(len(x),bool)
    n=weights@mask.astype(float)
    k=weights@((a==b)&mask).astype(float)
    po=safe_div(k,n)
    categories=range(5) if metric=='tuple' else range(2)
    pe=sum(safe_div(weights@((a==c)&mask).astype(float),n)*safe_div(weights@((b==c)&mask).astype(float),n) for c in categories)
    kap=safe_div(po-pe,1-pe)
    return n,k,po,kap

def panel_stats(matrix,weights,metric):
    # Only metrics defined on every item; tuple is a nominal five-category label.
    arr=project(matrix,metric)
    pairs=list(combinations(range(arr.shape[1]),2))
    item_po=np.mean([arr[:,a]==arr[:,b] for a,b in pairs],axis=0)
    po=(weights@item_po)/weights.sum(axis=1)
    pe=sum(((weights@(arr==c).mean(axis=1))/weights.sum(axis=1))**2 for c in (range(5) if metric=='tuple' else range(2)))
    return po,safe_div(po-pe,1-pe)

def consensus(matrix):
    counts=np.stack([(matrix==c).sum(axis=1) for c in range(5)],axis=1)
    result=counts.argmax(axis=1)
    result[counts.max(axis=1)<=matrix.shape[1]/2]=-1
    return result

def analyze_scope(scope,rows,humans,data,reps,seed):
    ids=sorted(rows)
    names=humans+['Sol','GLM']
    arrays={who:np.array([TUPLES.index(tuple((data[who][sid] if who in humans else rows[sid][who.lower()])[f] for f in FIELDS)) for sid in ids]) for who in names}
    n=len(ids)
    # Each draw resamples whole items; all rater labels stay together. No pair-row resampling.
    rng=np.random.default_rng(seed)
    indices=rng.integers(0,n,size=(reps,n))
    counts=np.stack([np.bincount(i,minlength=n) for i in indices]).astype(float)
    weights=np.vstack([np.ones(n),counts])
    pairs=list(combinations(names,2))
    hpairs=list(combinations(humans,2))
    group_pairs={'Human–human':hpairs,'Sol–human':[(h,'Sol') for h in humans], 'GLM–human':[(h,'GLM') for h in humans], 'Sol–GLM':[('Sol','GLM')]}
    result={'N':n,'humans':humans,'games':len({rows[i]['game'] for i in ids}),'pairs':[], 'groups':[], 'differences':[], 'panels':[], 'consensus':[], 'by_game':[]}
    cache={}
    def get(a,b,m,w=weights): return pair_stats(arrays[a],arrays[b],w,m)
    for a,b in pairs:
        for metric in METRICS:
            den,k,po,kap=get(a,b,metric)
            cache[a,b,metric]=(po,kap)
            cache[b,a,metric]=(po,kap)
            result['pairs'].append({'pair':f'{a}–{b}','left':a,'right':b,'metric':metric,'n':int(den[0]),'k':int(k[0]),'agreement':interval(po[0],po[1:]),'kappa':interval(kap[0],kap[1:])})
    for metric in METRICS:
        group_values={}
        for group,gpairs in group_pairs.items():
            if not gpairs: continue
            po=np.mean([cache[a,b,metric][0] for a,b in gpairs],axis=0)
            kap=np.mean([cache[a,b,metric][1] for a,b in gpairs],axis=0)
            group_values[group]=(po,kap)
            result['groups'].append({'group':group,'metric':metric,'pair_count':len(gpairs),'agreement':interval(po[0],po[1:]),'mean_pairwise_kappa':interval(kap[0],kap[1:])})
        if hpairs:
            for judge in ('Sol','GLM'):
                for stat,index in [('agreement',0),('mean_pairwise_kappa',1)]:
                    delta=group_values[judge+'–human'][index]-group_values['Human–human'][index]
                    result['differences'].append({'judge':judge,'metric':metric,'statistic':stat,**interval(delta[0],delta[1:])})
    if len(humans)>=2:
        panels=[('humans',humans,None)]
        for judge in ('Sol','GLM'):
            for removed in humans:
                panels.append(('replace_'+removed+'_with_'+judge,[judge if h==removed else h for h in humans],removed))
            panels.append(('add_'+judge,humans+[judge],None))
        for metric in ('tuple','reported','full'):
            baseline=None
            for panel,members,removed in panels:
                po,kap=panel_stats(np.stack([arrays[h] for h in members],axis=1),weights,metric)
                if baseline is None: baseline=(po,kap)
                dp,dk=po-baseline[0],kap-baseline[1]
                result['panels'].append({'panel':panel,'members':members,'metric':metric,'agreement':interval(po[0],po[1:]),'fleiss_kappa':interval(kap[0],kap[1:]),'delta_agreement':interval(dp[0],dp[1:]),'delta_fleiss_kappa':interval(dk[0],dk[1:])})
        # Human-only majority: judges do not contribute. Human comparisons to their own
        # majority are deliberately omitted. With two humans this is unanimous consensus.
        reference=consensus(np.stack([arrays[h] for h in humans],axis=1))
        valid=reference>=0
        den=weights@valid.astype(float)
        for judge in ('Sol','GLM'):
            good=(arrays[judge]==reference)&valid
            k=weights@good.astype(float); po=safe_div(k,den)
            result['consensus'].append({'reference':'human_majority','evaluated':judge,'n':int(den[0]),'excluded_no_majority':int(n-den[0]),'k':int(k[0]),'agreement':interval(po[0],po[1:])})
        if len(humans)==3:
            for heldout in humans:
                remaining=[h for h in humans if h!=heldout]
                ref=consensus(np.stack([arrays[h] for h in remaining],axis=1))
                mask=ref>=0; den=weights@mask.astype(float)
                hgood=(arrays[heldout]==ref)&mask
                hpo=safe_div(weights@hgood.astype(float),den)
                result['consensus'].append({'reference':'other_two_unanimous','heldout':heldout,'evaluated':heldout,'n':int(den[0]),'k':int(hgood.sum()),'agreement':interval(hpo[0],hpo[1:])})
                for judge in ('Sol','GLM'):
                    good=(arrays[judge]==ref)&mask
                    po=safe_div(weights@good.astype(float),den); diff=po-hpo
                    result['consensus'].append({'reference':'other_two_unanimous','heldout':heldout,'evaluated':judge,'n':int(den[0]),'k':int(good.sum()),'agreement':interval(po[0],po[1:]),'delta_vs_heldout':interval(diff[0],diff[1:])})
    # Sparse per-game estimates: item bootstrap within each game; report n and undefined kappa.
    for gi,game in enumerate(sorted({rows[i]['game'] for i in ids})):
        loc=np.array([j for j,i in enumerate(ids) if rows[i]['game']==game]); ng=len(loc)
        idx=np.random.default_rng(seed+100+gi).integers(0,ng,size=(reps,ng))
        wg=np.zeros((reps+1,n)); wg[0,loc]=1
        for j in range(ng): wg[1:,loc[j]]=(idx==j).sum(axis=1)
        for metric in METRICS:
            for group,gpairs in group_pairs.items():
                if not gpairs: continue
                values=[get(a,b,metric,wg) for a,b in gpairs]
                po=np.mean([v[2] for v in values],axis=0)
                kap=np.mean([v[3] for v in values],axis=0)
                result['by_game'].append({'game':game,'N':ng,'metric':metric,'group':group,'agreement':interval(po[0],po[1:]),'mean_pairwise_kappa':interval(kap[0],kap[1:])})
    return result

def write_csv(path,records):
    flat=[]
    for r in records:
        row={}
        for key,value in r.items():
            if isinstance(value,dict): row.update({key+'_'+k:v for k,v in value.items()})
            elif isinstance(value,list): row[key]=';'.join(value)
            else: row[key]=value
        flat.append(row)
    keys=list(dict.fromkeys(k for r in flat for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(flat)

def main():
    root=Path(__file__).resolve().parents[3]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--labels',type=Path,default=root/'results/human_validation/labels')
    ap.add_argument('--out',type=Path,default=root/'results/human_validation/alignment')
    ap.add_argument('--replicates',type=int,default=10000)
    ap.add_argument('--bootstrap-seed',type=int,default=20261116)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    labels={}
    for h,q in [('A',1),('B',1),('C',1),('B',2),('C',2)]:
        rows=json.loads((args.labels/f'joined_rater_{h}_rq{q}.json').read_text())
        assert len(rows)==(200 if h=='A' else 50)
        labels[h,q]={r['sample_id']:r for r in rows};assert len(labels[h,q])==len(rows)
    results={}
    for q in (1,2):
        humans=['A','B','C'] if q==1 else ['B','C']; rows=labels['B',q]
        assert set(rows)==set(labels['C',q])
        for sid in rows:
            for h in humans:
                for k in ('game','candidates','target_gt','reasoning_log','all_gt','sol','glm'):
                    assert rows[sid][k]==labels[h,q][sid][k]
        results[f'RQ{q}']=analyze_scope(f'RQ{q}',rows,humans,{h:labels[h,q] for h in humans},args.replicates,args.bootstrap_seed+q)
    results['A_RQ1_200']=analyze_scope('A_RQ1_200',labels['A',1],['A'],{'A':labels['A',1]},args.replicates,args.bootstrap_seed+3)
    output={'parameters':{'bootstrap':'paired item percentile, 95%; pooled items within scope, within game for game rows','replicates':args.replicates,'bootstrap_seed':args.bootstrap_seed,'groups':'equal-weight arithmetic mean of pairwise statistics','conditional':'entity/content restrict each pair to both reported=1; denominators differ','consensus':'strict majority of observed exact tuples; no majority excluded; heldout comparisons use same other-two-unanimous subset for human and judge','scope':'RQ1 ABC shared50; RQ2 BC shared50; A_RQ1_200 separate; fixed raters and item-level uncertainty'},'results':results}
    (args.out/'alignment.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    for section in ('pairs','groups','differences','panels','consensus','by_game'):
        write_csv(args.out/(section+'.csv'),[{'scope':scope,**r} for scope,d in results.items() for r in d[section]])
    print('Wrote matched-item analysis and sensitivity results.')
if __name__=='__main__': main()
