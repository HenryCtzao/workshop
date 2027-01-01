"""Independent seed range for the grid comparison. See followup.md."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from random import Random
import json

from curves import budget,uniform,measure
from partition import minimize
from study import generate,quantile,FAMILIES

HERE=Path(__file__).resolve().parent


def trial(points,details=False):
    return {name:measure(points,fn(points),steps=64,details=details)
            for name,fn in [('uniform',uniform),('budget',budget),('grid',minimize)]}


def delta(row):
    return row['uniform']['worst']-row['grid']['worst']


def summarize(rows):
    out={}
    for k in ['uniform','budget','grid']:
        m=[r[k] for r in rows]
        out[k]=dict(mean_error_mm=mean(z['worst'] for z in m),
                    p95_error_mm=quantile([z['worst'] for z in m],.95),
                    max_error_mm=max(z['worst'] for z in m),
                    bound_pass=sum(z['bound']<=.05 for z in m),
                    sampled_pass=sum(z['worst']<=.05 for z in m))
    diff=[delta(r) for r in rows]
    return dict(n=len(rows),tables=out,mean_reduction_mm=mean(diff),
                improved=sum(d>1e-9 for d in diff),tied=sum(abs(d)<=1e-9 for d in diff),
                worse=sum(d< -1e-9 for d in diff),
                max_bound_increase_mm=max(r['grid']['bound']-r['uniform']['bound'] for r in rows))


def run():
    all_rows=[]
    diffs=[]
    for seed in range(60,120):
        group=[]
        for name,c in generate(seed).items():
            row=trial(c)
            if any(data['n']!=50 for data in row.values()):
                raise AssertionError('Unequal budget')
            if row['grid']['bound']>row['uniform']['bound']+1e-8:
                raise AssertionError('Bound exceeds baseline')
            row.update(family=name,seed=seed)
            group.append(delta(row))
            all_rows.append(row)
        diffs.append(mean(group))
        if seed%10==9:
            print('Checked',len(all_rows),flush=True)
    rng=Random(8159)
    samples=[mean(rng.choices(diffs,k=60)) for _ in range(3000)]
    return dict(seeds=[60,119],grid_points=201,chords=50,checks_per_chord=65,draws=3000,
                overall=summarize(all_rows),weakest=min(all_rows,key=delta),
                interval95_mm=[quantile(samples,p) for p in (.025,.975)],
                families={k:summarize([r for r in all_rows if r['family']==k]) for k in FAMILIES})


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'confirmation.json')
    args=p.parse_args()
    result=run()
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n',encoding='utf8')
    print(result['overall']['mean_reduction_mm'],result['interval95_mm'])
