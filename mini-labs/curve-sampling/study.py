"""Matched geometric study on synthetic examples. No external data or packages."""
from math import ceil, fsum, hypot
from pathlib import Path
from random import Random
from statistics import mean,median
import argparse
import json
from curves import uniform,budget,adaptive,measure

HERE=Path(__file__).resolve().parent
FAMILIES=('shallow','steep','inflection','return','closed')
METHODS=('uniform','budget','tolerance','joint')
SEEDS=60
DRAWS=3000


def generate(seed):
    r=Random(50420+seed)
    u=r.uniform
    p=(0.,0.)
    end=(100.,0.)
    return {
        'shallow':(p,(u(12,38),u(1,9)),(u(62,88),u(1,9)),end),
        'steep':(p,(u(-12,15),u(55,125)),(u(85,112),u(55,125)),end),
        'inflection':(p,(u(5,55),u(45,110)),(u(45,95),-u(45,110)),end),
        'return':(p,(u(110,190),u(5,45)),(u(-90,-15),u(-60,-10)),end),
        'closed':(p,(u(65,120),u(60,135)),(u(-85,-45),u(65,135)),(u(-5,5),u(-7,7)))
    }


def simpson(curve,n=4096):
    """Independent check by integrating speed. Not used for segment selection."""
    if n<=0 or n%2:
        raise ValueError('Positive even interval count required')
    (a,b),(c,d),(e,f),(g,h)=curve
    def speed(i):
        t=i/n
        s=1-t
        dx=s*s*(c-a)+2*s*t*(e-c)+t*t*(g-e)
        dy=s*s*(d-b)+2*s*t*(f-d)+t*t*(h-f)
        return 3*hypot(dx,dy)
    return fsum([speed(0),speed(n)]+[(4 if i%2 else 2)*speed(i) for i in range(1,n)])/(3*n)


def evaluate(points,details=False):
    parts=[uniform(points),budget(points),adaptive(points),adaptive(points,length_width=.02)]
    m={k:measure(points,p,details=details) for k,p in zip(METHODS,parts,strict=True)}
    if m['joint']['gap']>.02 or any(m[s]['bound']>.05 for s in ('tolerance','joint')):
        raise AssertionError('Tolerance failed')
    if m['uniform']['n']!=50 or m['budget']['n']!=50:
        raise AssertionError('Unequal budgets')
    return m


def quantile(x,alpha):
    a=sorted(x)
    t=alpha*(len(x)-1)
    j=int(t)
    return a[j]+(a[ceil(t)]-a[j])*(t-j)


def aggregate(rows):
    def one(values):
        return dict(n_median=median(v['n'] for v in values),
                    n_max=max(v['n'] for v in values),
                    n_p95=quantile([v['n'] for v in values],.95),
                    error_mean=mean(v['worst'] for v in values),
                    error_p95=quantile([v['worst'] for v in values],.95),
                    error_max=max(v['worst'] for v in values),
                    upper_max=max(v['bound'] for v in values),
                    geometric_pass=sum(v['bound']<=.05 for v in values),
                    sampled_pass=sum(v['worst']<=.05 for v in values),
                    length_pass=sum(v['gap']<=.02 for v in values),
                    gap_median=median(v['gap'] for v in values),
                    gap_max=max(v['gap'] for v in values))
    delta=[r['uniform']['worst']-r['budget']['worst'] for r in rows]
    return dict(count=len(rows),methods={m:one([r[m] for r in rows]) for m in METHODS},
                mean_delta_mm=mean(delta),improved=sum(d>0 for d in delta),
                worse=sum(d<0 for d in delta),tied=sum(d==0 for d in delta))


def bootstrap(blocks):
    if len(blocks)!=SEEDS:
        raise ValueError('One contrast per complete seed required')
    rng=Random(5186)
    a=[mean(rng.choices(blocks,k=len(blocks))) for _ in range(DRAWS)]
    return [quantile(a,.025),quantile(a,.975)]


def study():
    rows=[]
    blocks=[]
    checks=0
    for seed in range(SEEDS):
        batch=[]
        for family,c in generate(seed).items():
            row=evaluate(c)
            row.update(family=family,seed=seed)
            if seed%10==0:
                length=simpson(c)
                if not all(row[k]['lower']-1e-7<=length<=row[k]['upper']+1e-7 for k in METHODS):
                    raise ArithmeticError('Simpson estimate outside length bracket')
                checks+=1
            rows.append(row)
            batch.append(row['uniform']['worst']-row['budget']['worst'])
        blocks.append(mean(batch))
    extreme=min(rows,key=lambda r:r['uniform']['worst']-r['budget']['worst'])
    worst={k:extreme[k] for k in ('family','seed','uniform','budget')}
    return dict(seeds=SEEDS,draws=DRAWS,simpson_checks=checks,geometry_mm=.05,width_mm=.02,
                observations_per_chord=33,overall=aggregate(rows),interval95_mm=bootstrap(blocks),
                families={k:aggregate([r for r in rows if r['family']==k]) for k in FAMILIES},
                weakest=worst)


def build(summary,report,destination):
    from partition import minimize
    labels=[(family,60) for family in FAMILIES]
    for source in [summary,report]:
        bad=source['weakest']
        labels.append((bad['family'],bad['seed']))
    examples=[]
    for family,seed in labels:
        c=generate(seed)[family]
        methods={name:measure(c,parts,64,True) for name,parts in [
            ('uniform',uniform(c)),('budget',budget(c)),('grid',minimize(c)),
            ('tolerance',adaptive(c)),('joint',adaptive(c,length_width=.02))]}
        examples.append(dict(family=family,seed=seed,control=c,
                             length=simpson(c),methods=methods))
    data=json.dumps([summary,report,examples],separators=(',',':'),allow_nan=False)
    templ=(HERE/'curve.html.in').read_text(encoding='utf8')
    if templ.count('/*CURVES*/null')!=1:
        raise ValueError('Missing template marker')
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=destination.with_suffix('.html.tmp')
    tmp.write_text(templ.replace('/*CURVES*/null',data),encoding='utf8')
    tmp.replace(destination)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report-only',action='store_true',help='Rebuild examples without recomputing both study tables')
    p.add_argument('--no-html',action='store_true')
    p.add_argument('--out',type=Path,default=HERE/'results.json')
    p.add_argument('--second',type=Path,default=HERE/'confirmation.json')
    p.add_argument('--page',type=Path,default=HERE/'local'/'curve.html')
    args=p.parse_args()
    if args.report_only:
        result=json.loads(args.out.read_text('utf8'))
        follow=json.loads(args.second.read_text('utf8'))
    else:
        from confirm import run
        result,follow=study(),run()
        for path,obj in [(args.out,result),(args.second,follow)]:
            path.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n',encoding='utf8')
    if not args.no_html:
        build(result,follow,args.page)
    print('First paired difference (mm)',result['overall']['mean_delta_mm'],result['interval95_mm'])
    print('Grid comparison (mm)',follow['overall']['mean_reduction_mm'],follow['interval95_mm'])
