"""Cross-check the numeric evidence with the standard library and render an offline demo."""
from collections import defaultdict
from pathlib import Path
from statistics import mean,median
import argparse
import base64
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parent
TESTS=('clean','right','left','down')
METHODS=('sgd','adam')
MODES=('plain','jitter')
SEEDS=tuple(range(101,109))


def expect(ok,label):
    if not ok:
        raise ValueError('Inconsistent '+label)


def paired(before,after,rescued,lost,n):
    expect(type(rescued)==type(lost)==int and 0<=rescued<=n-before and 0<=lost<=before
           and rescued-lost==after-before,'paired outcomes')


def verify(d):
    expect(d['split']==[12000,3000,10000] and sum(d['class_n'])==10000 and len(d['class_n'])==10,'split')
    expect(set(d['source'])=={'network.py','study.py','protocol.md'},'experiment files')
    for k,h in d['source'].items():
        expect(hashlib.sha256((ROOT/k).read_text(encoding='utf8').encode()).hexdigest()==h,k)
    expect(d['checks']['n']==43 and max(d['checks']['max_error'].values())<1e-8,'gradients')
    expect(d['overlap']==dict(unique=d['split'],valid_in_train=0,test_in_train=0,test_in_valid=0),'images')
    rec={(r['seed'],r['method'],r['mode']):r for r in d['runs']}
    expect(len(rec)==len(d['runs'])==32 and len({r['sha256'] for r in d['runs']})==32,'independent fits')
    pairs={(s,m,k):(a,b) for s,m,k,a,b in d['paired']}
    expect(len(pairs)==len(d['paired'])==64,'comparisons')
    for row in rec.values():
        expect(row['updates']==1128 and len(row['epochs'])==12 and len(row['sha256'])==64,'budget')
        for loss,hits in row['epochs']:
            expect(math.isfinite(loss) and loss>=0 and type(hits)==int and 0<=hits<=3000,'epoch')
        expect(set(row['test'])==set(TESTS),'conditions')
        for name,(hits,nll,a,b,each) in row['test'].items():
            expect(type(hits)==int and math.isfinite(nll) and nll>=0 and hits==sum(each)
                   and len(each)==10 and all(type(v)==int and 0<=v<=t for v,t in zip(each,d['class_n'])),'test results')
            paired(row['test']['clean'][0],hits,a,b,10000)
            expect(name!='clean' or a==b==0,'identity')
    for m in METHODS:
        delta=[]
        for s in SEEDS:
            for k in TESTS:
                a,b=pairs[s,m,k]
                before,after=(rec[s,m,j]['test'][k][0] for j in MODES)
                paired(before,after,a,b,10000)
                if k=='right':
                    delta.append((after-before)/100)
        effect=d['primary'][m]
        for name,op in [('mean_pp',mean),('min_pp',min),('max_pp',max),('median_pp',median)]:
            expect(abs(effect[name]-op(delta))<1e-10,'effect size')
        lo,hi=effect['ci']
        expect(min(delta)<=lo<=hi<=max(delta),'seed bounds')
    return rec


def pack(demo,records):
    """Use scaled signed 16-bit integers for local exploration, separate from float32 metrics."""
    import numpy as np
    out={}
    for name,p in demo.items():
        m,k=name.split('_')
        sig=hashlib.sha256()
        for key in sorted(p):
            sig.update(key.encode())
            sig.update(p[key].astype('<f4').tobytes())
        expect(sig.hexdigest()==records[101,m,k]['sha256'],'demo seed')
        layers={}
        for key,a in p.items():
            scale=float(np.max(abs(a)))/32767 or 1.
            q=np.rint(a.astype(np.float64)/scale).astype('<i2')
            expect(float(np.max(abs(q.astype(np.float64)*scale-a)))<=scale*.50001,'encoding error')
            layers[key]=[scale,base64.b64encode(q.tobytes()).decode('ascii')]
        out[name]=layers
    expect(set(out)=={m+'_'+k for m in METHODS for k in MODES},'model set')
    return out


def build(d,out,demo=None):
    rec=verify(d)
    bundle=dict(class_n=d['class_n'],checks=d['checks'],primary=d['primary'],models=pack(demo,rec) if demo else {},
                scores={m+'_'+a:[rec[s,m,a]['test'] for s in SEEDS] for m in METHODS for a in MODES},
                changes=d['paired'],training={m+'_'+a:[rec[s,m,a]['epochs'] for s in SEEDS]
                                             for m in METHODS for a in MODES})
    if out.suffix.lower()!='.html':
        raise ValueError('Choose an HTML file')
    tpl=(ROOT/'lab.html.in').read_text(encoding='utf8')
    expect(tpl.count('/*DATA*/null')==1,'template')
    data=json.dumps(bundle,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(tpl.replace('/*DATA*/null',data),encoding='utf8')
    print(out.name,out.stat().st_size,'bytes')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--input',type=Path,default=ROOT/'results.json')
    p.add_argument('--out',type=Path,default=ROOT/'local'/'summary.html')
    args=p.parse_args()
    report=json.loads(args.input.read_text('utf8'))
    verify(report)
    print('Verified 32 training histories, 128 test conditions and 64 paired comparisons.')
    if not args.check:
        build(report,args.out)
