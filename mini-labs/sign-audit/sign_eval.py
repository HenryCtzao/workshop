"""Final comparison. Requires all twelve completed fits and a pinned test archive."""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from calibration import metrics,paired
from prepare import read
from slice_metrics import slices
from sign_train import SEEDS,ARCH,SPLITS,SignNet,config,run_dir,predict


def manifest(folder):
    base=config()
    runs={}
    for seed,method,arm in itertools.product(SEEDS,ARCH,SPLITS):
        dst=run_dir(folder,seed,method,arm)
        info=json.loads((dst/'run.json').read_text(encoding='utf8'))
        if (info['seed'],info['method'],info['arm'],info['config'])!=(seed,method,arm,base):
            raise ValueError('Mismatched run metadata')
        if not (dst/'weights.pt').is_file():raise FileNotFoundError(dst/'weights.pt')
        runs[(seed,method,arm)]=(dst,info)
    return runs


def probe_pairs(runs):
    out=[]
    for seed,method in itertools.product(SEEDS,ARCH):
        probes=[]
        for arm in SPLITS:
            dst,_=runs[seed,method,arm]
            with np.load(dst/'probe.npz',allow_pickle=False) as v:
                probes.append({k:v[k] for k in v.files})
        a,b=probes
        for name in ['truth','groups','index']:
            if not np.array_equal(a[name],b[name]):
                raise ValueError('Probe mismatch')
        result=paired(a['logits'],b['logits'],a['truth'],a['groups'],seed)
        out.append(dict(seed=seed,method=method,**result))
    return out


def stress(x):
    b=np.empty_like(x)
    for i,a in enumerate(x):
        b[i]=cv2.GaussianBlur(a,(5,5),1.2)
    return b


def confusion(logits,y,k=5):
    pred=logits.argmax(1)
    cm=np.zeros((43,43),dtype='i8')
    np.add.at(cm,(y,pred),1)
    np.fill_diagonal(cm,0)
    top=np.argsort(-cm.ravel(),kind='stable')[:k]
    return [dict(actual=int(i//43),predicted=int(i%43),n=int(cm.ravel()[i]))
            for i in top if cm.ravel()[i]]


def aggregate(rows):
    out=[]
    for method,arm in itertools.product(ARCH,SPLITS):
        data=[r for r in rows if r['method']==method and r['arm']==arm]
        if {r['seed'] for r in data}!=set(SEEDS) or len(data)!=len(SEEDS):
            raise ValueError('Wrong seed set')
        stats={}
        for condition,metrics_list in [('probe',['accuracy','macro_f1']),
                 ('test',['accuracy','macro_f1','ece','nll']),
                 ('blur',['accuracy','macro_f1','ece','nll']),
                 ('scaled',['ece','nll','coverage','accuracy_kept']),
                 ('scaled_blur',['ece','nll','coverage','accuracy_kept'])]:
            stats[condition]={}
            for key in metrics_list:
                vals=[r[condition][key] for r in data]
                if None in vals:
                    stats[condition][key]=None
                else:
                    stats[condition][key]=dict(mean=float(np.mean(vals)),sd=float(np.std(vals,ddof=1)))
        out.append(dict(method=method,arm=arm,metrics=stats))
    return out


def evaluate(folder):
    runs=manifest(folder)
    pairs=probe_pairs(runs)
    x,y,_=read(folder,'test')
    blurred=stress(x)
    ids=np.arange(len(y))
    results=[]
    extra=[]
    for (seed,method,arm),(dst,r) in runs.items():
        model=SignNet(method=='se')
        model.load_state_dict(torch.load(dst/'weights.pt',map_location='cpu',weights_only=True))
        model.to(memory_format=torch.channels_last)
        z=predict(model,x,ids,'cpu')
        zb=predict(model,blurred,ids,'cpu')
        t=r['temperature']
        r={k:v for k,v in r.items() if k not in ['loss','config']}
        r.update(test=metrics(z,y),blur=metrics(zb,y),scaled=metrics(z,y,t),scaled_blur=metrics(zb,y,t),
                 top_confusions=confusion(z,y))
        results.append(r)
        extra.append(dict(seed=seed,method=method,arm=arm,**slices(z,zb,y,t)))
        print(seed,method,arm,'probe %.4f test %.4f blur %.4f'%(
              r['probe']['accuracy'],r['test']['accuracy'],r['blur']['accuracy']),flush=True)
    return dict(config=config(),summary=aggregate(results),probe_differences=pairs,runs=results),extra


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,default=Path('cnn-results.json'))
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    result,extra=evaluate(args.folder)
    args.out.with_suffix('.slices.json').write_text(json.dumps(extra,separators=(',',':'),allow_nan=False)+'\n',encoding='utf8')
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
