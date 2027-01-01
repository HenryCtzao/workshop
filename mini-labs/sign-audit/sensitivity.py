"""Sensitivity supplement. No retraining, threshold search or changes to the primary table."""
from pathlib import Path
import argparse
import json
import math

import cv2
import numpy as np
import torch

from calibration import metrics
from overlap import lookup,require
from prepare import read
from sign_eval import manifest,stress,SignNet,predict


def sensitivity(folder,primary):
    runs=manifest(folder)
    train,tlabels,_=read(folder,'train')
    x,y,_=read(folder,'test')
    pairs=lookup(train,x,tlabels,y)
    del train
    require(len(pairs)==8 and all(y[i]==14 for i,_ in pairs),'Unexpected matched subset')
    keep=np.ones(len(y),dtype=bool)
    keep[[i for i,_ in pairs]]=False
    outside=y!=14
    require(int(keep.sum())==12622 and set(y[keep])==set(range(43)),'Unexpected class set')
    blurred=stress(x)
    ids=np.arange(len(y))
    result=[]
    for (seed,method,arm),(dst,run) in runs.items():
        model=SignNet(method=='se')
        model.load_state_dict(torch.load(dst/'weights.pt',map_location='cpu',weights_only=True))
        model.to(memory_format=torch.channels_last)
        a=predict(model,x,ids,'cpu')
        b=predict(model,blurred,ids,'cpu')
        t=run['temperature']
        base,=[r for r in primary['runs'] if (r['seed'],r['method'],r['arm'])==(seed,method,arm)]
        r=dict(seed=seed,method=method,arm=arm)
        for key,z,temp in [('test',a,1.),('blur',b,1.),('scaled',a,t),('scaled_blur',b,t)]:
            for metric,value in metrics(z,y,temp).items():
                require(math.isclose(value,base[key][metric],rel_tol=1e-8,abs_tol=1e-9),
                        f'Full test reproduction failed for {key}/{metric}')
            r[key]=metrics(z[keep],y[keep],temp)
        r['without_class14']={key:int((z[outside].argmax(1)==y[outside]).sum())
                              for key,z in [('test',a),('blur',b)]}
        result.append(r)
        print(seed,method,arm,'verified',flush=True)
    return dict(n=int(keep.sum()),removed=len(pairs),outside_n=int(outside.sum()),runs=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--primary',type=Path,default=Path('cnn-results.json'))
    p.add_argument('--out',type=Path,default=Path('sensitivity.json'))
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    result=sensitivity(args.folder,json.loads(args.primary.read_text(encoding='utf8')))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
