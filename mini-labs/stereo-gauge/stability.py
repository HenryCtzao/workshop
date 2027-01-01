"""Post hoc repeatability and single-corner perturbation. Reports aggregates only."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from corners import detect
from images import collect
from stereo import fit,measure,reduce_rows,FLAGS,write


def extract(folder,optimized):
    cv2.setUseOptimized(optimized)
    views,failures=detect(collect(folder))
    if failures or len(views)!=13:
        raise ValueError('Need all 13 pairs')
    return views


def signature(views):
    h=sha256()
    for v in sorted(views,key=lambda view:int(view.key)):
        for xy in [v.left,v.right]:
            h.update(np.ascontiguousarray(xy,dtype='<f8').tobytes())
    return h.hexdigest()


def evaluate(views):
    values={}
    for name in FLAGS:
        rows=[]
        for v in views:
            rig=fit([u for u in views if u.key!=v.key],name)
            rows.append(measure(rig,v)[0])
        values[name]=reduce_rows(rows)['median_edge_pct']
    values['gap_pp']=values['standard5']-values['radial2']
    return values


def shift(views,dx):
    # Offset only left #27 (zero-based) in pair 9. Do not modify the reference arrays.
    out=[]
    for v in views:
        if v.key=='9':
            left=v.left.copy()
            left[27,0]+=dx
            v=replace(v,left=left)
        out.append(v)
    if sum(v.key=='9' for v in views)!=1:
        raise ValueError('Expected one pair 9')
    return out


def study(folder):
    table=[]
    for mode in ['default','reference']:
        for _ in range(3):
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--probe',mode,'--images',str(folder)],
                             capture_output=True,text=True,check=True,timeout=360)
            obs=json.loads(p.stdout)
            print(mode,obs['digest'][:10],obs['values'],flush=True)
            table.append(obs)
    base=extract(folder,False)
    original=signature(base)
    cases=[]
    for dx in [-1.12,-.5,0.,.5,1.12]:
        cases.append(dict(dx_px=dx,**evaluate(shift(base,dx))))
    if signature(base)!=original:
        raise AssertionError('Input changed')
    return dict(note='Exploratory. Pair 9 left, corner 27, zero-based. Fixed image order and CV seed. '
                     'No device or accuracy guarantee.',opencv=cv2.__version__,numpy=np.__version__,
                runs=table,reference_digest=original,intervention=cases)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',type=Path,default=Path('local/images'))
    p.add_argument('--out',type=Path,default=Path('stability.json'))
    p.add_argument('--probe',choices=['default','reference'],help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.probe:
        v=extract(args.images,args.probe=='default')
        print(json.dumps(dict(mode=args.probe,digest=signature(v),values=evaluate(v)),allow_nan=False))
    else:
        write(args.out,study(args.images))
