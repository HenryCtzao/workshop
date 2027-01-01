"""Matched small MNIST runs. Keep images, logits and demo weights out of git."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
from network import init, gradients, scores, objective, Optimizer, shift, derivative_check

SHA='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
SEEDS=tuple(range(101,109))
METHODS=('sgd','adam')
STEPS=('plain','jitter')
TESTS={'clean':(0,0),'right':(2,0),'left':(-2,0),'down':(0,2)}
ROOT=Path(__file__).resolve().parent


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def get_archive(path, download):
    if not path.exists() and download:
        from urllib.request import urlopen
        url='https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
        with urlopen(url,timeout=45) as fp:
            b=fp.read(12_000_001)
        if hashlib.sha256(b).hexdigest()!=SHA:
            raise ValueError('Unexpected download')
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:
            f.write(b)
    if not path.is_file() or digest(path)!=SHA:
        raise ValueError('Supply the verified Keras mnist.npz, or use --download for an absent file')


def split(y):
    rng=np.random.default_rng(20270101)
    blocks=[rng.permutation(np.flatnonzero(y==c)) for c in range(10)]
    if min(map(len,blocks))<1500:
        raise ValueError('Missing labels')
    return np.concatenate([v[:1200] for v in blocks]),np.concatenate([v[1200:1500] for v in blocks])


def batches(n,seed,augment,epochs=12):
    if n<1:
        raise ValueError('Empty dataset')
    order=np.random.default_rng([seed,1])
    shifts=np.random.default_rng([seed,2])
    for epoch in range(epochs):
        ids=order.permutation(n)
        for start in range(0,n,128):
            ix=ids[start:start+128]
            dx=shifts.integers(-2,3,len(ix)) if augment else None
            yield epoch,ix,dx


def vectors(x):
    return x.reshape(len(x),-1).astype(np.float32)/np.float32(255)


def predict(p,x,y,dx=0,dy=0):
    labels=[]
    total=0.
    for j in range(0,len(y),256):
        part=x[j:j+256]
        z,_=scores(p,vectors(shift(part,dx,dy) if dx or dy else part))
        error,_=objective(z,y[j:j+256])
        labels.append(z.argmax(1))
        total+=float(error.sum(dtype=np.float64))
    return np.concatenate(labels),total/len(y)


def fit(x,y,valid,seed,method,mode):
    p=init(np.random.default_rng([seed,0]))
    opt=Optimizer(method,p)
    history=[]
    count,total=0,0.
    for epoch,ix,dx in batches(len(y),seed,mode=='jitter'):
        frames=x[ix]
        if dx is not None:
            frames=shift(frames,dx)
        loss,g=gradients(p,vectors(frames),y[ix])
        opt.step(p,g)
        count+=len(ix)
        total+=len(ix)*loss
        if count==len(y):
            pred,_=predict(p,*valid)
            history.append([round(total/count,8),int(sum(pred==valid[1]))])
            count,total=0,0.
    if len(history)!=12 or opt.t!=1128:
        raise RuntimeError('Unequal training budget')
    sig=hashlib.sha256()
    for k in sorted(p):
        sig.update(k.encode())
        sig.update(p[k].astype('<f4').tobytes())
    return p,dict(method=method,mode=mode,seed=seed,epochs=history,updates=opt.t,sha256=sig.hexdigest())


def outcomes(ref,alt):
    if ref.shape!=alt.shape or ref.ndim!=1 or ref.dtype!=bool or alt.dtype!=bool:
        raise ValueError('Expected two boolean correctness arrays')
    return [int(np.sum(~ref & alt)),int(np.sum(ref & ~alt))]


def overlap(x,v,test):
    # Count later rows with an exact pixel match. No raw hashes in the report.
    def keys(rows):
        return [hashlib.sha256(im.tobytes()).digest() for im in rows]
    a,b,c=keys(x),keys(v),keys(test)
    train,valid=set(a),set(b)
    return dict(unique=[len(train),len(valid),len(set(c))],valid_in_train=sum(i in train for i in b),
                test_in_train=sum(i in train for i in c),test_in_valid=sum(i in valid for i in c))


def run(args):
    get_archive(args.archive,args.download)
    with np.load(args.archive,allow_pickle=False) as z:
        x,y=z['x_train'],z['y_train']
        t,v=split(y)
        train,valid=(x[t],y[t]),(x[v],y[v])
        del x,y
    checks=derivative_check()
    fits={}
    for seed in SEEDS:
        for method in METHODS:
            for mode in STEPS:
                fits[seed,method,mode]=fit(*train,valid,seed,method,mode)
        print('Fitted',len(fits),'of 32',flush=True)
    # Access test images only after every checkpoint has been selected.
    with np.load(args.archive,allow_pickle=False) as z:
        x,y=z['x_test'],z['y_test']
    pairs=[]
    for seed in SEEDS:
        for method in METHODS:
            base={}
            for mode in STEPS:
                p,row=fits[seed,method,mode]
                measurements={}
                for case,(dx,dy) in TESTS.items():
                    pred,loss=predict(p,x,y,dx,dy)
                    correct=pred==y
                    if case=='clean':
                        clean=correct
                    if mode=='plain':
                        base[case]=correct
                    else:
                        pairs.append([seed,method,case,*outcomes(base[case],correct)])
                    per_class=np.bincount(y[correct],minlength=10).tolist()
                    measurements[case]=[int(correct.sum()),round(loss,8),*outcomes(clean,correct),per_class]
                row['test']=measurements
    resamples=np.random.default_rng(8101).integers(0,len(SEEDS),size=(2000,len(SEEDS)))
    effect={}
    for method in METHODS:
        delta=np.array([(a-b)/100 for s,m,k,a,b in pairs if k=='right' and method==m])
        draws=delta[resamples].mean(1)
        effect[method]=dict(mean_pp=float(delta.mean()),median_pp=float(np.median(delta)),
            min_pp=float(delta.min()),max_pp=float(delta.max()),ci=np.quantile(draws,[.025,.975]).tolist())
    artifact=dict(archive=SHA,version=dict(python=sys.version.split()[0],numpy=np.__version__),
        source={k:hashlib.sha256((ROOT/k).read_text('utf8').encode()).hexdigest()
                for k in ('network.py','study.py','protocol.md')},checks=checks,
        split=[len(train[1]),len(valid[1]),len(y)],overlap=overlap(train[0],valid[0],x),
        class_n=np.bincount(y).tolist(),epoch_columns=['mean_batch_loss_weighted_by_n','valid_correct'],
        test_columns=['correct','mean_nll','rescued_vs_clean','lost_vs_clean','correct_by_class'],
        runs=[row for _,row in fits.values()],paired_columns=['seed','method','case','rescued','lost'],
        paired=pairs,primary=effect)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    encoded=json.dumps(artifact,allow_nan=False,ensure_ascii=False,separators=(',',':'))
    args.out.write_text(encoded+'\n',encoding='utf8')
    print('Primary:',effect,'overlap:',artifact['overlap'],flush=True)
    if args.demo:
        if args.demo.suffix!='.html':
            raise ValueError('Choose a private HTML file')
        from report import build
        demo={m+'_'+k:fits[101,m,k][0] for m in METHODS for k in STEPS}
        build(artifact,args.demo,demo)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=Path.home()/'.keras'/'datasets'/'mnist.npz')
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--out',type=Path,default=Path('results.json'))
    parser.add_argument('--demo',type=Path)
    run(parser.parse_args())
