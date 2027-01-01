"""Split diagnostics, calibration, and paired uncertainty. NumPy only."""
import numpy as np


def allocation(y,group,seed):
    """Hold identical probes. Swap neighbor frames into slots of exactly the same class."""
    rng=np.random.default_rng(seed)
    train,cal,probe,positions,neighbors=[],[],[],[],[]
    for c in np.unique(y):
        ids=np.flatnonzero(y==c)
        tracks=rng.permutation(np.unique(group[ids]))
        nprobe=max(1,round(.20*len(tracks)))
        ncal=max(1,round(.10*len(tracks)))
        p,rest=tracks[:nprobe],tracks[nprobe:]
        reserved,other=rest[:ncal],rest[ncal:]
        cal.extend(ids[np.isin(group[ids],reserved)])
        fit=ids[np.isin(group[ids],other)]
        if len(fit)<nprobe*6: raise ValueError('Too few training frames')
        positions.extend(len(train)+rng.choice(len(fit),size=nprobe*6,replace=False))
        train.extend(fit)
        for t in p:
            ix=ids[group[ids]==t]
            if len(ix)<18: raise ValueError('Short track')
            sampled=np.linspace(0,len(ix)-1,6).round().astype(int)
            probe.extend(ix[sampled])
            nearby=np.where(sampled==len(ix)-1,sampled-1,sampled+1)
            neighbors.extend(ix[nearby])
    isolated=np.array(train)
    adjacent=isolated.copy()
    adjacent[positions]=neighbors
    cal,probe=np.array(cal),np.array(probe)
    if not np.array_equal(y[isolated],y[adjacent]):
        raise ValueError('Training label slots differ')
    if set(group[isolated])&set(group[probe]) or set(group[adjacent])&set(group[cal]):
        raise ValueError('Unexpected track overlap')
    if set(group[probe])&set(group[cal]) or not set(group[probe])<=set(group[adjacent]):
        raise ValueError('Invalid reserved tracks')
    for fit in [isolated,adjacent]:
        if len(np.unique(np.r_[fit,cal,probe]))!=len(fit)+len(cal)+len(probe):
            raise ValueError('A single image appears twice')
    return dict(isolated=isolated,adjacent=adjacent,probe=probe,cal=cal)


def stable_logits(scores,temperature):
    a=np.asarray(scores,dtype=np.float64)
    if not np.isfinite(a).all() or not .2<=temperature<=5:
        raise ValueError('Invalid logits or temperature')
    z=(a-a.max(1,keepdims=True))/temperature
    return z-np.log(np.exp(z).sum(1,keepdims=True))


def temperature(logits,y):
    """Convex in inverse temperature. Bisect the derivative of the calibration NLL."""
    z=np.asarray(logits,dtype=np.float64)
    if not len(y) or z.ndim!=2 or len(y)!=len(z) or not np.isfinite(z).all():
        raise ValueError('Invalid calibration input')
    z=z-z.max(axis=1,keepdims=True)
    observed=z[np.arange(len(z)),y].mean()
    lo,hi=.2,5.
    for _ in range(32):
        mid=(hi+lo)/2
        p=np.exp(z*mid)
        der=np.mean((p*z).sum(1)/p.sum(1))-observed
        if abs(der)<1e-13:
            if not z.any():return 1.
            return float(1/mid)
        if der>0:hi=mid
        else:lo=mid
    return float(1/((hi+lo)/2))


def metrics(logits,y,t=1.):
    lp=stable_logits(logits,t)
    pred=lp.argmax(1)
    correct=(pred==y)
    conf=np.exp(lp.max(1))
    labels=np.arange(lp.shape[1])
    cm=np.zeros((len(labels),len(labels)),dtype=int)
    np.add.at(cm,(y,pred),1)
    macro_f1=np.mean(2*cm.diagonal()/np.maximum(cm.sum(1)+cm.sum(0),1))
    bucket=np.minimum(14,(conf*15).astype(int))
    ece=np.abs(np.bincount(bucket,weights=correct.astype(float)-conf)).sum()/len(y)
    keep=conf>=.95
    return dict(n=len(y),correct=int(correct.sum()),accuracy=float(correct.mean()),
                macro_f1=float(macro_f1),ece=float(ece),
                nll=float(-lp[np.arange(len(y)),y].mean()),coverage=float(keep.mean()),
                accuracy_kept=float(correct[keep].mean()) if keep.any() else None)


def paired(left,right,y,groups,seed):
    """Accuracy of right minus left under paired resampling of complete tracks."""
    delta=(right.argmax(1)==y).astype(float)-(left.argmax(1)==y)
    ids,g=np.unique(groups,return_inverse=True)
    count=np.bincount(g)
    diff=np.bincount(g,weights=delta)
    draw=np.random.default_rng(1000+seed).integers(len(ids),size=(2000,len(ids)))
    sims=diff[draw].sum(1)/count[draw].sum(1)
    low,high=np.quantile(sims,[.025,.975])
    return dict(delta=float(delta.mean()),low=float(low),high=float(high),
                track_count=len(ids),draws=2000)
