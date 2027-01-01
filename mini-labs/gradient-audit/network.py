"""Small NumPy classifier with explicit derivatives and stateful optimizer steps."""
import numpy as np


def init(rng, widths=(784,64,10), dtype=np.float32):
    a,b,c = widths
    if min(widths) < 1 or c < 2:
        raise ValueError('Invalid layer size')
    def w(n,m):
        return (rng.normal(size=(n,m))*np.sqrt(2/n)).astype(dtype)
    return {'w':w(a,b), 'b':np.zeros(b,dtype), 'v':w(b,c), 'c':np.zeros(c,dtype)}


def scores(p, x):
    z = x @ p['w'] + p['b']
    h = np.maximum(z,0)
    return h @ p['v'] + p['c'], h


def objective(logits, y):
    """Return per-item cross-entropy and derivative of its mean w.r.t. logits."""
    if logits.ndim!=2 or not len(logits) or not np.isfinite(logits).all():
        raise ValueError('Invalid logits')
    if y.shape!=(len(logits),) or y.dtype.kind not in 'iu' or np.any(y<0) or np.any(y>=logits.shape[1]):
        raise ValueError('Expected integer class IDs')
    z=logits-logits.max(axis=1,keepdims=True)
    exp=np.exp(z)
    denom=exp.sum(axis=1,keepdims=True)
    ix=np.arange(len(y)),y
    loss=np.log(denom[:,0])-z[ix]
    grad=exp/denom
    grad[ix]-=1
    grad/=len(y)
    return loss,grad


def gradients(p,x,y):
    logits,h=scores(p,x)
    losses,d=objective(logits,y)
    middle=(d @ p['v'].T)*(h>0)
    return float(losses.mean(dtype=np.float64)), {
        'v': h.T @ d, 'c': d.sum(axis=0), 'w': x.T @ middle, 'b': middle.sum(axis=0)
    }


class Optimizer:
    def __init__(self, method, p):
        if method not in ('sgd','adam'):
            raise ValueError('Unknown optimizer')
        self.method,self.t=method,0
        if method=='adam':
            self.m={k:np.zeros_like(a) for k,a in p.items()}
            self.v={k:np.zeros_like(a) for k,a in p.items()}

    def step(self, p, grad):
        if set(grad)!=set(p) or any(a.shape!=grad[k].shape for k,a in p.items()):
            raise ValueError('Gradient shape mismatch')
        if not all(np.isfinite(a).all() for a in grad.values()):
            raise FloatingPointError('Non-finite gradient')
        self.t+=1
        for key,a in p.items():
            g=grad[key]
            if self.method=='sgd':
                a-=.1*g
            else:
                m,v=self.m[key],self.v[key]
                m*=.9
                m+=.1*g
                v*=.999
                v+=.001*(g*g)
                a-=.001*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)


def shift(frames, dx=0, dy=0):
    """Move images right/down by signed integer pixel offsets. Never wrap around."""
    frames=np.asarray(frames)
    if frames.ndim!=3 or not isinstance(dy,(int,np.integer)):
        raise ValueError('Expected N,H,W and integer vertical shift')
    n,h,w=frames.shape
    dx=np.asarray(dx)
    if dx.dtype.kind not in 'iu' or dx.shape not in ((),(n,)):
        raise ValueError('Expected integer horizontal offsets')
    out=np.zeros_like(frames)
    if abs(int(dy))>=h:
        return out
    y=slice(max(0,int(dy)),min(h,h+int(dy)))
    src_y=slice(max(0,-int(dy)),min(h,h-int(dy)))
    for off in np.unique(dx):
        j=int(off)
        if abs(j)>=w:
            continue
        pick=slice(None) if not dx.ndim else dx==j
        out[pick,y,max(0,j):min(w,w+j)]=frames[pick,src_y,max(0,-j):min(w,w-j)]
    return out


def derivative_check():
    rng=np.random.default_rng(283)
    x=rng.normal(size=(6,4))
    y=np.arange(6)%3
    p=init(rng,(4,5,3),np.float64)
    margin=float(np.min(abs(x@p['w']+p['b'])))
    eps=1e-5
    if margin<=eps*max(1.,np.abs(x).max()):
        raise ArithmeticError('A perturbation can cross the ReLU at zero')
    _,g=gradients(p,x,y)
    worst={}
    for k,a in p.items():
        delta=[]
        for ix in np.ndindex(a.shape):
            v=a[ix]
            a[ix]=v+eps
            hi=objective(scores(p,x)[0],y)[0].mean()
            a[ix]=v-eps
            lo=objective(scores(p,x)[0],y)[0].mean()
            a[ix]=v
            delta.append(abs(float(g[k][ix]-(hi-lo)/(2*eps))))
        worst[k]=max(delta)
    def clipped(z):
        return -np.log(1/(1+np.exp(-z))+1e-8)
    error,update=objective(np.array([[0.,-40.]]),np.array([1]))
    gap=(clipped(-40+eps)-clipped(-40-eps))/(2*eps)
    if max(worst.values())>=1e-8:
        raise ArithmeticError('Derivative mismatch')
    return dict(n=sum(a.size for a in p.values()),step=eps,margin=margin,max_error=worst,
                extreme=dict(floored_loss=float(clipped(-40)), stable_loss=float(error[0]),
                             floored_numeric=float(gap), stable_gradient=float(update[0,1])))
