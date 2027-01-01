"""Small controlled paired experiments. CPU by default. Does not open test data."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter,sleep

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from calibration import allocation,metrics,temperature
from prepare import read

SEEDS=(42,43,44)
SPLITS=('isolated','adjacent')
ARCH=('plain','se')
EPOCHS=12
BATCH=128
ROOT=Path(__file__).resolve().parent


def config():
    return hashlib.sha256(b''.join((ROOT/name).read_bytes().replace(b'\r\n',b'\n')
        for name in ['experiment.md','prepare.py','sign_train.py','calibration.py','audit.py'])).hexdigest()


class ChannelGate(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.fn=nn.Sequential(nn.Linear(n,max(2,n//8)),nn.ReLU(),nn.Linear(max(2,n//8),n),nn.Sigmoid())

    def forward(self,x):
        return x*self.fn(x.mean((2,3)))[:,:,None,None]


def layer(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),
                         nn.ReLU(),nn.MaxPool2d(2))


class SignNet(nn.Module):
    def __init__(self,attention):
        super().__init__()
        self.a=layer(3,12)
        self.b=layer(12,24)
        self.c=layer(24,48)
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(48*3*3,96),nn.ReLU(),nn.Linear(96,43))
        # Construct gates last so the shared random weights are identical.
        self.gates=nn.ModuleList([ChannelGate(c) if attention else nn.Identity() for c in (12,24,48)])

    def forward(self,x):
        x=(x.float()-127.5)/64.
        x=self.gates[0](self.a(x))
        x=self.gates[1](self.b(x))
        x=self.gates[2](self.c(x))
        return self.head(x)


def inputs(x,ids,device):
    return torch.as_tensor(x[ids],device=device).permute(0,3,1,2).float()


def augment(x,rng):
    # Common shift per batch. Brightness gain is sampled separately per frame.
    dx,dy=rng.integers(0,5,2)
    x=F.pad(x,(2,2,2,2),mode='replicate')[:,:,dy:dy+30,dx:dx+30]
    gain=torch.as_tensor(rng.uniform(.85,1.15,(len(x),1,1,1)),device=x.device,dtype=x.dtype)
    return (x*gain).clamp(0,255).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(net,x,ids,device):
    net.eval()
    buf=[]
    for j in range(0,len(ids),BATCH):
        buf.append(net(inputs(x,ids[j:j+BATCH],device)).cpu().numpy())
    logits=np.concatenate(buf)
    if not np.isfinite(logits).all():raise FloatingPointError('Non-finite logits')
    return logits


def run_dir(folder,seed,method,arm):
    return folder/'runs'/f'{seed}-{method}-{arm}'


def train_one(x,y,g,plan,folder,device,seed,method,arm,rest):
    dst=run_dir(folder,seed,method,arm)
    dst.mkdir(exist_ok=True,parents=True)
    meta=dst/'run.json'
    if meta.exists():
        info=json.loads(meta.read_text(encoding='utf8'))
        if info['config']!=config() or not (dst/'weights.pt').exists():
            raise ValueError('Configuration changed. Use a fresh runs directory.')
        print('Complete',dst.name)
        return
    train,probe,cal=plan[arm],plan['probe'],plan['cal']
    rng=np.random.default_rng(seed+239)
    torch.manual_seed(seed)
    net=SignNet(method=='se').to(device=device,memory_format=torch.channels_last)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS,eta_min=.00015)
    start=perf_counter()
    history=[]
    for epoch in range(1,EPOCHS+1):
        order=rng.permutation(train)
        net.train()
        total=0.
        for j in range(0,len(order),BATCH):
            ix=order[j:j+BATCH]
            image=augment(inputs(x,ix,device),rng)
            labels=torch.as_tensor(y[ix],device=device)
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(image),labels)
            loss.backward()
            optimizer.step()
            total+=loss.item()*len(ix)
            if rest:sleep(rest)
        scheduler.step()
        epoch_loss=total/len(train)
        if not np.isfinite(epoch_loss):
            raise FloatingPointError('Loss is not finite')
        history.append(epoch_loss)
        print(f'{dst.name} epoch {epoch:2}/{EPOCHS} loss={epoch_loss:.4f} '
              f'elapsed={perf_counter()-start:.1f}s',flush=True)
    c=predict(net,x,cal,device)
    temp=temperature(c,y[cal])
    z=predict(net,x,probe,device)
    obs=metrics(z,y[probe])
    info=dict(seed=seed,arm=arm,method=method,temperature=temp,parameters=sum(p.numel() for p in net.parameters()),
              fit_n=len(train),calibration_n=len(cal),probe_n=len(probe),
              shared_tracks=int(np.intersect1d(g[train],g[probe]).size),
              substituted_frames=int(np.sum(plan['isolated']!=train)),probe=obs,loss=history,
              config=config(),torch=torch.__version__,device=str(device))
    torch.save({k:v.cpu() for k,v in net.state_dict().items()},dst/'weights.pt')
    np.savez(dst/'probe.npz',index=probe,logits=z,truth=y[probe],groups=g[probe])
    tmp=dst/'run.tmp'
    tmp.write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(meta)
    print('probe accuracy %.3f temperature %.3f'%(obs['accuracy'],temp),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--method',choices=ARCH)
    p.add_argument('--arm',choices=SPLITS)
    p.add_argument('--rest-ms',type=float,default=0.)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    x,y,g=read(args.folder,'train')
    for seed in SEEDS:
        if args.seed and args.seed!=seed:continue
        plan=allocation(y,g,seed)
        for method in ARCH:
            if args.method and args.method!=method:continue
            for arm in SPLITS:
                if not args.arm or args.arm==arm:
                    train_one(x,y,g,plan,args.folder,args.device,seed,method,arm,args.rest_ms/1000)


if __name__=='__main__':
    main()
