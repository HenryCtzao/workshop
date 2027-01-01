"""Train without looking at held-out metrics. Each completed run may be resumed."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

from data import read_grid, partitions
from model import Inspector, score_map, loss_fn
from metrics import operating_point

SEEDS = (17, 29, 43)
METHODS = ('gray', 'contrast')
SCHEDULE = {'ksdd': (30, 25), 'ksdd2': (15, 108)}
ROOT = Path(__file__).resolve().parent
BATCH = 12


def path_for(folder, dataset, fold, method, seed):
    return folder/'runs'/f'{dataset}-{fold}-{method}-{seed}'


def config_hash():
    return hashlib.sha256(b''.join((ROOT/name).read_bytes().replace(b'\r\n',b'\n')
        for name in ('data.py','fit.py','model.py','metrics.py','protocol.md'))).hexdigest()


def seed_all(seed):
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def batches(positive, negative, steps, rng, device):
    # One third positives. Sampling only the fit partition, with replacement.
    a = rng.choice(positive, (steps, BATCH//3))
    b = rng.choice(negative, (steps, 2*BATCH//3))
    return torch.tensor(np.concatenate([a, b], 1), dtype=torch.long, device=device)


def augment(batch, mask):
    n = len(batch)
    device = batch.device
    def rand():
        return torch.rand(n, 1, 1, 1, device=device)
    for axis in (2, 3):
        flip = rand() < .5
        batch = torch.where(flip, batch.flip(axis), batch)
        mask = torch.where(flip, mask.flip(axis), mask)
    noise = torch.randn_like(batch) * (rand()*1.5)
    return (batch*(.9+.2*rand()) + 8*rand()-4 + noise).clamp(0,255), mask


@torch.no_grad()
def validate(model, x, y, val):
    model.eval()
    predictions, losses = [], []
    for ix in val.split(BATCH):
        logits = model(x[ix].float().contiguous(memory_format=torch.channels_last))
        predictions.append(score_map(logits))
        losses.append(F.binary_cross_entropy_with_logits(logits, y[ix].float())*len(ix))
    scores = torch.cat(predictions).cpu().numpy()
    labels = y[val].flatten(1).amax(1).cpu().numpy().astype(bool)
    return float(average_precision_score(labels, scores)), float(sum(losses)/len(val)), scores, labels


def train_one(data, x, y, fold, dataset, method, seed, out, rest=0.):
    device = x.device
    fit, valid, _ = partitions(data, dataset, fold)
    stamp = config_hash()
    if (out/'training.json').exists():
        log = json.loads((out/'training.json').read_text())
        if log['config_hash'] != stamp or not (out/'best.pt').exists():
            raise RuntimeError(f'Configuration changed, retain {out} and use a new runs directory')
        print('already complete', out.name)
        return
    out.mkdir(exist_ok=True, parents=True)
    labels = data['y'].any((1, 2))
    positive, negative = fit[labels[fit]], fit[~labels[fit]]
    val = torch.as_tensor(valid, device=device)
    seed_all(seed)
    rng = np.random.default_rng(seed)
    model = Inspector(method == 'contrast').to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.0002)
    epochs, steps = SCHEDULE[dataset]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00015)
    best, history = (-1., -np.inf), []
    start = perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        losses = []
        for ix in batches(positive, negative, steps, rng, device):
            inputs, truth = augment(x[ix].float(), y[ix])
            opt.zero_grad(set_to_none=True)
            logits = model(inputs.contiguous(memory_format=torch.channels_last))
            loss = loss_fn(logits, truth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            losses.append(loss.detach())
            if rest:
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                sleep(rest)
        schedule.step()
        ap, bce, scores, observed = validate(model, x, y, val)
        train_loss = torch.stack(losses).mean().item()
        if not np.isfinite([ap,bce,train_loss]).all():
            raise FloatingPointError('Loss not finite')
        history.append(dict(epoch=epoch, loss=train_loss, val_ap=ap, val_bce=bce))
        if (ap, -bce) > best:
            best = (ap, -bce)
            checkpoint = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            cutoff = operating_point(scores, observed)
        print(f'{out.name} {epoch:02}/{epochs} loss={train_loss:.4f} valAP={ap:.4f} '
              f'best={best[0]:.4f}@{best_epoch} elapsed={perf_counter()-start:.1f}s', flush=True)
    torch.save({k:v.cpu() for k,v in checkpoint.items()}, out/'best.pt')
    record = dict(dataset=dataset, fold=fold, seed=seed, method=method,
                  fit_n=len(fit), valid_n=len(valid), best_epoch=best_epoch,
                  cutoff=cutoff, config_hash=stamp, torch=torch.__version__,
                  device=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu',
                  history=history)
    temp = out/'training.tmp'
    temp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(out/'training.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--dataset', choices=['ksdd','ksdd2','all'], default='all')
    parser.add_argument('--method', choices=[*METHODS,'all'], default='all')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--fold', type=int, choices=(0,1,2))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--rest-ms', type=float, default=0, help='Optional pause after an optimizer update')
    args = parser.parse_args()
    torch.set_num_threads(4)
    for dataset in (('ksdd','ksdd2') if args.dataset=='all' else (args.dataset,)):
        data = read_grid(args.folder, dataset)
        x = torch.as_tensor(data['x'], device=args.device)[:,None]
        y = torch.as_tensor(data['y'], device=args.device)[:,None]
        for seed in ((args.seed,) if args.seed else SEEDS):
            for fold in range(3 if dataset=='ksdd' else 1):
                if args.fold is not None and args.fold != fold:
                    continue
                for method in (METHODS if args.method=='all' else (args.method,)):
                    out = path_for(args.folder, dataset, fold, method, seed)
                    train_one(data, x, y, fold, dataset, method, seed, out, args.rest_ms/1000)
        del x,y,data


if __name__ == '__main__':
    main()
