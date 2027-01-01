"""Estimate paired differences from held-out predictions without pooling repeated runs."""
import argparse
from pathlib import Path
import json

import numpy as np

SEEDS = (17, 29, 43)


def read_prediction(folder, dataset, fold, method, seed):
    path = folder/'evaluation'/f'{dataset}-{fold}-{method}-{seed}.npz'
    with np.load(path, allow_pickle=False) as arrays:
        return {k: arrays[k] for k in arrays.files if k != 'masks'}


def group_weights(group, repeats, rng):
    groups, inv = np.unique(group, return_inverse=True)
    draws = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=repeats)
    return draws[:, inv]


def weighted_aps(y, scores, weights):
    """Average precision for many bootstrap resamples, keeping exact ties together."""
    order = np.argsort(-scores, kind='stable')
    ends = np.r_[scores[order][1:] != scores[order][:-1], True]
    y = y[order].astype(np.float64)
    result = []
    for start in range(0, len(weights), 128):
        w = weights[start:start+128, order]
        seen = w.cumsum(1)[:,ends]
        hits = (w*y).cumsum(1)[:,ends]
        precision = hits / np.maximum(1, seen)
        increments = np.diff(hits, axis=1, prepend=0.)
        ap = (precision*increments).sum(1)/np.maximum(1., hits[:,-1])
        ap[hits[:,-1] == 0] = np.nan
        result.extend(ap.tolist())
    return np.array(result)


def paired(folder, dataset, repeats=2000):
    rng = np.random.default_rng(20270101)
    differences = []
    for fold in range(3 if dataset=='ksdd' else 1):
        ref = read_prediction(folder, dataset, fold, 'gray', SEEDS[0])
        weights = group_weights(ref['group'], repeats, rng)
        for seed in SEEDS:
            both = []
            for method in ('gray','contrast'):
                d = read_prediction(folder, dataset, fold, method, seed)
                for k in ['index','truth','group']:
                    if not np.array_equal(d[k],ref[k]):
                        raise ValueError(f'Predictions not paired: {k}')
                both.append(weighted_aps(d['truth'], d['scores'], weights))
            differences.append(both[1]-both[0])
    delta = np.mean(differences, axis=0)
    lo, hi = np.nanquantile(delta, [.025,.975])
    return dict(low=float(lo), high=float(hi), draws=int(np.isfinite(delta).sum()),
                requested=repeats, unit='part' if dataset=='ksdd' else 'image')


def aggregate(rows):
    """Equal fold weighting for AP. Confusion counts are totals per seed, then averaged."""
    per_seed = []
    for seed in sorted({r['seed'] for r in rows}):
        use = [r for r in rows if r['seed']==seed]
        totals = {k:sum(r[k] for r in use) for k in ['n','fp','fn','tp','tn','cost']}
        pos = totals['tp']+totals['fn']
        neg = totals['tn']+totals['fp']
        item = dict(seed=seed, ap=float(np.mean([r['ap'] for r in use])), **totals,
                    recall=totals['tp']/pos, fpr=totals['fp']/neg)
        for metric in ('dice_positive', 'dice_alt'):
            if metric in use[0]:
                item[metric] = sum(r[metric]*(r['tp']+r['fn']) for r in use)/pos
        per_seed.append(item)
    mean = {k:float(np.mean([r[k] for r in per_seed])) for k in per_seed[0] if k != 'seed'}
    return dict(mean=mean, by_seed=per_seed)


def summarize(folder, repeats):
    rows = json.loads((folder/'evaluation'/'rows.json').read_text())
    report = {}
    for key in ['ksdd','ksdd2']:
        items = [r for r in rows if r['dataset']==key]
        methods = {m:aggregate([r for r in items if r['method']==m])
                   for m in sorted({r['method'] for r in items})}
        ci = paired(folder, key, repeats)
        ci['difference'] = methods['contrast']['mean']['ap']-methods['gray']['mean']['ap']
        audit = json.loads((folder/(key+'-audit.json')).read_text())
        report[key] = dict(methods=methods, paired_ap=ci, audit=audit)
    return dict(results=report, folds=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--repeats', type=int, default=2000)
    parser.add_argument('--out', type=Path, default=Path('results.json'))
    args = parser.parse_args()
    summary = summarize(args.folder, args.repeats)
    for k, v in summary['results'].items():
        print(k, v['paired_ap'])
        for name, entry in v['methods'].items():
            print(name, {m:round(val,4) for m,val in entry['mean'].items()})
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf8')
