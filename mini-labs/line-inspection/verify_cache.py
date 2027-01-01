"""Recompute aggregate metrics from private masks and export a filename-free report."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from data import partitions
from summary import summarize, SEEDS


def require(check, message):
    if not check:
        raise ValueError(message)


def ap(y, scores):
    """Tie-aware integral over recall increments, independent of sklearn and summary.py."""
    require(len(y) == len(scores) and sum(y) and np.isfinite(scores).all(), 'Undefined ranking')
    blocks = {}
    for t, s in zip(y, scores):
        count, pos = blocks.get(s, (0, 0))
        blocks[s] = count+1, pos+int(t)
    n = hits = 0
    area = 0.
    for score in sorted(blocks, reverse=True):
        size, positive = blocks[score]
        n += size
        hits += positive
        area += positive*hits/n
    return area/hits


def dice(a, b):
    size = np.count_nonzero(a)+np.count_nonzero(b)
    return 2*np.count_nonzero(a & b)/size if size else 1.


def paired_changes(y, first, second):
    require(y.shape == first.shape == second.shape and y.ndim == 1, 'Unpaired decisions')
    return dict(rescued=int((y & ~first & second).sum()), new_miss=int((y & first & ~second).sum()),
                avoided_fp=int((~y & first & ~second).sum()), new_fp=int((~y & ~first & second).sum()))


def redact(audit):
    pairs = audit.pop('duplicate_pairs')
    values = [r['mask_iou'] for r in pairs if r['foreground_union']]
    require(all(r['identical_source_bytes'] for r in pairs), 'Bad duplicate pair')
    audit['duplicates'] = dict(pairs=len(pairs), cross_fold=sum(
        r['kept_fold'] != r['excluded_fold'] for r in pairs), nonempty=len(values),
        min_iou=min(values, default=None), max_iou=max(values, default=None))


def training(folder, stem, row, split):
    run = folder/'runs'/stem
    info = json.loads((run/'training.json').read_text(encoding='utf8'))
    require(all(info[k] == row[k] for k in ['dataset','fold','seed','method']), 'Bad run')
    require((len(split[0]),len(split[1])) == (info['fit_n'],info['valid_n']), 'Fit size')
    trace = info['history']
    fields = ('epoch', 'loss', 'val_ap', 'val_bce')
    values = [[r[k] for k in fields] for r in trace]
    expected = 30 if row['dataset'] == 'ksdd' else 15
    require([r[0] for r in values] == list(range(1,expected+1)) and
            np.isfinite(values).all(), 'Training history')
    best = max(trace, key=lambda t:(t['val_ap'], -t['val_bce']))
    require(row['threshold'] == info['cutoff'] and info['best_epoch'] == best['epoch'] ==
            row['epoch'] and row['validation_ap'] == best['val_ap'], 'Checkpoint selection')
    with (run/'best.pt').open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(n_train=info['fit_n'], n_val=info['valid_n'], best_epoch=best['epoch'],
                config=info['config_hash'], torch=info['torch'], snapshot_sha256=digest,
                history=values)


def check_row(row, z, grid, ix, alternatives):
    truth = grid['y'][ix].any((1,2))
    scores = z['scores'].astype(float)
    mask_bytes, cached_dice = z['masks'], z['dice']
    shape = grid['y'].shape[1:]
    require(np.array_equal(z['index'], ix) and np.array_equal(z['truth'], truth)
            and np.array_equal(grid['group'][ix], z['group']), 'Wrong observations')
    require(float(z['cutoff']) == row['threshold'] and
            float(z['pixel_cutoff']) == row['pixel_threshold'], 'Cutoff mismatch')
    require(mask_bytes.shape == (len(ix), int(np.prod(shape))//8), 'Bad masks')
    pred = scores >= row['threshold']
    tp, fp = int(sum(pred & truth)), int(sum(pred & ~truth))
    fn, tn = int(sum(~pred & truth)), int(sum(~pred & ~truth))
    metrics = dict(tp=tp, fn=fn, fp=fp, tn=tn, cost=5*fn+fp, n=len(ix),
                   ap=ap(truth, scores), recall=tp/(tp+fn), fpr=fp/(fp+tn),
                   precision=tp/max(1,tp+fp))
    regular, alt = [], []
    for j, i in enumerate(ix):
        mask = np.unpackbits(mask_bytes[j]).reshape(shape).astype(bool)
        label = grid['y'][i].astype(bool)
        value = dice(mask, label)
        require(cached_dice[j] == value, 'Cached Dice mismatch')
        if truth[j]:
            regular.append(value)
            alt.append(dice(mask, alternatives.get(grid['name'][i], label)))
    metrics.update(dice_positive=np.mean(regular))
    if alternatives:
        metrics.update(dice_alt=np.mean(alt))
    for k, value in metrics.items():
        require(abs(row[k]-value) < 1e-12, 'Mismatch in '+k)
    return pred


def audit_cache(folder, report):
    runs, changes, seen = {}, {}, set()
    for key in ('ksdd','ksdd2'):
        item = report['results'][key]
        redact(item['audit'])
        alternatives = {}
        if key == 'ksdd':
            with np.load(folder/'alternate.npz', allow_pickle=False) as z:
                alternatives = dict(zip(z['names'],z['masks'].astype(bool), strict=True))
            require(len(alternatives) == 2, 'Missing sensitivity labels')
        with np.load(folder/(key+'-grid.npz'), allow_pickle=False) as z:
            grid = {k:z[k] for k in ('name','y','group','fold')}
        paired = {seed:Counter() for seed in SEEDS}
        for fold in range(3 if key == 'ksdd' else 1):
            split = partitions(grid, key, fold)
            require(not set(grid['name'][split[1]]).intersection(alternatives), 'Ambiguous validation')
            ix = split[2]
            truth = grid['y'][ix].any((1,2))
            outputs = {}
            for row in report['folds']:
                if row['dataset'] != key or row['fold'] != fold:
                    continue
                method, seed = row['method'], row['seed']
                stem = f'{key}-{fold}-{method}-{seed}'
                require(stem not in seen, 'Repeated evaluation')
                seen.add(stem)
                with np.load(folder/'evaluation'/(stem+'.npz'), allow_pickle=False) as z:
                    outputs[method, seed] = check_row(row, z, grid, ix, alternatives)
                if method in ('gray','contrast'):
                    runs[stem] = training(folder, stem, row, split)
            for seed in SEEDS:
                paired[seed].update(paired_changes(truth,outputs['gray',seed],outputs['contrast',seed]))
        changes[key] = {str(k):dict(v) for k,v in paired.items()}
        del grid
    require(len(seen) == len(report['folds']) == 29 and len(runs) == 24, 'Incomplete analysis')
    return changes, dict(history_columns=['epoch','loss','validation_ap','validation_bce'], runs=runs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--out', type=Path, default=Path('.'))
    args = p.parse_args()
    report = summarize(args.folder, 2000)
    changes, logs = audit_cache(args.folder, report)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, value in [('training',logs), ('paired-review',changes), ('results',report)]:
        text = json.dumps(value, indent=None if name == 'training' else 2, allow_nan=False)
        (args.out/(name+'.json')).write_text(text+'\n', encoding='utf8')
    print('Verified',len(report['folds']),'evaluations;',len(logs['runs']),'training traces')
    print(changes)


if __name__ == '__main__':
    main()
