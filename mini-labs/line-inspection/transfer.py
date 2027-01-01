"""Post hoc failure analysis. The only fitting input here is the target validation split."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from metrics import operating_point
from data import partitions


def counts(y, alarm):
    y, alarm = np.asarray(y, bool), np.asarray(alarm, bool)
    if y.ndim != 1 or alarm.shape != y.shape or not y.size:
        raise ValueError('Bad prediction vector')
    tp = int(np.sum(y & alarm))
    fp = int(np.sum(~y & alarm))
    fn = int(y.sum())-tp
    return dict(n=len(y), tp=tp, fp=fp, fn=fn, tn=len(y)-tp-fp-fn, cost=5*fn+fp)


def evaluate(y, scores, old, new):
    scores, y = np.asarray(scores, float), np.asarray(y, bool)
    if scores.shape != y.shape or set(y) != {False, True} or not np.isfinite(scores).all():
        raise ValueError('Expected paired finite scores for both classes')
    before, after = scores >= old, scores >= new
    return dict(ap=float(average_precision_score(y, scores)), source=counts(y, before),
                adjusted=counts(y, after), never=counts(y, np.zeros_like(y)),
                always=counts(y, np.ones_like(y)), changed=int(sum(before != after)))


def calibrate(folder):
    import torch
    from benchmark import predict, load_checkpoint
    torch.set_num_threads(1)
    net, meta = load_checkpoint(folder/'runs'/'ksdd-0-contrast-17')
    if [meta[k] for k in ('dataset','fold','method','seed')] != ['ksdd',0,'contrast',17]:
        raise ValueError('Unexpected source checkpoint')
    with np.load(folder/'ksdd2-grid.npz', allow_pickle=False) as z:
        _, val, test = partitions(z, 'ksdd2', 0)
        frames = z['x'][val]
        y = z['y'][val].any((1,2))
    if (len(val), sum(y), len(test)) != (460, 61, 1004):
        raise ValueError('Unexpected split')
    scores = np.concatenate([predict(frames[j:j+8], net)[0] for j in range(0,len(y),8)]).astype(float)
    cutoff = operating_point(scores, y)
    plan = dict(source_cutoff=meta['cutoff'], adjusted_cutoff=cutoff,
                validation=evaluate(y, scores, meta['cutoff'], cutoff))
    (folder/'transfer-cutoff.json').write_text(json.dumps(plan, allow_nan=False), encoding='utf8')
    return plan, test


def review(folder):
    plan, test = calibrate(folder)
    with np.load(folder/'evaluation'/'ksdd2-0-transfer-17.npz', allow_pickle=False) as z:
        if not np.array_equal(z['index'], test) or float(z['cutoff']) != plan['source_cutoff']:
            raise ValueError('Test predictions do not match the protocol')
        result = evaluate(z['truth'], z['scores'], plan['source_cutoff'], plan['adjusted_cutoff'])
    return dict(status='exploratory_after_test_review', **plan, test=result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--out', type=Path, default=Path('transfer.json'))
    args = p.parse_args()
    result = json.dumps(review(args.folder), indent=2, allow_nan=False)
    args.out.write_text(result+'\n', encoding='utf8')
    print(result)
