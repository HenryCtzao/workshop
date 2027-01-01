"""Threshold and metric definitions shared by training, offline evaluation and replay."""
import numpy as np
from sklearn.metrics import average_precision_score


def operating_point(scores, labels, costs=(5, 1)):
    """Use tied scores as an indivisible block. The comparison at inference is >=."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if not scores.size or scores.ndim != 1 or scores.shape != labels.shape:
        raise ValueError('Expected equal nonempty vectors')
    if not np.isfinite(scores).all() or set(np.unique(labels)) != {0, 1}:
        raise ValueError('Need finite scores and both binary classes')
    labels = labels.astype(bool)
    cutoffs = np.r_[np.unique(scores), np.nextafter(float(scores.max()), np.inf)]
    above = scores[:, None] >= cutoffs
    missed = (~above & labels[:, None]).sum(0)
    false = (above & ~labels[:, None]).sum(0)
    cost = costs[0]*missed + costs[1]*false
    best = np.lexsort((-cutoffs, missed, cost))[0]
    return float(cutoffs[best])


def scores_from_grid(grid):
    flat = grid.reshape(len(grid), -1)
    return np.partition(flat, -24, axis=1)[:, -24:].mean(axis=1)


def dice_by_image(pred, masks):
    pred, masks = np.asarray(pred, bool), np.asarray(masks, bool)
    if pred.shape != masks.shape:
        raise ValueError('Map shape mismatch')
    match = 2*(pred & masks).sum((1, 2))
    area = pred.sum((1, 2)) + masks.sum((1, 2))
    return np.divide(match, area, out=np.ones(len(area)), where=area > 0)


def summarize(scores, target, cutoff, dice):
    labels = np.asarray(target, bool)
    pred = np.asarray(scores, dtype=float) >= float(cutoff)
    tp = int(np.sum(pred & labels))
    fn = int(np.sum(~pred & labels))
    fp = int(np.sum(pred & ~labels))
    tn = int(np.sum(~pred & ~labels))
    return dict(n=len(labels), tp=tp, fn=fn, fp=fp, tn=tn,
                ap=float(average_precision_score(labels, scores)),
                recall=tp/max(1, tp+fn), precision=tp/max(1, tp+fp),
                fpr=fp/max(1, fp+tn), cost=5*fn+fp,
                dice_positive=float(np.mean(np.asarray(dice)[labels])))
