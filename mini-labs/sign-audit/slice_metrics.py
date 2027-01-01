"""Exploratory aggregates from the same frozen logits, never per-example outputs."""
import numpy as np
from calibration import stable_logits


def histogram(logits,y,t):
    # Each bin stores [count, number correct, sum of confidence] for exact pooling.
    lp=stable_logits(logits,t)
    conf=np.exp(lp.max(1))
    correct=lp.argmax(1)==y
    bins=np.minimum(14,(conf*15).astype(int))
    return [[int((bins==i).sum()),int(correct[bins==i].sum()),float(conf[bins==i].sum())]
            for i in range(15)]


def slices(clean,blur,y,t):
    good=clean.argmax(1)==y
    fuzzy=blur.argmax(1)==y
    totals=lambda ok:np.bincount(y[ok],minlength=43).tolist()
    return dict(support=np.bincount(y,minlength=43).tolist(),clean=totals(good),blur=totals(fuzzy),
                lost=totals(good&~fuzzy),recovered=totals(~good&fuzzy),
                bins={key:histogram(z,y,temp) for key,z,temp in (
                    ('test',clean,1.),('blur',blur,1.),('scaled',clean,t),('scaled_blur',blur,t))})
