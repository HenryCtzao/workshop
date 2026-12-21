"""Audit frame leakage with a small, fixed HOG + nearest-neighbor baseline."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

SHA = 'd32ac4b5fa9a1cbd1994768413902e8193599d9434cf0a8eb9cfd00a6d3a290c'


def read_data(path):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA:
            raise ValueError('Expected the original GTSRB training archive; check README')
    hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
    tracks = defaultdict(list)
    features, labels = [], []
    with zipfile.ZipFile(path) as archive:
        for fn in sorted(archive.namelist()):
            if fn.endswith('.ppm'):
                tracks[fn.rsplit('_', 1)[0]].append(fn)
        assert len(tracks) == 1307 and sum(map(len, tracks.values())) == 39209
        for key, files in tracks.items():
            # Each key includes the class folder. One track has only 29 frames.
            labels.append(int(key.split('/')[-2]))
            for pos in np.linspace(0, len(files)-1, 5).round().astype(int):
                raw = np.frombuffer(archive.read(files[pos]), dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
                small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
                features.append(hog.compute(small).ravel())
    return np.array(features, np.float32), np.repeat(labels, 5)


def split(labels, seed, grouped):
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        n = max(1, round(len(ids)/5 * .2))
        if grouped:
            tracks = rng.choice(np.unique(ids//5), n, replace=False)
            chosen.extend((tracks[:, None]*5 + np.arange(5)).ravel())
        else:
            chosen.extend(rng.choice(ids, n*5, replace=False))
    valid = np.sort(chosen)
    train = np.setdiff1d(np.arange(len(labels)), valid)
    assert not np.intersect1d(valid, train).size
    return train, valid


def measure(features, labels, train, valid):
    # Squared L2 distances in bounded chunks. Ties favor the first training frame.
    base = features[train]
    norm = (base*base).sum(axis=1)
    pred = []
    for i in range(0, len(valid), 128):
        x = features[valid[i:i+128]]
        closest = (norm[None, :] - 2*(x @ base.T)).argmin(axis=1)
        pred.extend(labels[train[closest]])
    cm = np.zeros((43, 43), np.int64)
    np.add.at(cm, (labels[valid], pred), 1)
    overlap = np.intersect1d(train//5, valid//5).size
    return dict(n_train=len(train), n_valid=len(valid), shared_tracks=overlap,
                accuracy=round(float(cm.trace()/cm.sum()), 5),
                macro_f1=round(float(np.mean(2*cm.diagonal()/(cm.sum(1)+cm.sum(0)))), 5))


def run(path):
    cv2.setNumThreads(1)
    features, labels = read_data(path)
    results = []
    for seed in (42, 43, 44):
        sizes = []
        for grouped in (False, True):
            train, valid = split(labels, seed, grouped)
            sizes.append(np.bincount(labels[valid], minlength=43))
            row = measure(features, labels, train, valid)
            if grouped:
                assert row['shared_tracks'] == 0
            results.append(dict(seed=seed, split='track' if grouped else 'frame', **row))
        assert np.array_equal(*sizes)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path)
    run(parser.parse_args().zip)

