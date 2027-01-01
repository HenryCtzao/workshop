"""Read the two public research archives without extracting paths or executing pickles."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
from pathlib import Path
import json
import re
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np

SIZE = (144, 384)  # width, height for cv2
ARCHIVE = {
    'ksdd': ('KolektorSDD.zip', '65dc621693418585de9c4467d1340ea7958a6181816f0dc2883a1e8b61f9d4dc'),
    'ksdd-splits': ('KolektorSDD-training-splits.zip', '8ec637bf01be6d97254d9885abea9e5f32eda0387ebc356be24ab6bc0c3b0db2'),
    'ksdd2': ('KolektorSDD2.zip', 'edcdb486809b24f1d17b785e30c52fafc5999554dd5fe18ddf77b61ceb6f36a8')
}
BASE = 'https://data.vicos.si/datasets/KSDD/'


def check_file(dest, expected):
    with dest.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected archive checksum: {dest.name}')


def archive(folder, key, download=False):
    name, checksum = ARCHIVE[key]
    path = folder / (key+'.zip')
    if not path.exists() and (folder / name).exists():
        path = folder / name
    if not path.exists() and download:
        temp = path.with_suffix('.download')
        with urlopen(BASE+name, timeout=120) as source, temp.open('xb') as sink:
            while block := source.read(1024*512):
                sink.write(block)
        check_file(temp, checksum)
        temp.rename(path)
    check_file(path, checksum)
    return ZipFile(path)


def official_groups(folder, download=False):
    with archive(folder, 'ksdd-splits', download) as z:
        # In this pinned text archive all six lists contain literal part names.
        chunks = z.read('split.pyb').decode('ascii').split('a(lp')[:6]
    groups = [set(re.findall(r"kos[0-9]{2}", chunk)) for chunk in chunks]
    all_parts = {f'kos{i:02}' for i in range(1, 51)}
    if (len(groups) != 6 or set.union(*groups[3:]) != all_parts
            or sum(map(len, groups[3:])) != 50
            or any(groups[i] != all_parts - groups[i+3] for i in range(3))):
        raise ValueError('Unrecognized official fold layout')
    return {part: i for i, group in enumerate(groups[3:]) for part in group}


def read_frame(z, name, label):
    def decode(key):
        out = cv2.imdecode(np.frombuffer(z.read(key), np.uint8), cv2.IMREAD_GRAYSCALE)
        if out is None:
            raise ValueError(f'Cannot read {key}')
        return out
    frame, mask = decode(name), decode(label)
    if frame.shape != mask.shape:
        raise ValueError(f'Image/label mismatch for {name}')
    before = mask.any()
    frame = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
    # Keep thin defects. Report all pixel metrics on this evaluation grid only.
    soft = cv2.resize((mask > 0).astype('f4'), SIZE, interpolation=cv2.INTER_AREA)
    target = (soft >= .05).astype('u1')
    if before != target.any():
        raise ValueError(f'Lost a defect when resizing {name}')
    return frame, target


def prepare(folder, key, download=False):
    folder.mkdir(parents=True, exist_ok=True)
    fold_by_part = official_groups(folder, download) if key == 'ksdd' else {}
    with archive(folder, key, download) as z:
        if key == 'ksdd':
            names = sorted(n for n in z.namelist() if n.endswith('.jpg'))
        else:
            names = sorted(n for n in z.namelist() if re.fullmatch(r'(train|test)/[0-9]+\.png', n))
            for suffix in ('', '_GT'):
                original = 'train/10301'+suffix
                if z.read(original+'.png') != z.read(original+' (copy).png'):
                    raise ValueError('Unexpected contents of 10301 copy')
        x = np.empty((len(names), SIZE[1], SIZE[0]), dtype=np.uint8)
        y = np.empty_like(x)
        groups, folds, seen = [], [], {}
        duplicates, keep = [], []
        for i, n in enumerate(names):
            if key == 'ksdd':
                label = n[:-4]+'_label.bmp'
                group = n.split('/')[0]
                fold = fold_by_part[group]
            else:
                label = n[:-4]+'_GT.png'
                group = n.split('/')[1][:-4]
                fold = int(n.startswith('test/'))
            x[i], y[i] = read_frame(z, n, label)
            signature = sha256(x[i].tobytes()).hexdigest()
            if signature in seen:
                j = seen[signature]
                if z.read(n) != z.read(names[j]):
                    raise ValueError('Distinct files with identical model inputs require review')
                if key != 'ksdd':
                    raise ValueError(f'Unexpected KSDD2 duplicate: {n}')
                first, second = y[j].astype(bool), y[i].astype(bool)
                if first.any() != second.any():
                    raise ValueError('Conflicting presence labels')
                union = (first | second).sum()
                duplicates.append(dict(kept=names[j], excluded=n, kept_fold=folds[j],
                                       excluded_fold=fold, identical_source_bytes=True,
                                       foreground_union=int(union),
                                       mask_iou=float((first & second).sum()/union) if union else None))
            else:
                seen[signature] = i
                keep.append(i)
            folds.append(fold)
            groups.append(group)
    folds = np.asarray(folds)
    labels = y.any(axis=(1, 2))
    counts = [[int((folds == i).sum()), int(labels[folds == i].sum())] for i in np.unique(folds)]
    expected = len(x) == 399 and int(labels.sum()) == 52 if key == 'ksdd' else counts == [[2331,246],[1004,110]]
    if not expected:
        raise ValueError(f'Dataset population changed: {counts}')
    info = dict(dataset=key, counts_before_dedup=counts, duplicate_pairs=duplicates,
                canonical_count=len(keep), positive_count=int(labels[keep].sum()),
                extra_copy_pairs=int(key == 'ksdd2'))
    print(key, counts, 'duplicates excluded:', len(duplicates))
    if key == 'ksdd' and (len(duplicates) != 16 or len(set(groups[i] for i in keep)) != 48):
        raise ValueError('Archive does not match the audited release')
    (folder/(key+'-audit.json')).write_text(json.dumps(info, indent=2), encoding='utf8')
    if len(keep) < len(names):
        # Leave the original zip intact. Store only the two alternative nonempty
        # masks for post-hoc annotation sensitivity, separate from training.
        other = {d['kept']: y[names.index(d['excluded'])] for d in duplicates if d['foreground_union']}
        np.savez(folder/'alternate.npz', names=list(other), masks=list(other.values()))
        x, y = x[keep], y[keep]
    np.savez(folder/(key+'-grid.npz'), x=x, y=y,
             name=np.asarray(names)[keep], group=np.asarray(groups)[keep], fold=folds[keep])


def read_grid(folder, key):
    with np.load(folder/(key+'-grid.npz'), allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def partitions(data, key, fold=0):
    """Validation is always carved out of the respective training partition."""
    groups = data['group']
    official = data['fold']
    if key == 'ksdd':
        test = official == fold
        rng = np.random.default_rng(300 + fold)
        available = np.unique(groups[~test])
        val = np.isin(groups, rng.choice(available, 7, replace=False))
    elif key == 'ksdd2' and fold == 0:
        # Hold out whole 20-image ID blocks. No physical item key is provided.
        test = official == 1
        val = ~test & ((groups.astype(int)//20) % 5 == 2)
    else:
        raise ValueError('Invalid dataset/fold')
    ids = [np.flatnonzero(v) for v in (~(test | val), val, test)]
    if not np.array_equal(np.sort(np.concatenate(ids)), np.arange(len(groups))):
        raise ValueError('Missing or repeated entries')
    for i, ix in enumerate(ids):
        if not len(ix) or any(np.intersect1d(groups[ix], groups[jx]).size for jx in ids[:i]):
            raise ValueError('Empty split or shared group')
    return ids


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--dataset', choices=['ksdd','ksdd2','all'], default='all')
    p.add_argument('--download', action='store_true', help='Download the research archives if absent')
    args = p.parse_args()
    cv2.setNumThreads(1)
    for name in (['ksdd','ksdd2'] if args.dataset == 'all' else [args.dataset]):
        prepare(args.folder, name, args.download)
        d = read_grid(args.folder, name)
        for f in range(3 if name == 'ksdd' else 1):
            print('fit/validation/test', [(len(ix),int(d['y'][ix].any((1,2)).sum()))
                                           for ix in partitions(d,name,f)])
        del d
