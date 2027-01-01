"""Matched range error, explicit missingness and log-clustered paired uncertainty."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
from acquire import MODEL_SHA

METHODS = ('camera','whole','central','yaw')


def measure(rows, method):
    if not rows:
        return None
    err = np.array([p[method]-p['truth'] for p in rows])
    if not np.isfinite(err).all():
        raise ValueError('Nonfinite range')
    return dict(mae_m=float(np.abs(err).mean()), median_ae_m=float(np.median(np.abs(err))),
                rmse_m=float(np.sqrt((err*err).mean())), bias_m=float(err.mean()),
                within_2m=float(np.mean(np.abs(err)<=2)), max_error_m=float(np.abs(err).max()))


def rows_for(frames):
    return [det for f in frames for det in f['predictions'] if 'match' in det]


def report(frames):
    matched = rows_for(frames)
    gt = sum(len(f['labels']) for f in frames)
    n = sum(len(f['predictions']) for f in frames)
    used = [r for r in matched if r['n_center']>=3]
    limited = [r for r in matched if r['n_center']<3]
    if any(r['camera']!=r['central'] for r in limited):
        raise ValueError('Expected monocular fallback')
    for f in frames:
        pairs = [p['match'] for p in f['predictions'] if 'match' in p]
        if len(set(pairs))!=len(pairs) or not set(pairs).issubset(range(len(f['labels']))):
            raise ValueError('Invalid one-to-one result')
    coverage = len(used)/len(matched) if matched else None
    stats = dict(frames=len(frames), detections=n, reference=gt, matched=len(matched),
                 unmatched_detections=n-len(matched), missed_labels=gt-len(matched),
                 used_points=len(used), low_point_fallback=len(limited),
                 whole_fallback=sum(p['n_full']<3 for p in matched),
                 yaw_fallback=sum(p['n_shifted']<3 for p in matched),coverage=coverage,
                 no_inliers=sum(p['inliers']==0 for p in used),
                 minority_inliers=sum(p['inliers']*2<p['n_center'] for p in used))
    stats['methods'] = {k:measure(matched,k) for k in METHODS}
    return stats


def interval(logs,repeats=2000):
    # Sample entire recording units, then take an object-weighted mean inside each draw.
    blocks = []
    for item in logs:
        rows = rows_for(item['frames'])
        saving = sum(abs(p['camera']-p['truth'])-abs(p['central']-p['truth']) for p in rows)
        blocks.append((len(rows),saving))
    a = np.asarray(blocks,dtype=float)
    if len(blocks)<2 or not a[:,0].sum():
        return None
    rng = np.random.default_rng(3809)
    weights = rng.integers(0,len(blocks),(repeats,len(blocks)))
    samples = a[weights].sum(axis=1)
    valid = samples[:,0]>0
    values = samples[valid,1]/samples[valid,0]
    return dict(method='camera minus central MAE, m',logs=len(blocks),
                logs_with_matches=int((a[:,0]>0).sum()),positive_logs=int((a[:,1]>0).sum()),
                observed=float(a[:,1].sum()/a[:,0].sum()),replicates=repeats,
                usable=int(valid.sum()),percentile_95=np.percentile(values,[2.5,97.5]).tolist())


def summarize(d):
    frames = [f for obj in d['logs'].values() for f in obj['frames']]
    rows = rows_for(frames)
    used = [p for p in rows if p['n_center']>=3]
    times = [abs(x['dt_ms']) for x in frames]
    if not times or max(times)>26:
        raise ValueError('Check timing of synchronized frames')
    strata = {}
    for name,col in [('at_least_3_points',used),
                     ('below_20m',[p for p in rows if p['truth']<20]),
                     ('20_to_under_40m',[p for p in rows if 20<=p['truth']<40]),
                     ('40m_and_above',[p for p in rows if 40<=p['truth']])]:
        strata[name] = dict(n=len(col),methods={k:measure(col,k) for k in METHODS})
    return dict(versions={k:d[k] for k in ('opencv','numpy','onnxruntime')},
                partition=d['partition'],manifest_sha256=d['manifest_sha256'],model_sha256=d['model_sha256'],
                attempted=sum(x['attempts'] for x in d['logs'].values()),logs=len(d['logs']),
                median_abs_time_gap_ms=float(np.median(times)),max_abs_time_gap_ms=max(times),
                overall=report(frames),paired=interval(list(d['logs'].values())),
                by_log=[dict(log=i+1,**report(x['frames'])) for i,x in enumerate(d['logs'].values())],
                diagnostics=strata)


def read(split,folder):
    manifest = Path(split+'-manifest.json')
    d = json.loads((folder/(split+'-predictions.json')).read_text('utf8'))
    canonical = sha256(manifest.read_text('utf8').encode()).hexdigest()
    if (d['split']!=split or d['manifest_sha256'] not in (canonical,sha256(manifest.read_bytes()).hexdigest())
            or d['model_sha256']!=MODEL_SHA):
        raise ValueError('Stale evaluation files')
    d['manifest_sha256'] = canonical
    spec = json.loads(manifest.read_text('utf8'))
    if spec['partition']!=d['partition'] or list(spec['logs'])!=list(d['logs']):
        raise ValueError('Unexpected data split or log order')
    for log,info in spec['logs'].items():
        observed = d['logs'][log]
        if (observed['attempts']!=len(info['frames']) or
                [(f['lidar'],f['camera']) for f in info['frames'] if f['ok']] !=
                [(f['lidar'],f['camera']) for f in observed['frames']]):
            raise ValueError('Missing, repeated or swapped observations')
    return d


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['pilot','val'])
    p.add_argument('--folder',type=Path,default=Path('local'))
    args = p.parse_args()
    sums = summarize(read(args.split,args.folder))
    out = Path('results.json') if args.split=='val' else args.folder/'pilot-results.json'
    out.write_text(json.dumps(sums,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(sums['overall'],indent=2))
    print(sums['paired'])
