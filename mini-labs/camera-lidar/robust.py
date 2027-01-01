"""Frozen confirmation candidate, based only on predicted boxes and unlabelled depths."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np


def filter_depths(depths, prior):
    values = np.array(depths,dtype=float)
    if (values.ndim!=1 or not np.isfinite(values).all() or (values<=0).any()
            or not np.isfinite(prior) or prior<=0):
        raise ValueError('Expected positive finite depth estimates')
    within = (values>=.70*prior) & (values<=1.40*prior)
    keep = np.flatnonzero(within)
    keep = keep[np.argsort(values[keep],kind='stable')]
    options = [g for g in np.split(keep,np.flatnonzero(np.diff(values[keep])>.80)+1)
               if len(g)>=3]
    chosen = min(options, key=lambda g:(-len(g),abs(np.median(values[g])-prior),
                                        values[g[0]])) if options else np.empty(0,dtype=int)
    estimates = dict(gated=float(np.quantile(values[keep],.25)) if len(keep)>=3 else float(prior),
                     grouped=float(np.quantile(values[chosen],.25)) if len(chosen) else float(prior),
                     n_gated=len(keep), n_grouped=len(chosen))
    return estimates,chosen


def revise(predictions,cloud):
    from fusion import points_in
    return [dict(**p,**filter_depths(cloud[points_in(cloud,p['box'],.60),2],p['camera'])[0])
            for p in predictions]


def paired(logs, method, repeats=2000):
    """Preserve all observations of the same drive in each resampling draw."""
    counts = np.array([len(ps) for ps in logs])
    diff = np.array([sum(abs(p[method]-p['truth'])-abs(p['grouped']-p['truth'])
                         for p in ps) for ps in logs])
    if counts.sum()==0:
        raise ValueError('No matched detections')
    sample = np.random.default_rng(3809).integers(0,len(logs),(repeats,len(logs)))
    n = counts[sample].sum(axis=1)
    delta = diff[sample].sum(axis=1)
    m = delta[n>0]/n[n>0]
    return dict(reference=method, comparison='reference minus grouped MAE',
                delta_m=float(diff.sum()/counts.sum()), logs_won=int((diff>0).sum()),
                n_with_matches=int((counts>0).sum()), valid_draws=len(m),
                percentile_95_m=np.percentile(m,[2.5,97.5]).tolist())


def compare(data):
    from evaluate import measure, rows_for, summarize
    if data['split']!='confirm':
        raise ValueError('Requires the independent log selection')
    clusters = [rows_for(log['frames']) for log in data['logs'].values()]
    rows = [p for log in clusters for p in log]
    if any(p['n_grouped']<3 and p['grouped']!=p['camera'] for p in rows):
        raise ValueError('Missing fallback')
    methods = ['camera','whole','central','gated','grouped']
    def stats(pred):
        if not pred:
            return {}
        out = {}
        for k in methods:
            err = np.array([abs(p[k]-p['truth']) for p in pred])
            out[k] = dict(**measure(pred,k),p95_m=float(np.percentile(err,95)),
                          over_5m=int((err>5).sum()),over_10m=int((err>10).sum()))
        return out
    results = summarize(data)
    results.pop('paired')
    all_methods = stats(rows)
    results['comparison'] = all_methods
    for log,cr in zip(results['by_log'],clusters,strict=True):
        if cr:
            log.update(gated_mae_m=measure(cr,'gated')['mae_m'],
                       grouped_mae_m=measure(cr,'grouped')['mae_m'])
    results['gated_fallback'] = sum(p['n_gated']<3 for p in rows)
    results['grouped_fallback'] = sum(p['n_grouped']<3 for p in rows)
    results['contrasts'] = {k:paired(clusters,k) for k in methods[:-1]}
    interval = results['contrasts']['whole']['percentile_95_m']
    results['checks'] = dict(positive_lower_bound=interval[0]>0,
                             large_errors_not_increased=all_methods['grouped']['over_5m']
                             <=all_methods['whole']['over_5m'])
    results['replacement_supported'] = all(results['checks'].values())
    return results


if __name__=='__main__':
    from evaluate import read
    p = ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=Path('local'))
    p.add_argument('--output',type=Path,default=Path('confirmation.json'))
    args = p.parse_args()
    result = compare(read('confirm',args.folder))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(result['overall']['matched'],result['grouped_fallback'])
    for name,row in result['comparison'].items():
        print(name,'MAE',round(row['mae_m'],3),'RMSE',round(row['rmse_m'],3),'>5m',row['over_5m'])
    print(result['contrasts']['whole'])
    print(result['checks'])
