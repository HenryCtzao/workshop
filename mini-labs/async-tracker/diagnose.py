"""Exploratory analysis only: repair one synthetic observation after reviewing the primary study."""
from pathlib import Path
import json

from study import BASE, BINARY, TICKS, dist, estimate, example, feed, metrics


def inspect_one(summary,binary=BINARY):
    worst=summary['scenarios']['blackout']['lidar']
    mode,seed=worst['worst_motion'],worst['worst_seed']
    init,packets,truth=feed(mode,seed,'blackout')
    _,plain,_=feed(mode,seed,'delay')
    damaged=[p for p in packets if p.sensor=='L' and p.spike]
    if len(damaged)!=1:
        raise ValueError('Expected a single corrupt laser measurement in the selected episode')
    bad=damaged[0]
    replacement=next(p for p in plain if p.sensor=='L' and p.capture==bad.capture)
    if replacement.arrival!=bad.arrival:
        raise ValueError('Delivery time must not change')
    fixed=[replacement if p==bad else p for p in packets]
    before=(init,packets,truth)
    after=(init,fixed,truth)
    baseline,corrected=estimate(binary,[before,after])
    if sum(a!=b for a,b in zip(packets,fixed,strict=True))!=1:
        raise ValueError('Exactly one reading should change')
    for k in baseline[0]:
        if any(x!=y for t,x,y in zip(TICKS,baseline[0][k],corrected[0][k],strict=True)
               if t<bad.arrival):
            raise ValueError('Non-causal result')
    def details(inputs,run):
        states,counters=run
        rmse={k:metrics(states[k],truth)['position_rmse_m'] for k in ('lidar','replay')}
        logs=[]
        for t in [bad.arrival-1,bad.arrival,TICKS[-1]]:
            eligible=[p for p in inputs[1] if p.arrival<=t]
            (pred,ct),=estimate(binary,[(init,eligible,truth)],[t])
            logs.append(dict(t_ms=t,error_m=dist(pred['lidar'][0][:2],truth(t)[:2]),
                             processed=ct['lidar']['processed'],rejected=ct['lidar']['rejected']))
        return dict(rmse_m=rmse,laser_rejections=counters['lidar']['rejected'],laser_prefixes=logs)
    out=dict(scope='Post hoc. Worst laser-only trajectory in blackout. One changed measurement.',
             motion=mode,seed=seed,capture_ms=bad.capture,arrival_ms=bad.arrival,
             error_injected_m=[a-b for a,b in zip(bad.readings,replacement.readings)],
             original=details(before,baseline),repaired=details(after,corrected))
    if abs(worst['worst_rmse_m']-out['original']['rmse_m']['lidar'])>1e-8:
        raise ValueError('Wrong baseline')
    return out,example(mode,seed,'blackout',before,baseline[0])


if __name__=='__main__':
    summary=json.loads((BASE/'results.json').read_text('utf8'))
    result,_=inspect_one(summary)
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(result)
