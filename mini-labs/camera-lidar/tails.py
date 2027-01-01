"""Paired failure analysis using saved predictions. No sensor files or ML stack needed."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json


def require(condition, text):
    if not condition:
        raise ValueError(text)


def load(path):
    return json.loads(path.read_text('utf8'))


def ae(p,k):
    return abs(p[k]-p['truth'])


def summarize_pairs(records, ref='whole', candidate='grouped'):
    counts={x:0 for x in ['neither','both','new','recovered']}
    by_range={key:dict(n=0,new=0,recovered=0,both=0,neither=0) for key in ['near','mid','far']}
    extra=dict(too_near=0,too_far=0,fallback=0,prior_over_5m=0,minority_inliers=0)
    for p in records:
        a,b=ae(p,ref)>5,ae(p,candidate)>5
        key='both' if a and b else 'recovered' if a else 'new' if b else 'neither'
        counts[key]+=1
        subset=by_range['near' if p['truth']<20 else 'mid' if p['truth']<40 else 'far']
        subset['n']+=1
        subset[key]+=1
        if key=='new':
            extra['too_near' if p[candidate]<p['truth'] else 'too_far']+=1
            extra['fallback']+=int(p['n_grouped']<3)
            extra['prior_over_5m']+=int(ae(p,'camera')>5)
            extra['minority_inliers']+=int(p['n_center']>=3 and 2*p['inliers']<p['n_center'])
    return dict(comparison=[ref,candidate],over_5m=counts,by_truth_depth=by_range,
                new_errors=extra)


def check_older(manifest, data, score):
    digest=sha256(manifest.read_text('utf8').encode()).hexdigest()
    require(data['manifest_sha256'] in [digest,sha256(manifest.read_bytes()).hexdigest()]
            and score['manifest_sha256']==digest,'Wrong manifest')
    require(score['model_sha256']==data['model_sha256'],'Wrong model')
    entries=load(manifest)['logs']
    require(list(entries)==list(data['logs']),'Missing or repeated log')
    rows=[]
    for key,spec in entries.items():
        pair=[(v['lidar'],v['camera']) for v in spec['frames'] if v['ok']]
        obs=data['logs'][key]['frames']
        require(pair==[(v['lidar'],v['camera']) for v in obs],'Missing or repeated timestamp')
        for frame in obs:
            used=set()
            for p in frame['predictions']:
                if 'match' not in p:
                    continue
                j=p['match']
                require(0<=j<len(frame['labels']) and j not in used,'Invalid target association')
                require(p['truth']==frame['labels'][j]['depth'],'Incorrect reference')
                used.add(j)
                rows.append(p)
    require(len(rows)==score['overall']['matched'],'Inconsistent matched count')
    return rows


def audit(folder):
    first=load(folder/'val-predictions.json')
    second=load(folder/'confirm-predictions.json')
    require(set(first['logs']).isdisjoint(second['logs']),'Shared log')
    require(first['model_sha256']==second['model_sha256'],'Detector changed')
    rows=check_older(Path('val-manifest.json'),first,load(Path('results.json')))
    score=load(Path('confirmation.json'))
    follow=check_older(Path('confirm-manifest.json'),second,score)
    big={k:sum(ae(p,k)>5 for p in rows) for k in ['camera','whole','central','yaw']}
    result=summarize_pairs(follow)
    n=result['over_5m']
    for k,d in score['comparison'].items():
        require(sum(ae(p,k)>5 for p in follow)==d['over_5m'],'Wrong severe count')
        require(abs(sum(ae(p,k) for p in follow)/len(follow)-d['mae_m'])<1e-9,'Wrong MAE')
    require((n['new']<=n['recovered'])==score['checks']['large_errors_not_increased'],
            'Inconsistent replacement decision')
    return dict(discovery_over_5m=big,confirmation=result,
                strata_m='near <20; mid [20,40); far >=40',
                diagnostic='Post hoc on matched detections only. Counts for new errors may overlap.')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=Path('local'))
    parser.add_argument('--output',type=Path,default=Path('tails.json'))
    args=parser.parse_args()
    result=audit(args.folder)
    out=json.dumps(result,indent=2,allow_nan=False)+'\n'
    args.output.write_text(out,encoding='utf8')
    print(out)
