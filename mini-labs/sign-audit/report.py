"""Check frozen aggregate arithmetic without loading models, images, or ML packages."""
from itertools import product
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev

HERE=Path(__file__).resolve().parent
MODES=('plain','se')
ARMS=('isolated','adjacent')
SEEDS=(42,43,44)


def read(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))


def require(test,message):
    if not test:
        raise ValueError(message)


def close(a,b):
    require(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10),f'Inconsistent metrics: {a} vs {b}')


def key(row):
    return row['seed'],row['method'],row['arm']


def verify(report,extras):
    names=['experiment.md','prepare.py','sign_train.py','calibration.py','audit.py']
    config=hashlib.sha256(b''.join((HERE/name).read_bytes().replace(b'\r\n',b'\n') for name in names))
    require(report['config']==config.hexdigest(),'Unexpected configuration')
    runs={key(r):r for r in report['runs']}
    slices={key(r):r for r in extras}
    require(len(extras)==len(report['runs'])==12 and set(runs)==set(slices)==set(product(SEEDS,MODES,ARMS)),'Incomplete comparison')
    n=12630
    for (_,method,arm),r in runs.items():
        h=slices[key(r)]
        require([r[k] for k in ('fit_n','calibration_n','probe_n')]==[27390 if r['seed']==44 else 27389,3990,1566],'Training counts')
        require(r['parameters']==(59191 if method=='plain' else 60054),'Parameter count')
        require((r['shared_tracks'],r['substituted_frames'])==((0,0) if arm=='isolated' else (261,1566)),'Leakage arm')
        require(.2<=r['temperature']<=5,'Temperature bound')
        require(h['support']==extras[0]['support'] and sum(h['support'])==n and min(h['support'])>0,'Class support')
        for k in ['support','clean','blur','lost','recovered']:
            require(len(h[k])==43 and all(isinstance(x,int) and x>=0 for x in h[k]),'Class counts')
        for i,total in enumerate(h['support']):
            clean,blur,lost,back=(h[k][i] for k in ('clean','blur','lost','recovered'))
            require(clean-lost==blur-back and lost<=clean and clean+back<=total,'Transition counts')
        for condition in ['test','blur','scaled','scaled_blur']:
            m,b=r[condition],h['bins'][condition]
            gold=sum(h['blur' if 'blur' in condition else 'clean'])
            require(len(b)==15 and sum(a for a,_,_ in b)==m['n']==n,'Bin total')
            require(sum(hit for _,hit,_ in b)==m['correct']==gold,'Correct count')
            close(m['accuracy'],gold/n)
            for i,(cnt,hit,mass) in enumerate(b):
                require(0<=hit<=cnt and cnt*i/15-1e-8<=mass<=cnt*(i+1)/15+1e-8,'Confidence totals')
            close(sum(abs(hit-mass) for _,hit,mass in b)/n,m['ece'])
            keep=round(n*m['coverage'])
            close(m['coverage'],keep/n)
            if keep:
                retained=round(keep*m['accuracy_kept'])
                close(m['accuracy_kept'],retained/keep)
                require(0<=gold-retained<=n-keep,'Selective counts')
            require(m['nll']>=0 and 0<=m['macro_f1']<=1,'Unphysical score')
        close(r['scaled']['macro_f1'],r['test']['macro_f1'])
        close(r['scaled_blur']['macro_f1'],r['blur']['macro_f1'])
        require(r['probe']['n']==1566,'Probe size')
        close(r['probe']['accuracy'],r['probe']['correct']/1566)
    summary=report['summary']
    require(len(summary)==4 and {(a['method'],a['arm']) for a in summary}==set(product(MODES,ARMS)),'Summary groups')
    for a in summary:
        group=[runs[seed,a['method'],a['arm']] for seed in SEEDS]
        for condition,cols in a['metrics'].items():
            for metric,s in cols.items():
                v=[r[condition][metric] for r in group]
                close(fmean(v),s['mean'])
                close(stdev(v),s['sd'])
    diffs=report['probe_differences']
    require(len(diffs)==6 and {(d['seed'],d['method']) for d in diffs}==set(product(SEEDS,MODES)),'Paired contrast count')
    for d in diffs:
        left,right=[runs[d['seed'],d['method'],a] for a in ARMS]
        close(right['probe']['accuracy']-left['probe']['accuracy'],d['delta'])
        require(d['draws']==2000 and d['track_count']==261 and d['low']<=d['high'],'Bootstrap metadata')
    return 12


def verify_sensitivity(report,extras,audit,secondary):
    require((audit['train'],audit['test'],audit['training_tracks'],audit['class_ids'])==(39209,12630,1,[14]),
            'Archive audit changed')
    require(audit['same_input']==audit['identical_original_rgb']==audit['identical_source_files']==secondary['removed']==8,
            'Mismatch in raw equality counts')
    require(audit['common_sensitivity_n']==secondary['n']==12622,'Sensitivity denominator')
    require([(a['seed'],a['isolated'],a['adjacent'],a['probe'],a['cal']) for a in audit['membership']]==
            [(42,8,8,0,0),(43,0,2,2,0),(44,8,8,0,0)],'Overlap attribution')
    base={key(r):r for r in report['runs']}
    h={key(r):r for r in extras}
    require(len(secondary['runs'])==12 and set(base)=={key(r) for r in secondary['runs']},'Sensitivity grid')
    for row in secondary['runs']:
        k=key(row)
        require(secondary['outside_n']==12630-h[k]['support'][14],'Class exclusion denominator')
        for cond in ['test','blur','scaled','scaled_blur']:
            metrics=row[cond]
            require(metrics['n']==12622 and 0<=base[k][cond]['correct']-metrics['correct']<=8,'Sensitivity counts')
            close(metrics['accuracy'],metrics['correct']/metrics['n'])
        for cond,field in [('test','clean'),('blur','blur')]:
            require(row['without_class14'][cond]==sum(h[k][field])-h[k][field][14],'Class exclusion counts')
        for cond,scaled in [('test','scaled'),('blur','scaled_blur')]:
            close(row[cond]['accuracy'],row[scaled]['accuracy'])
            close(row[cond]['macro_f1'],row[scaled]['macro_f1'])


def publish(report,extras,audit,secondary,destination):
    verify(report,extras)
    verify_sensitivity(report,extras,audit,secondary)
    template=(HERE/'explorer.html.in').read_text(encoding='utf8')
    marker='/*RESULTS*/null'
    require(template.count(marker)==1,'Unexpected template')
    text=json.dumps([report,extras,audit,secondary],allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    destination.parent.mkdir(exist_ok=True,parents=True)
    tmp=destination.with_suffix('.html.tmp')
    tmp.write_text(template.replace(marker,text),encoding='utf8')
    tmp.replace(destination)


if __name__=='__main__':
    import sys
    r,h=read('cnn-results.json'),read('cnn-results.slices.json')
    audit,secondary=read('overlap.json'),read('sensitivity.json')
    if '--check' in sys.argv:
        verify_sensitivity(r,h,audit,secondary)
        print(verify(r,h),'frozen runs checked')
    else:
        out=HERE/'local'/'signs.html'
        publish(r,h,audit,secondary,out)
        print(out,out.stat().st_size,'bytes')
