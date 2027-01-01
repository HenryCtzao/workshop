"""Check the published defect-detection tables with Python's standard library."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (17,29,43)
COUNTS = ('tp','fn','fp','tn','n','cost')


def expect(ok, label):
    if not ok:
        raise ValueError('Inconsistent '+label)


def same(a, b):
    return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)


def counts(row, n, positives):
    expect(all(type(row[k]) is int and row[k] >= 0 for k in COUNTS), 'counts')
    expect(row['n'] == n and row['tp'] + row['fn'] == positives
           and row['fp'] + row['tn'] == n-positives, 'population')
    expect(row['cost'] == 5*row['fn']+row['fp'], 'cost')


def tables():
    return [json.loads((HERE/(name+'.json')).read_text(encoding='utf8'))
            for name in ('results','training','paired-review','transfer')]


def verify(report, history, changes, transfer):
    ids = ['data.py','fit.py','model.py','metrics.py','protocol.md']
    stamp = hashlib.sha256(b''.join((HERE/name).read_bytes().replace(b'\r\n',b'\n')
                                    for name in ids)).hexdigest()
    expect(history['history_columns'] == ['epoch','loss','validation_ap','validation_bce'], 'schema')
    runs = history['runs']
    rows = {(r['dataset'],r['fold'],r['method'],r['seed']):r for r in report['folds']}
    expect(len(rows) == len(report['folds']) == 29 and len(runs) == 24, 'experiment count')
    paired = {}
    for key, splits in [('ksdd',[(135,18,56),(136,18,56),(112,14,56)]),
                         ('ksdd2',[(1004,110,460)])]:
        first = key == 'ksdd'
        data = report['results'][key]
        audit, methods = data['audit'], data['methods']
        n, positives = sum(r[0] for r in splits), sum(r[1] for r in splits)
        duplicates = audit['duplicates']
        expect(duplicates['pairs'] == duplicates['cross_fold'] == (16 if first else 0)
               and duplicates['nonempty'] == (2 if first else 0)
               and audit['canonical_count'] == (383 if first else 3335)
               and audit['positive_count'] == (50 if first else 356), 'release')
        plan = dict(gray=SEEDS, contrast=SEEDS, residual=(0,))
        if not first:
            plan['transfer'] = (17,)
        expect(set(methods) == set(plan), 'methods')
        for method, seeds in plan.items():
            table = methods[method]
            expect([row['seed'] for row in table['by_seed']] == list(seeds), 'seed set')
            for seed, entry in zip(seeds, table['by_seed']):
                total, dice, alt, aps = Counter(), 0., 0., []
                for fold, (size,pos,valid) in enumerate(splits):
                    r = rows[key,fold,method,seed]
                    counts(r,size,pos)
                    expect(same(r['recall'], r['tp']/pos) and same(r['fpr'], r['fp']/(size-pos))
                           and same(r['precision'], r['tp']/max(1,r['tp']+r['fp'])), 'rates')
                    expect(0 <= r['ap'] <= 1 and 0 <= r['dice_positive'] <= 1, 'metric bounds')
                    if method != 'residual':
                        name = 'ksdd-0-contrast-17' if method == 'transfer' else f'{key}-{fold}-{method}-{seed}'
                        run = runs[name]
                        series = run['history']
                        expect(len(series) == (30 if name.startswith('ksdd-') else 15)
                               and [v[0] for v in series] == list(range(1,len(series)+1))
                               and all(len(v)==4 and all(map(math.isfinite,v)) for v in series), 'trace')
                        if method != 'transfer':
                            expect(run['n_val'] == valid and run['n_train'] == audit['canonical_count']-size-valid,
                                   'training split')
                        best = max(series, key=lambda v:(v[2],-v[3]))
                        expect(run['best_epoch'] == r['epoch'] == best[0] and r['validation_ap'] == best[2]
                               and run['config']==stamp and r['pixel_threshold'] == 0, 'selection')
                        expect(len(run['snapshot_sha256']) == 64 and
                               int(run['snapshot_sha256'],16) >= 0, 'snapshot')
                    total.update({k:r[k] for k in COUNTS})
                    dice += pos*r['dice_positive']
                    if first:
                        alt += pos*r['dice_alt']
                    aps.append(r['ap'])
                counts(entry,n,positives)
                expect(all(entry[k]==v for k,v in total.items()), 'totals')
                expect(same(entry['ap'],sum(aps)/len(aps)) and same(entry['recall'],entry['tp']/positives)
                       and same(entry['fpr'],entry['fp']/(n-positives))
                       and same(entry['dice_positive'],dice/positives)
                       and (not first or same(entry['dice_alt'], alt/positives)), 'fold aggregation')
                paired[key,method,seed] = entry
            expect(set(table['mean']) == set(table['by_seed'][0])-{'seed'}, 'mean fields')
            for k,val in table['mean'].items():
                expect(same(val,sum(r[k] for r in table['by_seed'])/len(seeds)), 'seed means')
        ci = data['paired_ap']
        expect(same(ci['difference'],methods['contrast']['mean']['ap']-methods['gray']['mean']['ap'])
               and ci['requested']==2000 and 0 < ci['draws'] <= 2000
               and -1 <= ci['low'] <= ci['high'] <= 1, 'paired AP')
        for seed in SEEDS:
            a, b = paired[key,'gray',seed], paired[key,'contrast',seed]
            c = changes[key][str(seed)]
            expect(all(type(v)==int and v>=0 for v in c.values()) and c['rescued']<=a['fn']
                   and c['new_miss']<=a['tp'] and c['avoided_fp']<=a['fp'] and c['new_fp']<=a['tn']
                   and c['new_miss']-c['rescued'] == b['fn']-a['fn']
                   and c['new_fp']-c['avoided_fp'] == b['fp']-a['fp'], 'switches')
    target = rows['ksdd2',0,'transfer',17]
    expect(transfer['status']=='exploratory_after_test_review'
           and transfer['source_cutoff'] == target['threshold'] == rows['ksdd',0,'contrast',17]['threshold']
           and transfer['test']['ap'] == target['ap']
           and all(transfer['test']['source'][k] == target[k] for k in COUNTS), 'transfer')
    for split,n,pos in [('validation',460,61),('test',1004,110)]:
        data = transfer[split]
        for name in ('source','adjusted','always','never'):
            counts(data[name],n,pos)
        expect(data['always']['tp']+data['always']['fp']==n and data['never']['tn']+data['never']['fn']==n,
               'controls')
        diffs = [data['adjusted'][k]-data['source'][k] for k in ('tp','fp')]
        expect(data['changed']==abs(sum(diffs)) and
               all(d*(transfer['source_cutoff']-transfer['adjusted_cutoff'])>=0 for d in diffs), 'cutoff')
    return '24 training histories, 29 held-out evaluations, 6 paired comparisons and transfer totals agree.'


if __name__ == '__main__':
    print(verify(*tables()))
