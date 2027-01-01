"""Regenerate and check deployment evidence without importing the training stack."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text('utf8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def collect(folder):
    records = []
    for key in ['ksdd', 'ksdd2']:
        name = key+'-0-contrast-17'
        base = folder/'deploy'
        cfg = load(base/(name+'.json'))
        row = load(base/(name+'-parity.json'))
        model = base/(name+'.onnx')
        run = load(folder/'runs'/name/'training.json')
        require(cfg['onnx_sha256']==digest(model) and row['bytes']==model.stat().st_size,
                'Changed model bytes')
        require(row['model']==name and cfg['dataset']==key, 'Model identity mismatch')
        for field in ['dataset','fold','method','seed','best_epoch','config_hash','cutoff']:
            require(cfg[field]==run[field], 'Checkpoint and export disagree on '+field)
        # Only the recorded model settings and numerical comparisons are released.
        row.update(model_sha256=cfg['onnx_sha256'], cutoff=cfg['cutoff'],
                   config_hash=cfg['config_hash'], best_epoch=cfg['best_epoch'])
        records.append(row)
    return records


def check_trial(trial, export):
    require(trial['model']==export['model'] and trial['split']=='validation'
            and trial['n']==export['n']==460, 'Unexpected sample')
    require(trial['fp32']['sha256']==export['model_sha256'] and
            trial['cutoff']==export['cutoff'], 'Different FP32 reference')
    a,b=trial['fp32'],trial['int8']
    for sample in [a,b]:
        n=sample['n']
        require(n==trial['n'] and sample['tp']+sample['fn']==61
                and sample['fp']+sample['tn']==n-61, 'Totals disagree')
        require(sample['cost']==sample['fn']*5+sample['fp'], 'Invalid cost')
        require(0<=sample['ap']<=1 and 0<sample['p50_ms']<=sample['p95_ms']<=sample['p99_ms'],
                'Invalid AP or latency')
    require(b['fn']-a['fn']==trial['newly_missed']-trial['recovered']
            and b['fp']-a['fp']==trial['new_false_alarms']-trial['removed_false_alarms'],
            'Decision changes disagree')
    changes=sum(trial[k] for k in ['newly_missed','recovered','new_false_alarms','removed_false_alarms'])
    require(trial['decision_changes']==changes, 'Missing decision events')
    checks = {'p95_10pct_lower':b['p95_ms']<=.9*a['p95_ms'],
              'no_new_misses':trial['newly_missed']==0,
              'cost_no_higher':b['cost']<=a['cost'],
              'ap_within_half_point':b['ap']>=a['ap']-.005}
    require(trial['checks']==checks and all(checks.values())==trial['qualifies_for_further_study'],
            'Review decision disagrees with quantization plan')
    return all(checks.values())


def validate(records, folder=Path('.')):
    require(len(records)==2, 'Expected two deployment runs')
    for rec, key, n in zip(records,['ksdd','ksdd2'],[56,460],strict=True):
        require(rec['partition']=='validation' and rec['model']==key+'-0-contrast-17'
                and rec['n']==n and rec['total_mask_pixels']==144*384*n, 'Wrong partition')
        require(math.isfinite(rec['cutoff']) and rec['max_change_margin']<=.002
                and rec['max_abs_score_error']<=.002, 'Inspect Torch to ORT mismatch')
        native=rec['cpp_vs_python']
        require(native['max_abs_score_error']<=.0001 and
                all(native[k]==0 for k in ['review_changes','decision_changes','pixel_count_changes']),
                'Inspect Python to C++ mismatch')
        for mode in ['ort_cpp','ort_python']:
            require(rec[mode]['frames']==n and rec['threads']==rec['batch']==1, 'Incomplete timed run')
    return {name:check_trial(load(folder/(name+'-results.json')),records[1])
            for name in ['int8','rewrite']}


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--from-cache',type=Path,help='Collect validation reports from a fresh run')
    parser.add_argument('--file',type=Path,default=Path('deployment.json'))
    args=parser.parse_args()
    rows=collect(args.from_cache) if args.from_cache else load(args.file)
    decisions=validate(rows)
    if args.from_cache:
        args.file.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('Validation counts and paired trial decisions verified.', decisions)
