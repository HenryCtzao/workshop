"""Export the preselected checkpoint. Measure numerical differences on validation only."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
import torch

from benchmark import load_checkpoint, predict
from data import partitions, read_grid
from fit import path_for
from infer import decision, read_model
import native


def export(net, path, info):
    example = torch.zeros((1,1,384,144), dtype=torch.float32)
    net.eval()
    torch.onnx.export(net, example, str(path), opset_version=17, dynamo=False,
                      input_names=['gray'], output_names=['logits'],
                      dynamic_axes={'gray':{0:'batch'}, 'logits':{0:'batch'}})
    onnx.checker.check_model(str(path))
    cfg = {k: info[k] for k in ('dataset','fold','method','seed','cutoff','best_epoch','config_hash')}
    cfg.update(onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               size_wh=[144,384], topk=24, mask_cutoff=0.0, opset=17)
    path.with_suffix('.json').write_text(json.dumps(cfg, indent=2, allow_nan=False), encoding='utf8')


def latency(micros):
    q = np.percentile(micros,[50,95,99]) / 1000
    return dict(frames=len(micros), p50_ms=float(q[0]), p95_ms=float(q[1]), p99_ms=float(q[2]))


def verify(folder, dataset='ksdd2', use_native=True):
    torch.set_num_threads(1)
    source = path_for(folder, dataset, 0, 'contrast', 17)
    net, meta = load_checkpoint(source)
    dest = folder/'deploy'
    dest.mkdir(exist_ok=True)
    path = dest/(source.name+'.onnx')
    export(net,path,meta)
    sess, cfg = read_model(path)
    cutoff = cfg['cutoff']
    data = read_grid(folder,dataset)
    _, valid, _ = partitions(data,dataset)
    frames = data['x'][valid]
    del data
    n = len(frames)
    warm = min(15,n)
    for im in frames[:warm]:
        sess.run(['logits'], {'gray':im[None,None].astype('f4')})
    diffs, pixels, times, peaks, py_labels, ort_labels, torch_scores = [], [], [], [], [], [], []
    score_drift = []
    changed_pixels = 0
    decisions = []
    for i in range(0,n,8):
        scores, maps = predict(frames[i:i+8], net)
        for img, ref, score in zip(frames[i:i+8], maps, scores):
            x = {'gray':img[None,None].astype('f4')}
            begin = perf_counter_ns()
            out = sess.run(['logits'],x)
            times.append((perf_counter_ns()-begin)/1e3)
            logits = out[0][0,0]
            rec = decision(logits,cutoff)
            decisions.append(rec)
            err = np.abs(logits - ref)
            diffs.append(float(err.mean()))
            peaks.append(float(err.max()))
            changed_pixels += int(((ref >= 0)!=(logits >= 0)).sum())
            pixels.append(rec['pixels'])
            score_drift.append(abs(rec['score']-float(score)))
            torch_scores.append(float(score))
            py_labels.append(float(score)>=cutoff)
            ort_labels.append(rec['alarm'])
    flips = np.asarray(py_labels)!=ort_labels
    delta = np.abs(np.asarray(torch_scores)-cutoff)
    record = dict(model=source.name, partition='validation', n=n, warmup=warm,
                  cpu=platform.processor() or platform.machine(), threads=1, batch=1,
                  timing='CPU Run only. Excludes decoding, resize, threshold and IPC.',
                  reference='PyTorch CPU, channels last, batches up to 8, float32',
                  onnxruntime=ort.__version__, torch=torch.__version__, opset=17,
                  parameters=sum(p.numel() for p in net.parameters()), bytes=path.stat().st_size,
                  mean_abs_logit_error=float(np.mean(diffs)), max_abs_logit_error=max(peaks),
                  max_abs_score_error=max(score_drift), decision_changes=int(flips.sum()),
                  manual_review_band=0.002, review_count=sum(r["review"] for r in decisions),
                  max_change_margin=float(delta[flips].max(initial=0.)),
                  changed_mask_pixels=changed_pixels, total_mask_pixels=int(frames.size),
                  ort_python=latency(times))
    if use_native:
        cmd = native.command(folder, path, cutoff)
        values = native.execute(cmd, np.concatenate([frames[:warm], frames]))[warm:]
        record['ort_cpp'] = latency([r['us'] for r in values])
        record['cpp_vs_python'] = dict(
            max_abs_score_error=max(abs(a['score']-b['score']) for a,b in zip(decisions,values)),
            review_changes=sum(a['review']!=b['review'] for a,b in zip(decisions,values)),
            decision_changes=sum(a['alarm']!=b['alarm'] for a,b in zip(decisions,values)),
            pixel_count_changes=sum(a['pixels']!=b['pixels'] for a,b in zip(decisions,values)))
    print(json.dumps(record, indent=2, allow_nan=False))
    (dest/(source.name+'-parity.json')).write_text(json.dumps(record, indent=2, allow_nan=False),encoding='utf8')
    if max(score_drift)>0.002 or record['max_change_margin']>0.002:
        raise ValueError('Large PyTorch/ONNX deviation. Investigate before using this export.')
    if use_native and (record['cpp_vs_python']['decision_changes']
                       or record['cpp_vs_python']['review_changes']
                       or record['cpp_vs_python']['max_abs_score_error']>0.0001
                       or record['cpp_vs_python']['pixel_count_changes']):
        raise ValueError('Native decisions failed parity check')
    return record


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--python-only', action='store_true')
    p.add_argument('--dataset', choices=('ksdd','ksdd2'), default='ksdd2')
    args = p.parse_args()
    verify(args.folder, args.dataset, not args.python_only)
