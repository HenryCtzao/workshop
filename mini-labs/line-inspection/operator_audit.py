"""Attribute ORT CPU time to operators. Run after int8.py without changing its experiment."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
import argparse
import json

import numpy as np
import onnxruntime as ort

from data import partitions, read_grid


def aggregate(events, warmup, count):
    """Group complete kernel events by actual model_run time range, keeping warm-up out."""
    runs = sorted((x['ts'], x['ts']+x['dur']) for x in events
                  if x.get('cat') == 'Session' and x['name'] == 'model_run' and x.get('ph') == 'X')
    if len(runs) != count+warmup:
        raise ValueError('Unexpected number of model calls')
    if any(a[1] > b[0] for a, b in zip(runs, runs[1:])):
        raise ValueError('Requires serial runs')
    times, calls = Counter(), Counter()
    per_frame = []
    for start, end in runs[warmup:]:
        frame = Counter()
        for e in events:
            if not (e.get('cat') == 'Node' and e.get('ph') == 'X' and
                    e.get('name','').endswith('_kernel_time') and start <= e['ts'] < end):
                continue
            if e['args'].get('provider') != 'CPUExecutionProvider' or e['ts']+e['dur'] > end+1:
                raise ValueError('Unexpected provider or timestamp')
            op = e['args']['op_name']
            frame[op] += e['dur']
            calls[op] += 1
        if not sum(frame.values()):
            raise ValueError('No CPU kernel events found')
        times.update(frame)
        per_frame.append(sum(frame.values()))
    total = sum(times.values())
    rows = {name: dict(share_of_recorded_time=t/total, mean_ms_per_frame=t/1000/count,
                       calls_per_frame=calls[name]/count) for name, t in times.most_common()}
    return dict(median_recorded_kernel_ms=float(np.median(per_frame))/1000, operators=rows)


def analyze(path, frames):
    warmup = 5
    with TemporaryDirectory() as td:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(td)/'ops')
        sess = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
        for image in frames:
            sess.run(['logits'], {'gray': image[None, None].astype('f4')})
            sleep(.25)
        profile = Path(sess.end_profiling())
        events = json.loads(profile.read_text('utf8'))
        return aggregate(events, warmup, len(frames)-warmup)


def run(folder):
    fp = folder/'deploy'/'ksdd2-0-contrast-17.onnx'
    q = fp.with_suffix('.int8.onnx')
    d = read_grid(folder, 'ksdd2')
    dev = partitions(d, 'ksdd2')[1]
    images = d['x'][dev[:25]]
    del d
    result = dict(description='Post hoc profiling, first 25 KSDD2 validation frames. '
                              'Kernel sums include profiler overhead. Use the separate unprofiled benchmark for latency.',
                  warmup=5, recorded_frames=20, batch=1, threads=1, onnxruntime=ort.__version__,
                  fp32=analyze(fp, images), int8=analyze(q, images))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--output', type=Path, default=Path('operator-results.json'))
    args = p.parse_args()
    result = run(args.folder)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
    for method in ('fp32','int8'):
        print(method, {name: round(row['share_of_recorded_time']*100, 2)
                       for name, row in result[method]['operators'].items()})
