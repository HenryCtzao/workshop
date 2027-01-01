"""Exploratory static quantization of the preselected KSDD2 export on validation only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                     QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.calibrate import CalibraterBase

from data import partitions, read_grid
from infer import decision, read_model, session
from metrics import dice_by_image, summarize


class Reader(CalibrationDataReader):
    def __init__(self, frames):
        self.frames = frames
        self.rewind()

    def get_next(self):
        image = next(self.images, None)
        return None if image is None else feed(image)

    def rewind(self):
        self.images = iter(self.frames)


def feed(image):
    return {'gray': image[None, None].astype('f4')}


def one_thread_calibration(calibrator):
    # ORT 1.23.2 does not expose SessionOptions via quantize_static.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    calibrator.infer_session = ort.InferenceSession(
        str(calibrator.augmented_model_path), opts, providers=['CPUExecutionProvider'])


def split(data):
    fit, dev, test = partitions(data, 'ksdd2')
    cal = np.random.default_rng(27).choice(fit, 128, replace=False)
    if len(np.unique(cal)) != 128 or np.intersect1d(cal, np.r_[dev, test]).size:
        raise ValueError('Invalid calibration partition')
    return cal, dev


def quantize(path, target, frames):
    with patch.object(CalibraterBase, 'create_inference_session', one_thread_calibration):
        quantize_static(path, target, Reader(frames), quant_format=QuantFormat.QDQ,
                        op_types_to_quantize=['Conv'], per_channel=True,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax,
                        calibration_providers=['CPUExecutionProvider'])
    onnx.checker.check_model(str(target))
    model = onnx.load(str(target))
    int8_tensors = {w.name for w in model.graph.initializer if w.data_type == onnx.TensorProto.INT8}
    dequant = {n.output[0]: n for n in model.graph.node if n.op_type == 'DequantizeLinear'}
    convs = [node for node in model.graph.node if node.op_type == 'Conv']
    quantized = [n for n in convs if n.input[1] in dequant and
                 dequant[n.input[1]].input[0] in int8_tensors]
    if not convs or len(quantized) != len(convs):
        raise ValueError('Incomplete Conv weight quantization')
    return len(quantized)


def paired_measure(sessions, frames, masks, cutoff, after_pair=None):
    if len(sessions) != 2 or len(frames) != len(masks) or len(frames) < 15:
        raise ValueError('Expected two sessions and at least 15 labeled frames')
    times = np.empty((2, len(frames)), dtype=float)
    score, dice = np.empty_like(times), np.empty_like(times)
    changes, errors = 0, 0.0
    for image in frames[:15]:
        x = feed(image)
        for sess in sessions:
            sess.run(['logits'], x)
        if after_pair:
            after_pair()
    for i, (image, mask) in enumerate(zip(frames, masks, strict=True)):
        x = feed(image)
        grids = [None, None]
        for j in (i % 2, 1-i % 2):
            begin = perf_counter_ns()
            out = sessions[j].run(['logits'], x)
            times[j, i] = (perf_counter_ns() - begin) / 1e6
            grids[j] = out[0][0, 0]
        for j, grid in enumerate(grids):
            score[j, i] = decision(grid, cutoff)['score']
            dice[j, i] = dice_by_image((grid >= 0)[None], mask[None])[0]
        changes += int(((grids[0] >= 0) != (grids[1] >= 0)).sum())
        errors += float(np.abs(grids[0]-grids[1]).mean(dtype=np.float64))
        if after_pair:
            after_pair()
    labels = masks.any((1, 2))
    fp, q = score >= cutoff
    delta = np.abs(score[0]-score[1])
    result = dict(n=len(frames), cutoff=cutoff, changed_mask_pixels=changes,
                  total_mask_pixels=int(frames.size), mean_abs_logit_error=errors/len(frames),
                  max_abs_score_error=float(delta.max()), mean_abs_score_error=float(delta.mean()),
                  decision_changes=int((fp != q).sum()), newly_missed=int((fp & ~q & labels).sum()),
                  recovered=int((~fp & q & labels).sum()),
                  new_false_alarms=int((~fp & q & ~labels).sum()),
                  removed_false_alarms=int((fp & ~q & ~labels).sum()),
                  median_paired_fp32_over_int8=float(np.median(times[0]/times[1])))
    for j, name in enumerate(('fp32', 'int8')):
        result[name] = summarize(score[j], labels, cutoff, dice[j])
        for k in (50, 95, 99):
            result[name][f'p{k}_ms'] = float(np.percentile(times[j], k))
    result['checks'] = checks(result)
    result['qualifies_for_further_study'] = all(result['checks'].values())
    return result


def checks(record):
    a, b = record['fp32'], record['int8']
    return dict(p95_10pct_lower=b['p95_ms'] <= .90*a['p95_ms'],
                no_new_misses=record['newly_missed'] == 0,
                cost_no_higher=b['cost'] <= a['cost'],
                ap_within_half_point=b['ap'] >= a['ap']-.005)


def run(root, dest):
    path = root/'deploy'/'ksdd2-0-contrast-17.onnx'
    target = path.with_suffix('.int8.onnx')
    fp, cfg = read_model(path)
    if (cfg['dataset'], cfg['fold'], cfg['method'], cfg['seed']) != ('ksdd2', 0, 'contrast', 17):
        raise ValueError('Wrong deployment candidate')
    data = read_grid(root, 'ksdd2')
    cal, dev = split(data)
    frames, masks, images = data['x'][dev], data['y'][dev], data['x'][cal]
    del data
    count = quantize(path, target, images)
    print(f'Quantized {count} convolution kernels. Comparing {len(frames)} pairs.')
    result = paired_measure([fp, session(target)], frames, masks, cfg['cutoff'])
    result.update(model=path.stem, training_hash=cfg['config_hash'], split='validation',
                  calibration={'source': 'fit', 'size': len(cal), 'seed': 27, 'method': 'MinMax'},
                  graph='QDQ S8S8 Conv, per-output-channel weights', quantized_convs=count,
                  provider='CPUExecutionProvider', cpu=platform.processor() or platform.machine(),
                  onnxruntime=ort.__version__, threads=1, batch=1, warmup_per_session=15,
                  timing='Alternating first graph by frame. Only session.run timed, concurrent load possible.')
    for name, fn in (('fp32', path), ('int8', target)):
        result[name]['bytes'] = fn.stat().st_size
        result[name]['sha256'] = sha256(fn.read_bytes()).hexdigest()
    output = json.dumps(result, indent=2, allow_nan=False)
    dest.write_text(output+'\n', encoding='utf8')
    print(output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--output', type=Path, default=Path('int8-results.json'))
    args = p.parse_args()
    run(args.folder, args.output)
