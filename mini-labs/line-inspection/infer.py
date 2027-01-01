"""Single grayscale-grid inference. Needs just OpenCV, NumPy and ONNX Runtime."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])


def read_model(path):
    cfg = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
    if cfg['onnx_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('Deployment metadata and model differ')
    if not np.isfinite(cfg['cutoff']) or cfg['topk'] != 24 or cfg['size_wh'] != [144,384]:
        raise ValueError('Unsupported deployment configuration')
    return session(path), cfg


def prepare(encoded):
    x = cv2.imdecode(np.frombuffer(encoded, dtype='uint8'), cv2.IMREAD_GRAYSCALE)
    if x is None:
        raise ValueError('Invalid image')
    return cv2.resize(x, (144,384), interpolation=cv2.INTER_AREA)


def predict_grid(sess, image):
    if image.shape != (384,144) or image.dtype != np.uint8:
        raise ValueError('Expected a 384x144 grayscale uint8 frame')
    return sess.run(['logits'], {'gray':image[None,None].astype(np.float32)})[0][0,0]


def decision(logits, cutoff):
    if logits.shape != (384,144) or not np.isfinite(logits).all() or not np.isfinite(cutoff):
        raise ValueError('Invalid map or threshold')
    score = float(np.partition(logits.ravel(), -24)[-24:].mean(dtype=np.float64))
    mask = logits >= 0.
    return dict(score=score, cutoff=float(cutoff), alarm=(score >= float(cutoff)),
                review=abs(score-float(cutoff))<=.002,
                pixels=int(mask.sum()), peak_yx=list(map(int, np.unravel_index(logits.argmax(), logits.shape))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('image', type=Path)
    p.add_argument('--mask', type=Path, help='Optional binary PNG on 144 x 384 grid')
    args = p.parse_args()
    sess, cfg = read_model(args.model)
    grid = predict_grid(sess, prepare(args.image.read_bytes()))
    print(json.dumps(decision(grid, cfg['cutoff']), allow_nan=False))
    if args.mask:
        if args.mask.suffix.lower() != '.png':
            raise ValueError('Mask path must use PNG')
        with args.mask.open('xb') as out:
            out.write(cv2.imencode('.png', (grid>=0).astype('uint8')*255)[1].tobytes())
