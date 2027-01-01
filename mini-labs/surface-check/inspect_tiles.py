"""Paired stress test with an OpenCV reference and a local failure viewer."""
from base64 import b64encode
from time import perf_counter_ns
from pathlib import Path
import json
import cv2
import numpy as np

from evaluate import W, H, evaluate, samples, iou, main


def reference(arr, radius, threshold):
    image = np.frombuffer(arr, np.uint8).reshape(H, W)
    mask = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, 2*radius+1, threshold)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    if len(stats) == 1:
        return 0, (0, 0, 0, 0)
    x, y, w, h, area = map(int, stats[1+np.argmax(stats[1:, 4])])
    return area, (x, y, x+w, y+h)


def stress(mode, seed=2028):
    rng = np.random.default_rng(402)
    for arr, box in samples(seed, 200, 55):
        image = np.frombuffer(arr, np.uint8).reshape(H, W)
        if mode == '低对比' and box:
            x, y, r, b = box
            tile = image[y:b, x:r]
            bg = np.median(image[:, x:r], axis=0)
            tile[:] = np.rint(bg + (tile.astype(float)-bg)*0.35)
        if mode == '强噪声':
            image[:] = np.clip(image.astype(int)+rng.integers(-24, 25, image.shape), 0, 255)
        yield arr, box


def report(call, threshold):
    cv2.setNumThreads(1)
    def filtered(arr, radius, threshold):
        image = np.frombuffer(arr, np.uint8).reshape(H, W)
        clean = cv2.medianBlur(image, 3)
        return call(bytearray(clean), radius, threshold)

    methods = [('C++', call), ('OpenCV', reference), ('中值 + C++', filtered)]
    dev = list(samples(2026, 100, 10))
    cv_threshold = max(range(5, 46, 2), key=lambda t: evaluate(reference, dev, 6, t)['f1'])
    rows, examples = [], []
    for mode in ('光照梯度', '低对比', '强噪声'):
        data = list(stress(mode))
        for (name, fn), level in zip(methods, [threshold, cv_threshold, threshold]):
            metrics = evaluate(fn, data, 6, level)
            times = []
            seen = {}
            for a, truth in data:
                start = perf_counter_ns()
                area, box = fn(a, 6, level)
                times.append((perf_counter_ns()-start)/1000)
                pred = box if area >= 6 else None
                if truth and pred and iou(box, truth) >= .5:
                    label = '命中'
                elif truth and pred:
                    label = '定位偏差'
                elif truth:
                    label = '漏检'
                elif pred:
                    label = '误报'
                else:
                    continue
                seen[label] = seen.get(label, 0)+1
                if seen[label] > 3:
                    continue
                img = np.frombuffer(a, np.uint8).reshape(H, W)
                png = b64encode(cv2.imencode('.png', img)[1]).decode()
                examples.append([mode, name, label, png, truth, pred])
            rows.append([mode, name, level, metrics['tp'], metrics['fp'], metrics['fn'],
                         metrics['f1'], round(float(np.percentile(times, 95)), 1)])
        # Fresh paired sample after noticing false positives on the initial noise test.
        fresh = list(stress(mode, seed=2029))
        for label, fn in [('C++', call), ('中值 + C++', filtered)]:
            print(mode, label, 'seed 2029', evaluate(fn, fresh, 6, threshold))
    print(json.dumps(rows, ensure_ascii=False))
    template = (Path(__file__).parent/'viewer.html').read_text(encoding='utf8')
    Path('inspection.html').write_text(template.replace('/*DATA*/', json.dumps([rows, examples])),
                                        encoding='utf8')


if __name__ == '__main__':
    main(report)

