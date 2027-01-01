"""Build the C++ kernel and evaluate dark spots on simulated greyscale tiles."""
import ctypes as c
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
W, H = 64, 48


def samples(seed, n, shift):
    rng = random.Random(seed)
    for i in range(n):
        base = rng.randint(140, 190)
        slope = rng.randint(-shift, shift)
        w, h = rng.randint(3, 7), rng.randint(3, 7)
        x0, y0 = rng.randint(0, W-w), rng.randint(0, H-h)
        contrast = rng.randint(18, 74)
        arr = bytearray()
        for y in range(H):
            for x in range(W):
                level = base + slope*(2*x-W)//W + rng.randint(-12, 12)
                if i % 2 and x0 <= x < x0+w and y0 <= y < y0+h:
                    level -= contrast
                arr.append(max(0, min(255, level)))
        yield arr, (x0, y0, x0+w, y0+h) if i % 2 else None


def iou(a, b):
    def area(box):
        x, y, r, s = box
        return max(0, r-x)*max(0, s-y)
    inter = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return inter / (area(a)+area(b)-inter)


def evaluate(call, data, radius, threshold):
    tp = fp = fn = 0
    for arr, truth in data:
        area, box = call(arr, radius, threshold)
        found = area >= 6
        matched = bool(found and truth and iou(box, truth) >= 0.5)
        tp += matched
        fp += found and not matched
        fn += bool(truth and not matched)
    return dict(tp=tp, fp=fp, fn=fn, f1=round(2*tp/max(1, 2*tp+fp+fn), 5))


def run(lib, callback):
    detect = lib.detect
    detect.argtypes = [c.POINTER(c.c_uint8), c.c_int, c.c_int, c.c_int, c.c_int, c.POINTER(c.c_int)]
    detect.restype = c.c_int

    def call(arr, radius, threshold):
        if len(arr) != W*H:
            raise ValueError('Unexpected image dimensions')
        box = (c.c_int*4)()
        n = detect((c.c_uint8*len(arr)).from_buffer(arr), W, H, radius, threshold, box)
        if n < 0:
            raise ValueError(n)
        return n, tuple(box)

    assert detect(None, 0, 0, 1, 1, None) == -1
    tile = bytearray([190])*(W*H)
    assert call(tile, 5, 10)[0] == 0
    tile[:3] = bytes(3)
    tile[W:W+3] = bytes(3)
    tile[2*W+3] = 0  # diagonal contact, not four-connected
    assert call(tile, 5, 10) == (6, (0, 0, 3, 2))
    assert iou((0, 0, 3, 2), (1, 0, 4, 2)) == .5

    dev = list(samples(2026, 100, 10))
    test = list(samples(2027, 300, 55))
    results = {}
    for label, radius, grid in [('global', 0, range(80, 181, 5)),
                                ('local', 6, range(5, 46, 2))]:
        threshold = max(grid, key=lambda t: evaluate(call, dev, radius, t)['f1'])
        results[label] = dict(threshold=threshold, test=evaluate(call, test, radius, threshold))
    print(json.dumps(results, indent=2))


    if callback:
        callback(call, results['local']['threshold'])


def main(callback=None):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / ('detect.dll' if os.name == 'nt' else 'detect.so')
        zig = os.environ.get('ZIG')
        cmd = [zig, 'c++'] if zig else [os.environ.get('CXX', 'c++')]
        subprocess.run(cmd + ['-std=c++17', '-O2', '-shared'] +
                       ([] if os.name == 'nt' else ['-fPIC']) +
                       [str(HERE / 'detect.cpp'), '-o', str(out)], cwd=tmp, check=True)
        lib = c.CDLL(str(out))
        try:
            run(lib, callback)
        finally:
            if os.name == 'nt':
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


if __name__ == '__main__':
    main()
