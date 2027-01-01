"""Optional native runner build. Supply your own C++17 compiler (Zig also works)."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort

HEADERS = {
    'onnxruntime_c_api.h': '71125e66180a991d65c9bdbad4aa20daaa1f7a48c7a5c0fa5f18f250ac839a02',
    'onnxruntime_ep_c_api.h': 'b92778f50c36ecdf53d0344e0129a78b306afed653f81bba8a9597e3e6e9546f'
}
BASE = 'https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/include/onnxruntime/core/session/'
NAME = 'edge.exe' if os.name == 'nt' else 'edge'


def headers(folder, download=False):
    root = folder/'headers'
    root.mkdir(exist_ok=True, parents=True)
    for name, checksum in HEADERS.items():
        path = root/name
        if not path.exists() and download:
            with urlopen(BASE+name, timeout=60) as r:
                data = r.read()
            if sha256(data).hexdigest() != checksum:
                raise ValueError('Unexpected header: '+name)
            path.write_bytes(data)
        if sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError('Header differs: '+name)
    return root


def build(folder, compiler, download=False):
    if ort.__version__ != '1.23.2':
        raise RuntimeError('Use ONNX Runtime 1.23.2 for this build')
    include = headers(folder, download)
    (folder/'deploy').mkdir(exist_ok=True, parents=True)
    target = folder/'deploy'/NAME
    zig = Path(compiler).stem == 'zig'
    cmd = [compiler] + (['c++'] if zig else [])
    cmd.extend(['-std=c++17','-O2','-isystem',str(include),
                str(Path(__file__).with_name('edge.cpp')),'-o',str(target)])
    cmd.extend(['-municode'] if os.name=='nt' else ['-ldl'])
    subprocess.run(cmd, check=True)
    return target


def library():
    path = Path(ort.__file__).parent/'capi'
    name = 'onnxruntime.dll' if os.name=='nt' else 'libonnxruntime.so.1.23.2'
    return (path/name).resolve(strict=True)


def command(folder, model, cutoff):
    return [str((folder/'deploy'/NAME).resolve(strict=True)), str(library()),
            str(model.resolve(strict=True)), str(float(cutoff))]


def execute(cmd, frames):
    if frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[1:] != (384,144):
        raise ValueError('Expected unscaled N x 384 x 144 grayscale uint8')
    proc = subprocess.run(cmd, input=frames.tobytes(), capture_output=True, timeout=240)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors='replace'))
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    if [r['index'] for r in rows] != list(range(len(frames))):
        raise RuntimeError('Missing or out-of-order decisions')
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--compiler', default='c++')
    p.add_argument('--download-headers', action='store_true')
    args = p.parse_args()
    print(build(args.folder, args.compiler, args.download_headers))
