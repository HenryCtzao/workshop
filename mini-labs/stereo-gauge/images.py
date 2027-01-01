"""Fetch exactly the images in the pinned OpenCV stereo sample list. Local cache only."""
from argparse import ArgumentParser
from hashlib import sha1
import json
from pathlib import Path
import re
from time import sleep
from urllib.request import urlopen

MANIFEST = json.loads(Path(__file__).with_name('sources.json').read_text(encoding='utf8'))
BASE = 'https://raw.githubusercontent.com/opencv/opencv/' + MANIFEST['commit'] + '/samples/data/'
PAIRS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)


def verify(name, data):
    cfg = MANIFEST['files'][name]
    obj = b'blob '+str(len(data)).encode('ascii')+b'\0'+data
    if len(data) != cfg['bytes'] or sha1(obj).hexdigest() != cfg['git']:
        raise ValueError('File differs from pinned OpenCV sample: '+name)
    return data


def read(folder, name, download):
    if name not in MANIFEST['files'] or Path(name).name != name:
        raise ValueError('Unknown sample')
    dest = folder / name
    if dest.is_file():
        return verify(name, dest.read_bytes())
    if not download:
        raise FileNotFoundError('Missing sample. Run images.py with --download.')
    folder.mkdir(exist_ok=True, parents=True)
    error = None
    for source in (MANIFEST['commit'], MANIFEST['version']):
        for attempt in range(2):
            try:
                url = BASE.replace(MANIFEST['commit'], source) + name
                with urlopen(url, timeout=20) as r:
                    data = verify(name, r.read(MANIFEST['files'][name]['bytes']+1))
                with dest.open('xb') as f:
                    f.write(data)
                print('Verified', name, len(data), flush=True)
                return data
            except (TimeoutError, OSError) as err:
                if dest.exists():
                    return verify(name, dest.read_bytes())
                error = err
                sleep(.5+attempt)
    raise RuntimeError(f'Failed to read {name}: {error}')


def collect(folder, download=False):
    index = read(folder, 'stereo_calib.xml', download).decode('ascii')
    names = re.findall(r'"((?:left|right)[0-9]{2}\.jpg)"', index)
    expected = [f'{side}{v:02}.jpg' for v in PAIRS for side in ('left','right')]
    if names != expected or sorted(['stereo_calib.xml']+names) != sorted(MANIFEST['files']):
        raise ValueError('Unexpected image list')
    return {v: [read(folder, f'{side}{v:02}.jpg', download)
                for side in ('left','right')] for v in PAIRS}


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, nargs='?', default=Path('local/images'))
    p.add_argument('--download', action='store_true')
    args = p.parse_args()
    print(len(collect(args.folder, args.download)), 'verified pairs')
