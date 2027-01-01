"""Pin a reproducible AV2 subset. No sign-in, executable model containers or file extraction."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

import numpy as np

HOST = 'https://argoverse.s3.amazonaws.com/'
PREFIX = 'datasets/av2/sensor/'
MODEL_FILE = 'object_detection_yolox_2022nov.onnx'
ZOO = '0b263e423d012606b83d1f81238d11c177da2b9c'
MODEL_URL = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/'+ZOO+'/models/object_detection_yolox/'+MODEL_FILE
MODEL_SHA = 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063'
MODEL_SIZE = 35858002
META = ['calibration/intrinsics.feather', 'calibration/egovehicle_SE3_sensor.feather',
        'city_SE3_egovehicle.feather', 'annotations.feather']
CAM = 'ring_front_center'
SEED = 20270101
PRIVATE = Path('local/cache')


def fetch(url, limit):
    for attempt in range(4):
        try:
            req = Request(url, headers={'User-Agent':'av2-educational-subset/1.0'})
            with urlopen(req,timeout=55) as response:
                data = response.read(limit+1)
            if len(data)>limit or not data:
                raise ValueError('Unexpected response size')
            return data
        except OSError:
            if attempt==3:
                raise
            sleep((1,2,4)[attempt])


def store(path, url, size, checksum=None):
    if not 1<=size<=50_000_000:
        raise ValueError('Unexpected file size')
    exists = path.is_file()
    data = path.read_bytes() if exists else fetch(url,size)
    digest = sha256(data).hexdigest()
    if len(data)!=size or checksum and checksum!=digest:
        raise ValueError(f'Content mismatch for {path.name}')
    if not exists:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as out:
            out.write(data)
    return digest


def list_keys(path, folders=False, limit=1000):
    q = {'list-type':2, 'prefix':PREFIX+path, 'max-keys':limit}
    if folders:
        q['delimiter']='/'
    doc = ET.fromstring(fetch(HOST+'?'+urlencode(q, safe='/'),3_000_000))
    if limit==1000 and doc.findtext('{*}IsTruncated')!='false':
        raise ValueError('Index unexpectedly truncated')
    if folders:
        return sorted(k.findtext('{*}Prefix').removeprefix(PREFIX+path).rstrip('/')
                      for k in doc.findall('{*}CommonPrefixes'))
    return {x.findtext('{*}Key').removeprefix(PREFIX+path):int(x.findtext('{*}Size'))
            for x in doc.findall('{*}Contents')}


def selection(split):
    if split=='pilot':
        return 'train',list_keys('train/',True,1)
    logs = list_keys('val/',True)
    if split=='confirm':
        prior = json.loads(Path('val-manifest.json').read_text('utf8'))['logs']
        choices = sorted(set(logs)-set(prior))
        return 'val',sorted(np.random.default_rng(91827).choice(choices,24,replace=False).tolist())
    rng = np.random.default_rng(SEED)
    return 'val',sorted(rng.choice(logs,12,replace=False).tolist())


def plan(scene,pilot):
    camera_dir = 'sensors/cameras/'+CAM+'/'
    lidar_dir = 'sensors/lidar/'
    cam = list_keys(scene+camera_dir)
    lidar = list_keys(scene+lidar_dir)
    meta = list_keys(scene,limit=100)
    meta.update({'calibration/'+k:s for k,s in list_keys(scene+'calibration/').items()})
    selected = {k:meta[k] for k in META}
    frames = []
    camera_times = sorted(int(f[:-4]) for f in cam if f.endswith('.jpg'))
    lidar_times = sorted(int(f[:-8]) for f in lidar if f.endswith('.feather'))
    for idx in np.rint(np.linspace(.05,.95,3 if pilot else 10)*(len(lidar_times)-1)).astype(int):
        tl = lidar_times[idx]
        tc = min(camera_times,key=lambda t:abs(t-tl))
        ok = abs(tl-tc)<=26_000_000
        frames.append(dict(lidar=tl,camera=tc,ok=ok))
        if ok:
            lname = str(tl)+'.feather'
            cname = str(tc)+'.jpg'
            selected[lidar_dir+lname] = lidar[lname]
            selected[camera_dir+cname] = cam[cname]
    return frames,selected


def safe_file(k):
    return k in META or re.fullmatch(
        r'sensors/(?:lidar/[0-9]{14,20}\.feather|cameras/ring_front_center/[0-9]{14,20}\.jpg)',k)


def build(out,root,split):
    pinned = out.exists()
    if pinned:
        config = json.loads(out.read_text('utf8'))
        if config['split']!=split or config['source']!='Argoverse 2 Sensor':
            raise ValueError('Wrong manifest')
        level = config['partition']
        ids = sorted(config['logs'])
    else:
        level,ids = selection(split)
        config = dict(source='Argoverse 2 Sensor',split=split,partition=level,logs={})
    if (level,len(ids)) != (('train',1) if split=='pilot' else ('val',24 if split=='confirm' else 12)):
        raise ValueError('Unexpected selection')
    if split=='confirm' and set(ids) & set(json.loads(Path('val-manifest.json').read_text('utf8'))['logs']):
        raise ValueError('Confirmation logs overlap discovery')
    total = 0
    for num,log in enumerate(ids,1):
        if not re.fullmatch('[a-f0-9-]{36}',log):
            raise ValueError('Unexpected log identifier')
        scene = f'{level}/{log}/'
        if pinned:
            info = config['logs'][log]
            files = {k:v[0] for k,v in info['files'].items()}
        else:
            frames,files = plan(scene,split=='pilot')
            info = dict(frames=frames, files={})
        total += sum(files.values())
        if total>800_000_000:
            raise ValueError('Unexpected total size')

        def take(item):
            k,size = item
            if not safe_file(k):
                raise ValueError('Unexpected file path')
            expected = info['files'][k][1] if pinned else None
            h = store(root/scene/k,HOST+PREFIX+scene+k,size,expected)
            return k,[size,h]

        with ThreadPoolExecutor(max_workers=2) as pool:
            got = dict(pool.map(take,sorted(files.items())))
        if not pinned:
            info['files'] = got
            config['logs'][log] = info
        print(num,log,len(got),total,flush=True)
    if not pinned:
        with out.open('x',encoding='utf8',newline='\n') as f:
            json.dump(config,f,ensure_ascii=False,indent=1)
            f.write('\n')
    print('Verified',total,'bytes')


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('part', choices=['model','pilot','val','confirm'])
    p.add_argument('--cache',type=Path,default=PRIVATE)
    args = p.parse_args()
    if args.part == 'model':
        print(store(args.cache/MODEL_FILE, MODEL_URL, MODEL_SIZE, MODEL_SHA))
    else:
        build(Path(args.part+'-manifest.json'),args.cache,args.part)
