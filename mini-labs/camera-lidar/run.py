"""Batch detector and sensor projection with recording-level split and strict input hashes."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

import cv2
import numpy as np
import onnxruntime as ort
import pyarrow as pa
import pyarrow.feather as feather

from acquire import CAM, META, PRIVATE, MODEL_SHA, safe_file
from detector import cars, load
from fusion import View, motion, pose, predict, reference, score


def read_table(path, columns=None):
    return feather.read_table(path, columns=columns, use_threads=False)


def setup(scene):
    intr, extr = [[r for r in read_table(scene/f).to_pylist() if r['sensor_name']==CAM]
                  for f in META[:2]]
    if len(intr)!=1 or len(extr)!=1:
        raise ValueError('Ambiguous front camera')
    poses = read_table(scene/META[2]).to_pylist()
    odometry = {r['timestamp_ns']:r for r in poses}
    if len(poses)!=len(odometry):
        raise ValueError('Ambiguous ego pose')
    return intr[0],pose(extr[0]),odometry


def view_at(setup_data, tl, tc):
    if abs(tc-tl)>26_000_000:
        raise ValueError('Sensor timing gate failed')
    k,extr,odo = setup_data
    m = motion(extr,pose(odo[tl]),pose(odo[tc]))
    return View(k['width_px'],k['height_px'],k['fx_px'],k['fy_px'],k['cx_px'],k['cy_px'],m)


def load_cloud(scene,timestamp):
    data = read_table(scene/'sensors/lidar'/f'{timestamp}.feather',['x','y','z'])
    return np.column_stack([data[c].to_numpy() for c in ('x','y','z')])


def image_path(scene,tc):
    return scene/'sensors/cameras'/CAM/f'{tc}.jpg'


def verify(scene, info):
    for name,(n,h) in info['files'].items():
        if not safe_file(name):
            raise ValueError('Unexpected input filename')
        f = scene/name
        if f.stat().st_size!=n or sha256(f.read_bytes()).hexdigest()!=h:
            raise ValueError('Checksum mismatch: '+name)
    if len(set(f['lidar'] for f in info['frames']))!=len(info['frames']):
        raise ValueError('Repeated sweep')
    for f in info['frames']:
        if f['ok'] and (f"sensors/lidar/{f['lidar']}.feather" not in info['files']
                or image_path(Path(),f['camera']).as_posix() not in info['files']):
            raise ValueError('Missing observation in manifest')


def process(sess,scene,info,after_frame=None,confirm=False):
    verify(scene,info)
    calib = setup(scene)
    predictions = []
    for t in info['frames']:
        if not t['ok']:
            continue
        tl,tc=t['lidar'],t['camera']
        view = view_at(calib,tl,tc)
        img = cv2.imdecode(np.frombuffer(image_path(scene,tc).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError('Invalid image')
        lidar = load_cloud(scene,tl)
        dets = cars(sess,img,view)
        output, cloud, _ = predict(dets,lidar,view)
        if confirm:
            from robust import revise
            output = revise(output,cloud)
        predictions.append((tl,tc,output))
        if after_frame:
            after_frame()
    # Point locations and 3D labels are never passed to the image detector.
    # Read annotations only after all depth predictions for the scene are fixed.
    gt_by_time = defaultdict(list)
    needed = {x[0] for x in predictions}
    for row in read_table(scene/META[3]).to_pylist():
        if row['timestamp_ns'] in needed:
            gt_by_time[row['timestamp_ns']].append(row)
    from fusion import project_cloud
    frames = []
    for tl,tc,det in predictions:
        view = view_at(calib,tl,tc)
        labels = reference(gt_by_time[tl],view)
        lidar = load_cloud(scene,tl)
        cloud,indices = project_cloud(lidar,view)
        res = score(det,labels,cloud,indices,lidar)
        frames.append(dict(lidar=tl,camera=tc,dt_ms=(tc-tl)/1e6,points=len(cloud),predictions=res,
                           labels=[dict(box=x['box'],depth=x['depth']) for x in labels]))
    return frames


def write(folder,name,data):
    folder.mkdir(exist_ok=True,parents=True)
    tmp = folder/(name+'.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':')),encoding='utf8')
    tmp.replace(folder/name)


def run(split,root=PRIVATE,out=Path('local'),after_frame=None):
    cv2.setNumThreads(1)
    pa.set_cpu_count(1)
    manifest = Path(split+'-manifest.json')
    spec = json.loads(manifest.read_text('utf8'))
    if spec['split']!=split or spec['partition']!=('train' if split=='pilot' else 'val'):
        raise ValueError('Unexpected partition')
    if split=='confirm':
        old = json.loads(Path('val-manifest.json').read_text('utf8'))
        if set(old['logs']) & set(spec['logs']) or len(spec['logs'])!=24:
            raise ValueError('Expected exactly 24 new logs')
    sess = load(root)
    results = dict(partition=spec['partition'],split=split,model_sha256=MODEL_SHA,
                   manifest_sha256=sha256(manifest.read_text('utf8').encode()).hexdigest(),
                   onnxruntime=ort.__version__,opencv=cv2.__version__,numpy=np.__version__,logs={})
    for i,(log,info) in enumerate(spec['logs'].items()):
        if len(log)!=36 or set(log)-set('0123456789abcdef-'):
            raise ValueError('Invalid log ID')
        frames = process(sess,root/spec['partition']/log,info,after_frame,split=='confirm')
        results['logs'][log] = dict(attempts=len(info['frames']), frames=frames)
        print(f'log {i+1}/{len(spec["logs"])}', len(frames),'frames',
              sum(len(f['predictions']) for f in frames),'detections',
              sum(len(f['labels']) for f in frames),'labels',
              sum('match' in p for f in frames for p in f['predictions']),'matched',flush=True)
    write(out,split+'-predictions.json',results)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['pilot','val','confirm'])
    p.add_argument('--cache',type=Path,default=PRIVATE)
    p.add_argument('--out',type=Path,default=Path('local'))
    p.add_argument('--rest-ms',type=float,default=0.)
    args = p.parse_args()
    run(args.split,args.cache,args.out,lambda:sleep(max(0,args.rest_ms/1000)))
