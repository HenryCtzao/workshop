"""Offline camera overlay. Verification uses full precision, display data are compressed."""
from argparse import ArgumentParser
from base64 import b64encode
from pathlib import Path
from time import sleep
import json

import cv2
import numpy as np
import pyarrow as pa

from acquire import PRIVATE
from evaluate import read, summarize
from fusion import points_in, project_cloud
from run import setup, verify, view_at, load_cloud, image_path


def encode(data):
    return b64encode(data).decode('ascii')


def dump(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')


def pack(frame, scene, calibration, i, j):
    tl,tc = frame['lidar'],frame['camera']
    view = view_at(calibration,tl,tc)
    img = cv2.imdecode(np.frombuffer(image_path(scene,tc).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    if img is None or img.shape[:2]!=(view.height,view.width):
        raise ValueError('Camera frame differs from calibration')
    # Only a presentation thumbnail. All metrics and detections use the original sensor data.
    small = cv2.resize(img,(930,round(930*view.height/view.width)),interpolation=cv2.INTER_AREA)
    success,jpeg = cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,86])
    if not success:
        raise ValueError('Thumbnail failed')
    pts,_ = project_cloud(load_cloud(scene,tl),view)
    if len(pts)!=frame['points']:
        raise ValueError('Cloud changed')
    keep = np.arange(len(pts))%5==0
    preds = []
    for p in frame['predictions']:
        ix = points_in(pts,p['box'],.6)
        keep[points_in(pts,p['box'])]=True
        if len(ix)!=p['n_center']:
            raise ValueError('Inconsistent center point count')
        depths = pts[ix,2]
        if len(ix)>=3 and abs(float(np.quantile(depths,.25))-p['central'])>1e-5:
            raise ValueError('Inconsistent central estimate')
        preds.append(dict(**p,sample=np.round(depths,3).tolist()))
    cloud = (np.rint(pts[keep]*[16,16,100]).clip(0,65535).astype('<u2')).tobytes()
    return dict(log=i,frame=j,w=view.width,h=view.height,gap=frame['dt_ms'],image=encode(jpeg),
                lidar=str(tl),labels=frame['labels'],detections=preds,n=len(pts),points=encode(cloud))


def gallery(data):
    """Three extreme examples and one typical matched case. Never use as the scoring sample."""
    items = [(i,j,p) for i,d in enumerate(data['logs'].values(),1)
             for j,f in enumerate(d['frames'],1)
             for p in f['predictions'] if 'match' in p]
    def error(t,k='central'):
        return abs(t[2][k]-t[2]['truth'])
    if not items:
        return set()
    target = np.median([error(t) for t in items])
    used = set()
    for key in [error, lambda t:error(t,'whole'), lambda t:error(t,'yaw')-error(t),
                lambda t:-abs(error(t)-target)]:
        if not items:
            break
        choice = max(items,key=key)[:2]
        used.add(choice)
        items=[x for x in items if x[:2]!=choice]
    return used


def build(root=PRIVATE,folder=Path('local'),after=None,full=False):
    cv2.setNumThreads(1)
    pa.set_cpu_count(1)
    split = 'val'
    data = read(split,folder)
    manifest = json.loads(Path('val-manifest.json').read_text('utf8'))
    metrics = summarize(data)
    if metrics != json.loads(Path('results.json').read_text('utf8')):
        raise ValueError('Refresh results.json before generating the viewer')
    template = Path('range.html.in').read_text('utf8')
    if template.count('/*REPLAY*/null')!=1:
        raise ValueError('Template mismatch')
    if template.count('/*CONFIRM*/null')!=1:
        raise ValueError('Confirmation template mismatch')
    confirmation = Path('confirmation.json')
    follow = None
    if confirmation.is_file():
        from robust import compare
        follow = json.loads(confirmation.read_text('utf8'))
        if follow != compare(read('confirm', folder)):
            raise ValueError('Refresh confirmation.json before generating the viewer')
    template = template.replace('/*CONFIRM*/null',dump(follow))
    prefix,suffix = template.split('/*REPLAY*/null')
    rows=[p for d in data['logs'].values() for f in d['frames']
          for p in f['predictions'] if 'match' in p]
    large={k:sum(abs(p[k]-p['truth'])>5 for p in rows) for k in ['camera','whole','central','yaw']}
    selected = gallery(data) if not full else None
    dest = folder/('range-full.html' if full else 'range.html')
    tmp = dest.with_suffix('.html.tmp')
    with tmp.open('w',encoding='utf8') as output:
        output.write(prefix+'{"metrics":'+dump(metrics)+',"big":'+dump(large)
                     +',"compact":'+dump(not full)+',"frames":[')
        n = 0
        for i,(log,d) in enumerate(data['logs'].items(),1):
            if selected is not None and not any(a==i for a,_ in selected):
                continue
            scene = root/data['partition']/log
            verify(scene,manifest['logs'][log])
            cal = setup(scene)
            for j,f in enumerate(d['frames'],1):
                if selected is not None and (i,j) not in selected:
                    continue
                one = pack(f,scene,cal,i,j)
                output.write((',' if n else '')+dump(one))
                n += 1
                if after:
                    after()
            print('Rendered log',i,n,'frames',flush=True)
        output.write(']}'+suffix)
    if n!=(len(selected) if selected is not None else metrics['overall']['frames']):
        raise ValueError('Viewer is incomplete')
    tmp.replace(dest)
    print(dest,dest.stat().st_size,'bytes')


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=Path('local'))
    p.add_argument('--cache',type=Path,default=PRIVATE)
    p.add_argument('--rest-ms',type=float,default=0.)
    p.add_argument('--full',action='store_true',help='Include all original discovery frames')
    args = p.parse_args()
    build(args.cache,args.folder,lambda:sleep(max(0,args.rest_ms/1000)),args.full)
