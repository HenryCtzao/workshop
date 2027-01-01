"""Pinned GTSRB archives. Cache train or test separately without extracting files."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import urllib.request
import zipfile

import cv2
import numpy as np

from audit import SHA
BASE='https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/'
ARCHIVES={'train':('GTSRB_Final_Training_Images.zip',SHA),
          'test':('GTSRB_Final_Test_Images.zip','48ba6fab7e877eb64eaf8de99035b0aaecfbc279bee23e35deca4ac1d0a837fa'),
          'test_labels':('GTSRB_Final_Test_GT.zip','f94e5a7614d75845c74c04ddb26b8796b9e483f43541dd95dd5b726504e16d6d')}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def source(folder,key,download):
    name,checksum=ARCHIVES[key]
    path=folder/name
    if download and not path.exists():
        tmp=path.with_suffix('.tmp')
        with urllib.request.urlopen(BASE+name,timeout=150) as src,tmp.open('wb') as sink:
            while chunk:=src.read(512*1024):
                sink.write(chunk)
        if digest(tmp)!=checksum:
            raise ValueError('Incomplete or changed archive: '+name)
        tmp.replace(path)
    if digest(path)!=checksum:
        raise ValueError('Unexpected archive: '+name)
    return zipfile.ZipFile(path)


def decode(raw):
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Unreadable RGB image')
    return cv2.resize(image,(30,30),interpolation=cv2.INTER_AREA)[:,:,::-1]


def prepare(folder,stage,download=False):
    cv2.setNumThreads(1)
    folder.mkdir(exist_ok=True,parents=True)
    truth={}
    if stage=='test':
        with source(folder,'test_labels',download) as gt:
            reader=csv.DictReader(io.StringIO(gt.read('GT-final_test.csv').decode('ascii')),delimiter=';')
            for row in reader:
                name=row['Filename']
                if name in truth:raise ValueError('Duplicate truth row')
                truth[name]=int(row['ClassId'])
    seen={}
    tracks={}
    matches=0
    count=39209 if stage=='train' else 12630
    with source(folder,stage,download) as archive:
        names=sorted(n for n in archive.namelist() if n.endswith('.ppm'))
        if len(names)!=count or len(set(names))!=count:
            raise ValueError('Dataset size changed')
        if stage=='test' and set(truth)!={n.split('/')[-1] for n in names}:
            raise ValueError('Unmatched test annotations')
        dest=folder/(stage+'.npy')
        grid=np.lib.format.open_memmap(dest.with_suffix('.tmp'),mode='w+',dtype='u1',shape=(count,30,30,3))
        y=np.empty(count,dtype=np.int64)
        group=np.full(count,-1,dtype=np.int64)
        for i,path in enumerate(names):
            x=decode(archive.read(path))
            if stage=='train':
                y[i]=int(path.split('/')[-2])
                group[i]=tracks.setdefault(path.rsplit('_',1)[0],len(tracks))
            else:
                y[i]=truth[path.split('/')[-1]]
            sig=hashlib.sha256(x.tobytes()).digest()
            if sig in seen:
                j=seen[sig]
                if stage=='train' and group[j]!=group[i]:
                    raise ValueError('Repeated model input across tracks. Audit before training.')
                matches+=1
            seen[sig]=i
            grid[i]=x
        grid.flush()
        del grid
    if set(y)!=set(range(43)):
        raise ValueError('Missing class')
    dest.with_suffix('.tmp').replace(dest)
    if stage=='train':
        if len(tracks)!=1307 or Counter(Counter(group).values())!={30:1306,29:1}:
            raise ValueError('Unrecognized training tracks')
        cross=None
        (folder/'train-input-hashes.bin').write_bytes(b''.join(sorted(seen)))
    else:
        raw=(folder/'train-input-hashes.bin').read_bytes()
        train=set(raw[i:i+32] for i in range(0,len(raw),32))
        cross=len(train.intersection(seen))
        if cross:raise ValueError('Repeated train/test inputs. Audit before reporting.')
    np.savez(folder/(stage+'-ids.npz'),y=y,group=group)
    stats=dict(stage=stage,n=count,classes=len(set(y)),tracks=len(tracks) if tracks else None,
               same_inputs=matches,shared_with_train=cross,features_sha256=digest(dest),
               labels_sha256=digest(folder/(stage+'-ids.npz')))
    (folder/(stage+'-stats.json')).write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(stats)


def read(folder,stage):
    path=folder/(stage+'.npy')
    ids=folder/(stage+'-ids.npz')
    stats=json.loads((folder/(stage+'-stats.json')).read_text(encoding='utf8'))
    if digest(path)!=stats['features_sha256'] or digest(ids)!=stats['labels_sha256']:
        raise ValueError('Cache changed. Rerun prepare.py.')
    x=np.load(path,allow_pickle=False,mmap_mode='r')
    with np.load(ids,allow_pickle=False) as d:
        return x,d['y'],d['group']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--stage',required=True,choices=['train','test'])
    p.add_argument('--download',action='store_true')
    args=p.parse_args()
    prepare(args.folder,args.stage,args.download)
