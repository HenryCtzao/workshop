"""Audit a known collision between the two pinned archives before test scoring.

Every test input is reconstructed independently from the source. Unknown
duplicates, changed counts or mismatched labels are fatal. No file IDs or
image bytes are emitted into the aggregate audit.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json

import cv2
import numpy as np

from calibration import allocation
from prepare import source,read,decode,digest


def require(test,message):
    if not test:
        raise ValueError(message)


def lookup(train,test,y,labels):
    def sig(x):
        return hashlib.sha256(x.tobytes()).digest()
    index={sig(row):i for i,row in enumerate(train)}
    require(len(index)==len(train),'Training inputs must be distinct')
    seen=set()
    matches=[]
    for i,row in enumerate(test):
        h=sig(row)
        require(h not in seen,'Repeated test input')
        seen.add(h)
        if h in index:
            j=index[h]
            require(labels[i]==y[j] and np.array_equal(row,train[j]),'Label or pixel mismatch')
            matches.append((i,j))
    return matches


def membership(y,g,indices):
    obs=[]
    for seed in (42,43,44):
        split=allocation(y,g,seed)
        totals={k:len(set(ids).intersection(indices)) for k,ids in split.items()}
        obs.append(dict(seed=seed,**totals))
    return obs


def inspect(folder,download=False,ranges=False):
    cv2.setNumThreads(1)
    train,y,g=read(folder,'train')
    with source(folder,'test_labels',download) as archive:
        rows=list(csv.DictReader(io.StringIO(archive.read('GT-final_test.csv').decode('ascii')),delimiter=';'))
        gt={r['Filename']:int(r['ClassId']) for r in rows}
    require(len(rows)==len(gt)==12630 and set(gt.values())==set(range(43)),'Test labels')
    tmp=folder/'verified-test.tmp'
    test=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(12630,30,30,3))
    labels=np.empty(12630,dtype=np.int64)
    with source(folder,'test',download) as z:
        files=sorted(p for p in z.namelist() if p.endswith('.ppm'))
        require(len(files)==len(gt) and set(p.split('/')[-1] for p in files)==set(gt),'Test membership')
        for i,p in enumerate(files):
            test[i]=decode(z.read(p))
            labels[i]=gt[p.split('/')[-1]]
        matches=lookup(train,test,y,labels)
        tracks={int(g[j]) for _,j in matches}
        classes={int(y[j]) for _,j in matches}
        require(len(matches)==8 and len(tracks)==1 and classes=={14},'Unexpected overlap, stop before scoring')
        raw=pixels=0
        if ranges:
            from train_slice import selected_train
            require(digest(folder/'train.npy')=='0b9de4c788cd8202703a6151e1a07b68fe9115c225f750ccd7b79f733ecfde32',
                    'Partial access requires the previously verified full training cache')
        with (selected_train() if ranges else source(folder,'train',download)) as tr:
            names=sorted(n for n in tr.namelist() if n.endswith('.ppm'))
            require(len(names)==len(train),'Source count')
            for i,j in matches:
                a,b=tr.read(names[j]),z.read(files[i])
                require(np.array_equal(decode(a),train[j]) and np.array_equal(decode(b),test[i]),'Source mismatch')
                orig=lambda image:cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_COLOR)
                raw+=int(a==b)
                pixels+=int(np.array_equal(orig(a),orig(b)))
    require(raw==pixels==8,'Original file equality changed')
    details=membership(y,g,{j for _,j in matches})
    require([(a['isolated'],a['adjacent'],a['probe'],a['cal']) for a in details]==[(8,8,0,0),(0,2,2,0),(8,8,0,0)],'Unexpected split membership')
    test.flush()
    del test
    dest=folder/'test.npy'
    if dest.exists():
        require(digest(dest)==digest(tmp),'Existing cache disagrees with independent reconstruction')
    tmp.replace(dest)
    np.savez(folder/'test-ids.npz',y=labels,group=np.full(len(labels),-1,dtype=np.int64))
    stats=dict(stage='test',n=len(labels),classes=len(set(labels)),tracks=None,
               same_inputs=0,shared_with_train=len(matches),features_sha256=digest(dest),
               labels_sha256=digest(folder/'test-ids.npz'))
    (folder/'test-stats.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    audit=dict(train=len(train),test=len(labels),unique_train=len(train),unique_test=len(labels),
               same_input=len(matches),identical_source_files=raw,identical_original_rgb=pixels,
               training_tracks=len(tracks),class_ids=sorted(classes),membership=details,
               common_sensitivity_n=len(labels)-len(matches))
    return audit


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--download',action='store_true')
    p.add_argument('--out',type=Path,default=Path('overlap.json'))
    p.add_argument('--ranges',action='store_true',help='Re-check pinned spans if the full train ZIP was removed')
    args=p.parse_args()
    audit=inspect(args.folder,args.download,args.ranges)
    args.out.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print(audit)
