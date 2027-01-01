"""Compact provenance for the frozen CNNs. No image, weight or prediction values."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import json

import torch

from sign_eval import manifest


def fingerprint(file):
    state=torch.load(file,weights_only=True,map_location='cpu')
    h=hashlib.sha256()
    for name,x in sorted(state.items()):
        a=x.contiguous().numpy()
        h.update(json.dumps([name,str(a.dtype),list(a.shape)],separators=(',',':')).encode('ascii')+b'\n')
        h.update(a.tobytes())
    return h.hexdigest()


def export(folder):
    rows=[]
    for (seed,method,arm),(path,meta) in manifest(folder).items():
        if len(meta['loss'])!=12:
            raise ValueError('Expected the final epoch')
        rows.append(dict(seed=seed,method=method,arm=arm,training_loss=meta['loss'],
                         state_sha256=fingerprint(path/'weights.pt')))
    return dict(config=meta['config'],torch=meta['torch'],device=meta['device'],training=rows)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,default=Path('training.json'))
    args=p.parse_args()
    args.out.write_text(json.dumps(export(args.folder),indent=2,allow_nan=False)+'\n',encoding='utf8')
