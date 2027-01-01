"""Create a self-contained, offline inspection viewer. Outputs contain licensed data."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from data import read_grid, partitions
from infer import read_model, predict_grid, decision
from metrics import dice_by_image


def encode(image, mask=False):
    if mask and not image.any():
        return ''
    if mask:
        image = image.astype(np.uint8)*255
        options = [cv2.IMWRITE_PNG_BILEVEL,1,cv2.IMWRITE_PNG_COMPRESSION,5]
    else:
        options = [cv2.IMWRITE_PNG_COMPRESSION,3]
    ok, buf = cv2.imencode('.png',image,options)
    if not ok:
        raise IOError('Cannot encode frame')
    return base64.b64encode(buf).decode('ascii')


def item(mask, score, threshold, peak, dice, pix):
    # Keep full precision for comparisons. Display rounding belongs in the UI.
    return dict(mask=encode(mask,True), score=float(score), threshold=float(threshold),
                peak=int(peak), pixels=int(mask.sum()), dice=float(dice), pixelCut=float(pix))


def cases(data, indices):
    return {int(i):dict(name=str(data['name'][i]),fold=int(data['fold'][i]),
                        gray=None, truth=None,
                        area=int(data['y'][i].sum()), models={}) for i in indices}


def previews(rows, data, full=False):
    """Keep every numerical decision. Illustrations are a deterministic subset."""
    if not rows:
        raise ValueError('Empty report')
    # Maximal errors first. For correct calls, prefer the least decisive ones.
    groups = {}
    for i,row in rows.items():
        positive = row['area'] > 0
        for name,model in row['models'].items():
            gap = model['score'] - model['threshold']
            key = name, positive, gap >= 0
            rank = (gap if positive else -gap, row['name'], i)
            if key not in groups or rank < groups[key]:
                groups[key] = rank
    keep = set(rows) if full else {rank[-1] for rank in groups.values()}
    for i,row in rows.items():
        if i in keep:
            row['gray'] = encode(data['x'][i])
            row['truth'] = encode(data['y'][i],True)
        else:
            for model in row['models'].values():
                model.pop('mask')
    return list(rows.values())


def development(folder,key,data,filename,full=False):
    # Validation uses the actual ORT application path. No held-out results are read.
    sess,cfg = read_model(folder/'deploy'/(filename+'.onnx'))
    ix = partitions(data,key,0)[1]
    rows = cases(data,ix)
    for i,row in rows.items():
        logits = predict_grid(sess,data['x'][i])
        r = decision(logits,cfg['cutoff'])
        mask = logits>=0
        dice = dice_by_image(mask[None],data['y'][i:i+1])[0]
        row['fold'] = 0
        row['models']['contrast'] = item(mask,r['score'],cfg['cutoff'],logits.argmax(),dice,0.)
    return previews(rows,data,full)


def heldout(folder,key,data,full=False):
    ids = np.arange(len(data['x'])) if key=='ksdd' else partitions(data,key,0)[2]
    rows = cases(data,ids)
    methods = ['contrast','gray','residual']
    if key=='ksdd2':
        methods.append('transfer')
    for fold in range(3 if key=='ksdd' else 1):
        test = partitions(data,key,fold)[2]
        for name in methods:
            seed = 0 if name=='residual' else 17
            src = folder/'evaluation'/f'{key}-{fold}-{name}-{seed}.npz'
            with np.load(src,allow_pickle=False) as f:
                if not np.array_equal(f['index'],test) or not np.array_equal(
                        f['truth'],data['y'][test].any((1,2))):
                    raise ValueError(f'Label or index mismatch: {src.name}')
                fields = {k:f[k] for k in ['masks','scores','peaks','dice','cutoff','pixel_cutoff']}
                for j,i in enumerate(test):
                    r = rows[int(i)]
                    r['fold'] = fold
                    mask = np.unpackbits(fields['masks'][j]).reshape(384,144)
                    r['models'][name] = item(mask,fields['scores'][j],fields['cutoff'],
                                             fields['peaks'][j],fields['dice'][j],fields['pixel_cutoff'])
    if not all(set(r['models'])==set(methods) for r in rows.values()):
        raise ValueError('Incomplete case table')
    return previews(rows,data,full)


def build(folder,stage,out,summary_file,full=False):
    cv2.setNumThreads(1)
    template = Path(__file__).with_name('viewer.html.in').read_text(encoding='utf8')
    summary = json.loads(summary_file.read_text(encoding='utf8')) if stage=='test' else None
    bundle = dict(stage=stage, datasets={}, summary=summary)
    for key in ('ksdd2','ksdd'):
        model = key+'-0-contrast-17'
        d = read_grid(folder,key)
        parity = json.loads((folder/'deploy'/(model+'-parity.json')).read_text(encoding='utf8'))
        if parity['model']!=model:
            raise ValueError('Unexpected model identity')
        rows = development(folder,key,d,model,full) if stage=='validation' else heldout(folder,key,d,full)
        del d
        bundle['datasets'][key] = dict(rows=rows, deployment=parity)
        print(key,stage,len(rows),flush=True)
    save_html(template,bundle,out)


def save_html(template,bundle,out):
    if template.count('/*BUNDLE*/null')!=1:
        raise ValueError('Template requires exactly one data marker')
    text = json.dumps(bundle,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    html = template.replace('/*BUNDLE*/null',text.replace('<',r'\u003c'))
    if out.suffix.lower() != '.html':
        raise ValueError('Use an HTML output filename')
    out.parent.mkdir(parents=True,exist_ok=True)
    temp = out.with_suffix('.html.tmp')
    temp.write_text(html,encoding='utf8')
    temp.replace(out)
    print(out, out.stat().st_size, 'bytes')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--stage',choices=('test','validation'),default='test')
    p.add_argument('--out',type=Path)
    p.add_argument('--full',action='store_true',help='Embed every image and mask (large files)')
    p.add_argument('--summary',type=Path,default=Path('results.json'))
    args = p.parse_args()
    name = 'inspection.html' if args.stage=='test' else 'validation.html'
    build(args.folder,args.stage,args.out or Path('local')/name,args.summary,args.full)
