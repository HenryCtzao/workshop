"""Score locked local artifacts. Keep individual decisions outside version control."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from data import read_grid, partitions
from fit import METHODS, SEEDS, path_for, config_hash
from metrics import scores_from_grid, dice_by_image, operating_point, summarize
from model import Inspector, score_map


def load_checkpoint(run, device='cpu'):
    info = json.loads((run/'training.json').read_text(encoding='utf8'))
    if info['config_hash'] != config_hash():
        raise ValueError(f'Model code and run configuration differ: {run.name}')
    net = Inspector(info['method'] == 'contrast')
    net.load_state_dict(torch.load(run/'best.pt', weights_only=True, map_location='cpu'))
    net.to(device=device, memory_format=torch.channels_last).eval()
    return net, info


def residual(x):
    # Contrast magnitude has no polarity preference.
    gray = x.astype('f4')
    z = (gray - gray.mean()) / max(5., float(gray.std()))
    return np.abs(z - cv2.blur(z, (9, 9), borderType=cv2.BORDER_REFLECT_101))


def calibrate_reference(data, valid):
    maps = np.stack([residual(data['x'][i]) for i in valid])
    target = data['y'][valid]
    pos = target.any(axis=(1, 2))
    cutoff = operating_point(scores_from_grid(maps), pos)
    candidates = np.arange(.5, 6.1, .25)
    mask_cutoff = max(candidates, key=lambda v:
                      dice_by_image(maps[pos] >= v, target[pos]).mean())
    return cutoff, float(mask_cutoff)


@torch.inference_mode()
def predict(frames, net=None, device='cpu'):
    if net is None:
        maps = np.stack([residual(im) for im in frames])
        return scores_from_grid(maps), maps
    x = torch.as_tensor(frames, device=device)[:,None].float()
    logits = net(x.contiguous(memory_format=torch.channels_last))
    return score_map(logits).cpu().numpy(), logits[:,0].cpu().numpy()


def evaluate_one(data, ids, net, cutoff, pixel_cutoff, device, alternatives=None):
    scores, dice, alternate, packed, peaks = [], [], [], [], []
    for j in range(0, len(ids), 8):
        ix = ids[j:j+8]
        score, maps = predict(data['x'][ix], net, device)
        if not np.isfinite(maps).all():
            raise FloatingPointError('Non-finite prediction')
        mask = maps >= pixel_cutoff
        target = data['y'][ix]
        scores.extend(score.tolist())
        dice.extend(dice_by_image(mask, target).tolist())
        if alternatives:
            labels = np.stack([alternatives.get(data['name'][k], data['y'][k]) for k in ix])
            alternate.extend(dice_by_image(mask, labels))
        peaks.extend(maps.reshape(len(ix), -1).argmax(1))
        packed.append(np.packbits(mask.reshape(len(ix), -1), axis=1))
    target = data['y'][ids].any(axis=(1, 2))
    results = summarize(scores, target, cutoff, dice)
    if alternatives:
        results['dice_alt'] = float(np.mean(np.array(alternate)[target]))
    return results, dict(index=ids, scores=scores, truth=target, dice=dice,
                         masks=np.concatenate(packed), peaks=peaks,
                         group=data['group'][ids], cutoff=cutoff, pixel_cutoff=pixel_cutoff)


def evaluation_plan(key):
    for fold in range(3 if key == 'ksdd' else 1):
        yield fold, 'residual', 0
        for seed in SEEDS:
            for name in METHODS:
                yield fold, name, seed
        if key == 'ksdd2':
            yield fold, 'transfer', SEEDS[0]


def evaluate(args):
    rows = []
    folder = args.folder
    cache = folder/'evaluation'
    cache.mkdir(exist_ok=True)
    for key in ('ksdd','ksdd2'):
        data = read_grid(folder, key)
        alternatives = {}
        if key == 'ksdd':
            with np.load(folder/'alternate.npz', allow_pickle=False) as alt:
                alternatives = dict(zip(alt['names'], alt['masks']))
        for fold, method, seed in evaluation_plan(key):
            _, valid, test = partitions(data, key, fold)
            if method == 'residual':
                net = None
                cutoff, pixel_cutoff = calibrate_reference(data, valid)
            else:
                if method == 'transfer':
                    source = path_for(folder, 'ksdd', 0, 'contrast', seed)
                else:
                    source = path_for(folder, key, fold, method, seed)
                net, meta = load_checkpoint(source, args.device)
                cutoff, pixel_cutoff = meta['cutoff'], 0.
            result, raw = evaluate_one(data, test, net, cutoff, pixel_cutoff, args.device, alternatives)
            row = dict(dataset=key, fold=fold, method=method, seed=seed, threshold=cutoff,
                       pixel_threshold=pixel_cutoff, **result)
            if net is not None:
                row.update(epoch=meta['best_epoch'], validation_ap=meta['history'][meta['best_epoch']-1]['val_ap'])
            rows.append(row)
            np.savez_compressed(cache/f'{key}-{fold}-{method}-{seed}.npz', **raw)
            print(key, fold, method, seed, 'AP %.4f Dice %.4f FP %d FN %d' %
                  (result['ap'], result['dice_positive'], result['fp'], result['fn']), flush=True)
        del data
    (cache/'rows.json').write_text(json.dumps(rows, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', default=2, type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    evaluate(args)
