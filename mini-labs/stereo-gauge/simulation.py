"""Paired known-depth experiment. All coordinates here are synthetic millimeters."""
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np

from corners import View, planar
from stereo import Rig, fit, measure, write

PITCH = 24.
SIZE = (960, 720)
SEEDS = tuple(range(1701,1721))
MODES = ('front','diverse')


def ground_truth():
    left = np.array([[815.,0,476],[0,814.,357],[0,0,1]])
    right = np.array([[819.,0,482.],[0,816.,363.],[0,0,1]])
    r = cv2.Rodrigues(np.array([.004,-.012,.002]))[0]
    return Rig(SIZE,(left,np.array([-.18,.04,0.,0.,0.])),
               (right,np.array([-.16,.035,0.,0.,0.])), r,
               np.array([[-95.],[0.],[0.]]),0.,())


def project(points, camera):
    k, d = camera
    return cv2.projectPoints(points,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)


def examples(seed, group, n, sigma=.25):
    """The two training designs share random numbers, noise and independent test views."""
    if group not in (*MODES, 'test'):
        raise ValueError('Invalid pose group')
    rng = np.random.default_rng([seed,int(group=='test')])
    rig = ground_truth()
    obj = planar(PITCH)
    obj -= obj.mean(0)
    for i in range(n):
        u = rng.uniform(-1.,1.,6)
        if group == 'front':
            rot = u[:3]*[.035,.035,.12]
            center = u[3:]*[35,30,20] + [48,0,890]
        elif group == 'diverse':
            rot = u[:3]*[.55,.55,.48]
            center = u[3:]*[140,100,190] + [48,0,920]
        else:
            rot = u[:3]*[.45,.45,.36]
            center = u[3:]*[120,90,150] + [48,0,900]
        xyz = obj @ cv2.Rodrigues(rot)[0].T + center
        other = xyz @ rig.rotation.T + rig.translation.ravel()
        uv = np.stack([project(xyz,rig.left), project(other,rig.right)])
        uv += rng.normal(0.,sigma,uv.shape)
        if not (np.all((uv>=0)&(uv<SIZE)) and min(xyz[:,2])>0 and min(other[:,2])>0):
            raise ValueError('Point out of view')
        yield View(f'{group}-{seed}-{i}',uv[0],uv[1],SIZE),xyz


def trial(seed,mode,probe):
    train = [view for view,_ in examples(seed,mode,12)]
    rig = None
    try:
        rig = fit(train,'radial2',PITCH)
        rows = [measure(rig,v,PITCH,truth)[0] for v,truth in probe]
        return dict(seed=seed,rms_fit_px=rig.rms, fitted_baseline_mm=float(np.linalg.norm(rig.translation)),
                    median_depth_mm=float(np.median([r['median_depth_mm'] for r in rows])),
                    median_edge_pct=float(np.median([r['median_edge_pct'] for r in rows])))
    except (ValueError,cv2.error,np.linalg.LinAlgError) as ex:
        print(seed,mode,type(ex).__name__,str(ex)[:140])
        err = dict(seed=seed,error=str(ex) if type(ex)==ValueError else type(ex).__name__)
        if rig is not None:
            err.update(rms_fit_px=rig.rms, fitted_baseline_mm=float(np.linalg.norm(rig.translation)))
        return err


def describe(trials):
    complete = [i for i in trials if not any('error' in i[k] for k in MODES)]
    stats = {}
    for k in MODES:
        v = [i[k] for i in trials if 'error' not in i[k]]
        failed = [i[k]['error'] for i in trials if 'error' in i[k]]
        stats[k] = dict(valid=len(v), failures={err:failed.count(err) for err in sorted(set(failed))})
        rms = [i[k]['rms_fit_px'] for i in trials if 'rms_fit_px' in i[k]]
        if rms:
            stats[k]['rms_all_fits_px'] = float(np.median(rms))
        if v:
            for key in ('median_depth_mm','median_edge_pct','rms_fit_px','fitted_baseline_mm'):
                stats[k][key] = float(np.median([x[key] for x in v]))
    if complete:
        delta = np.array([t['front']['median_depth_mm']-t['diverse']['median_depth_mm']
                          for t in complete])
        rng = np.random.default_rng(731)
        z = np.median(rng.choice(delta,(2000,len(delta)),replace=True),axis=1)
        stats['paired'] = dict(complete=len(complete), diverse_wins=int((delta>0).sum()),
                               median_depth_reduction_mm=float(np.median(delta)),
                               percentile_95_mm=np.percentile(z,[2.5,97.5]).tolist(), resamples=2000)
    return stats


def run():
    cv2.setNumThreads(1)
    rows = []
    for seed in SEEDS:
        probe = list(examples(seed,'test',6))
        rows.append({mode:trial(seed,mode,probe) for mode in MODES})
        print('seed',seed,flush=True)
    return dict(unit='synthetic millimeters', baseline_mm=95., pitch_mm=PITCH,
                training_pairs=12, heldout_pairs=6, noise_sd_px=.25,
                seeds=list(SEEDS),summary=describe(rows),trials=rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('simulation.json'))
    args = parser.parse_args()
    data = run()
    write(args.out,data)
    print(data['summary'])
