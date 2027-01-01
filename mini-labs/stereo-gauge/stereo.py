"""Whole-view cross validation of stereo geometry on sparse corresponding corners."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from corners import N, detect, edges, planar
from images import collect

FLAGS = {
    'pinhole': cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3,
    'radial2': cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3,
    'standard5': 0
}
STOP = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 70, 1e-9)


@dataclass(frozen=True)
class Rig:
    size: tuple
    left: tuple
    right: tuple
    rotation: np.ndarray
    translation: np.ndarray
    rms: float
    fit_keys: tuple


def fit(views, mode='radial2', pitch=1.):
    if len(views)<4 or len(set(v.size for v in views))!=1:
        raise ValueError('Need four or more views of the same size')
    if len({v.key for v in views})!=len(views):
        raise ValueError('Repeated view')
    if mode not in FLAGS or not (0 < pitch < np.inf):
        raise ValueError('Unknown model or invalid pitch')
    size = views[0].size
    world = [planar(pitch).astype('f4') for _ in views]
    left = [np.ascontiguousarray(v.left,dtype='f4') for v in views]
    right = [np.ascontiguousarray(v.right,dtype='f4') for v in views]
    if any(a.shape!=(N,2) or not np.isfinite(a).all() for a in left+right):
        raise ValueError('Malformed image points')
    opts = dict(flags=FLAGS[mode] | cv2.CALIB_USE_LU, criteria=STOP)
    _, kl, dl, *_ = cv2.calibrateCamera(world,left,size,None,None,**opts)
    _, kr, dr, *_ = cv2.calibrateCamera(world,right,size,None,None,**opts)
    rms, kl, dl, kr, dr, rotation, translation, _, _ = cv2.stereoCalibrate(
        world,left,right,kl,dl,kr,dr,size,
        flags=cv2.CALIB_FIX_INTRINSIC | cv2.CALIB_USE_LU, criteria=STOP)
    if (any(not np.isfinite(a).all() for a in (kl,dl,kr,dr,rotation,translation,rms))
            or min(kl[0,0],kl[1,1],kr[0,0],kr[1,1])<=0 or np.linalg.norm(translation)<1e-9):
        raise ValueError('Invalid calibration')
    return Rig(size, (kl,dl), (kr,dr), rotation,translation,float(rms),
               tuple(v.key for v in views))


def rectify(rig, view, focal=500.):
    if view.key in rig.fit_keys:
        raise ValueError('Evaluation view was used for fitting')
    if rig.size!=view.size or not np.isfinite(focal) or focal<=0:
        raise ValueError('Bad rectification inputs')
    kl, dl = rig.left
    kr, dr = rig.right
    r1,r2,*_ = cv2.stereoRectify(kl,dl,kr,dr,rig.size,rig.rotation,rig.translation,
                                flags=cv2.CALIB_ZERO_DISPARITY)
    t = r2@rig.translation.reshape(3,1)
    if abs(t[0,0]) < 1e-9 or np.linalg.norm(t[1:]) > 1e-6*abs(t[0,0]):
        raise ValueError('Only horizontal rectification is supported')
    w,h = rig.size
    shared = np.array([[focal,0,(w-1)/2],[0,focal,(h-1)/2],[0,0,1]],'f8')
    a = cv2.undistortPoints(view.left.reshape(-1,1,2),kl,dl,R=r1,P=shared).reshape(-1,2)
    b = cv2.undistortPoints(view.right.reshape(-1,1,2),kr,dr,R=r2,P=shared).reshape(-1,2)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Nonfinite corrected point')
    p1 = shared @ np.c_[np.eye(3), np.zeros(3)]
    p2 = shared @ np.c_[np.eye(3), t]
    homogeneous = cv2.triangulatePoints(p1,p2,a.T,b.T)
    if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[3]) < 1e-10):
        raise ValueError('Infinite or invalid triangulation')
    rectified = (homogeneous[:3]/homogeneous[3]).T
    xyz = rectified @ r1
    xyz_right = xyz @ rig.rotation.T + rig.translation.reshape(1,3)
    if np.min(xyz[:,2])<=0 or np.min(xyz_right[:,2])<=0:
        raise ValueError('Points behind a camera')
    return a,b,xyz


def measure(rig, view, pitch=1., truth=None):
    a,b,xyz = rectify(rig,view)
    delta = np.abs(a[:,1]-b[:,1])
    e = edges()
    length = np.linalg.norm(xyz[e[:,0]]-xyz[e[:,1]], axis=1)
    err = np.abs(length/pitch-1)*100.
    center = xyz-xyz.mean(axis=0)
    normal = np.linalg.svd(center, full_matrices=False)[2][-1]
    report = dict(key=view.key, views_fit=len(rig.fit_keys), rms_fit_px=rig.rms,
                  median_vertical_px=float(np.median(delta)), p95_vertical_px=float(np.percentile(delta,95)),
                  median_edge_pct=float(np.median(err)), p95_edge_pct=float(np.percentile(err,95)),
                  max_edge_pct=float(np.max(err)), fitted_baseline=float(np.linalg.norm(rig.translation)),
                  plane_rms_in_squares=float(np.sqrt(np.mean((center@normal)**2))/pitch))
    if truth is not None:
        report['median_depth_mm'] = float(np.median(np.abs(xyz[:,2]-truth[:,2])))
    private = dict(left_rect=a.round(4).tolist(),right_rect=b.round(4).tolist(),
                   length=length.round(6).tolist(), xyz=xyz.round(5).tolist())
    return report, private


def reduce_rows(rows):
    valid = [r for r in rows if 'error' not in r]
    r = dict(valid=len(valid), attempted=len(rows))
    if valid:
        for name in ('median_edge_pct','p95_edge_pct','median_vertical_px',
                     'p95_vertical_px','rms_fit_px','fitted_baseline','plane_rms_in_squares'):
            r[name] = float(np.median([o[name] for o in valid]))
        worst = max(valid,key=lambda o:o['median_edge_pct'])
        r.update(worst_view=worst['key'], worst_median_edge_pct=worst['median_edge_pct'])
    return r


def experiment(folder):
    views, failures = detect(collect(folder))
    if len(views)<5:
        raise ValueError('At least five detected pairs required')
    record = dict(opencv=cv2.__version__, numpy=np.__version__, unit='one grid square',
                  pairs_detected=len(views), detection_failures=failures,
                  details={v.key:v.details for v in views}, corners=N, edges=len(edges()),
                  summary={}, folds={}, focal_px=500)
    private = {v.key:dict(left=v.left.round(4).tolist(),right=v.right.round(4).tolist(),
                          size=v.size, methods={}) for v in views}
    for mode in FLAGS:
        rows = []
        for v in views:
            try:
                rig = fit([u for u in views if u.key != v.key], mode)
                row, aux = measure(rig, v)
                private[v.key]['methods'][mode] = dict(**row, **aux)
                rows.append(row)
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                rows.append(dict(key=v.key,error=type(exc).__name__))
                print(mode, v.key, str(exc)[:100])
        record['folds'][mode] = rows
        record['summary'][mode] = reduce_rows(rows)
    return record, private


def write(path, data, indent=2):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,indent=indent,allow_nan=False)+'\n',encoding='utf8')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--images', type=Path, default=Path('local/images'))
    p.add_argument('--out', type=Path, default=Path('results.json'))
    p.add_argument('--details', type=Path, default=Path('local/geometry.json'))
    p.add_argument('--reference',action='store_true',help='Disable optimized OpenCV paths for the sensitivity check')
    args = p.parse_args()
    if args.reference:
        cv2.setUseOptimized(False)
    stats, local = experiment(args.images)
    write(args.out,stats)
    write(args.details,local,None)
    print(json.dumps(stats['summary'],indent=2))
