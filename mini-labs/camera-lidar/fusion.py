"""Sparse camera and LiDAR range estimation. All boxes use continuous xyxy coordinates."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class View:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    cam_from_ego: np.ndarray


def pose(row):
    # AV2 stores qw first. SciPy expects it last.
    quat = np.array([row['q'+a] for a in 'xyzw'], dtype=np.float64)
    if not np.isclose(np.linalg.norm(quat),1.,atol=1e-4):
        raise ValueError('Non-unit orientation')
    m = np.eye(4)
    m[:3,:3] = Rotation.from_quat(quat).as_matrix()
    m[:3,3] = [row['t'+a+'_m'] for a in 'xyz']
    if not np.isfinite(m).all():
        raise ValueError('Nonfinite pose')
    return m


def motion(ego_from_cam, city_from_lidar_ego, city_from_camera_ego):
    return np.linalg.inv(ego_from_cam) @ np.linalg.inv(city_from_camera_ego) @ city_from_lidar_ego


def transform(points, matrix):
    return points@matrix[:3,:3].T + matrix[:3,3]


def project(xyz, view):
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all() or (xyz[:,2]<=0).any():
        raise ValueError('Expected finite camera points with positive depth')
    return xyz[:,:2]/xyz[:,2:] * [view.fx,view.fy] + [view.cx,view.cy]


def project_cloud(points, view, offset=False):
    # A synthetic 1 degree horizontal change is applied to the projection only.
    xyz = transform(points,view.cam_from_ego)
    if offset:
        xyz = xyz @ Rotation.from_euler('y',1.,degrees=True).as_matrix().T
    pos = np.flatnonzero(np.isfinite(xyz).all(1) & (xyz[:,2]>.05))
    uv = project(xyz[pos],view)
    keep = np.all((uv>=0)&(uv<[view.width,view.height]),axis=1)
    return np.c_[uv[keep],xyz[pos[keep],2]], pos[keep]


def area(box):
    w,h = np.maximum(0,np.asarray(box[2:])-box[:2])
    return float(w*h)


def intersection(a,b):
    return area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])


def iou(a,b):
    overlap = intersection(a,b)
    return overlap/max(area(a)+area(b)-overlap,1e-12)


def clip(b,view):
    bounds = np.array([view.width,view.height]*2)
    return np.clip(b,0,bounds).astype(float).tolist()


def points_in(points,box,fraction=1.):
    if not (0 < fraction<=1.) or not area(box):
        raise ValueError('Invalid area or retained fraction')
    a,b = np.split(np.asarray(box,dtype=float),2)
    half = (b-a)*(.5*fraction)
    return np.flatnonzero((np.abs(points[:,:2]-(a+b)*.5)<=half).all(1))


def ranges(box, view, full, shifted):
    if area(box)<=0:
        raise ValueError('Invalid box')
    mono = float(view.fy*1.55/(box[3]-box[1]))
    indices = points_in(full,box,.60)
    base = points_in(full,box)
    bad = points_in(shifted,box,.60)

    def estimate(arr,ix,q):
        return float(np.quantile(arr[ix,2],q)) if len(ix)>=3 else mono

    return dict(camera=mono,whole=estimate(full,base,.5),central=estimate(full,indices,.25),
                yaw=estimate(shifted,bad,.25), n_full=len(base), n_center=len(indices),
                n_shifted=len(bad))


def predict(detections,points,view):
    full,index = project_cloud(points, view)
    shifted,_ = project_cloud(points, view, True)
    return [dict(**det,**ranges(det['box'],view,full,shifted)) for det in detections],full,index


def reference(rows, view):
    """Only called after prediction. The target is minimum camera-z of the eight corners."""
    labels = []
    signs = np.array(list(product((-1.,1.),repeat=3)))
    for row in rows:
        if row['category'] != 'REGULAR_VEHICLE':
            continue
        dims = np.array([row[k+'_m'] for k in ('length','width','height')])
        m = pose(row)
        to_cam = view.cam_from_ego@m
        if not (3<=to_cam[2,3]<=65):
            continue
        corners = transform(signs*dims*.5,to_cam)
        if corners[:,2].min() <= 0:
            continue
        uv = project(corners,view)
        bb = np.r_[uv.min(0),uv.max(0)]
        cut = clip(bb,view)
        if min(cut[2]-cut[0],cut[3]-cut[1])<18 or area(cut)<.8*area(bb):
            continue
        labels.append(dict(box=cut, depth=float(corners[:,2].min()),
                           obj_from_ego=np.linalg.inv(m), dims=dims))
    return labels


def assign(dets, gt):
    available = set(range(len(gt)))
    pairs = {}
    for i in sorted(range(len(dets)), key=lambda j:-dets[j]['score']):
        if not available:
            break
        overlap,neg = max((iou(dets[i]['box'],gt[j]['box']),-j) for j in available)
        if overlap>=.5:
            pairs[i] = (-neg, overlap)
            available.remove(-neg)
    return pairs


def score(pred, gt, full, index, points):
    pairs = assign(pred,gt)
    out = []
    for i,det in enumerate(pred):
        row = dict(det)
        if i in pairs:
            j,overlap = pairs[i]
            label = gt[j]
            sample = points_in(full,row['box'],.60)
            if len(sample)!=row['n_center']:
                raise ValueError('Point sample mismatch')
            relative = transform(points[index[sample]],label['obj_from_ego'])
            inside = (np.abs(relative)<=label['dims']*.5+.25).all(axis=1)
            row.update(match=j, truth=label['depth'], iou=float(overlap), inliers=int(inside.sum()))
        out.append(row)
    return out
