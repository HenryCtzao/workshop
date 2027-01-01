"""Detect and orient matched checkerboard points without using predicted calibration errors."""
from dataclasses import dataclass
import cv2
import numpy as np

COLS, ROWS = 9, 6
GRID = (COLS, ROWS)
N = COLS*ROWS


@dataclass(frozen=True)
class View:
    key: str
    left: np.ndarray
    right: np.ndarray
    size: tuple
    details: tuple = ()


def planar(pitch=1.):
    return (np.array([(x,y,0) for y in range(ROWS) for x in range(COLS)],
                     dtype=np.float64)*pitch)


def edges():
    ids = np.arange(N).reshape(ROWS, COLS)
    return np.concatenate([np.stack([ids[:,:-1].ravel(), ids[:,1:].ravel()], axis=1),
                           np.stack([ids[:-1,:].ravel(), ids[1:,:].ravel()], axis=1)])


def extract(data):
    image = cv2.imdecode(np.frombuffer(data,dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError('Unreadable image')
    for name, flags in [('SB', cv2.CALIB_CB_NORMALIZE_IMAGE),
                        ('SB exhaustive', cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE |
                         cv2.CALIB_CB_ACCURACY)]:
        ok, corners = cv2.findChessboardCornersSB(image, GRID, flags)
        if ok:
            return corners.reshape(N,2).astype('f8'), image.shape[::-1], name
    ok, corners = cv2.findChessboardCorners(image, GRID)
    if not ok:
        raise ValueError('Board not found')
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, .001)
    pts = cv2.cornerSubPix(image,corners,(5,5),(-1,-1),criteria)
    return pts.reshape(N,2).astype('f8'), image.shape[::-1], 'classic+subpixel'


def align(left,right):
    if (left.shape!=(N,2) or right.shape!=(N,2)
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError('Malformed grid')

    def axes(p):
        arr = p.reshape(ROWS,COLS,2)
        xy = np.stack([np.diff(arr,axis=i).mean((0,1)) for i in (1,0)])
        length = np.linalg.norm(xy,axis=1)
        if (length < .1).any() or abs(np.linalg.det(xy)) < .1*length.prod():
            raise ValueError('Degenerate board directions')
        return xy/length[:,None]

    cos = (axes(left)*axes(right)).sum(1)
    if np.all(cos>.5):
        return right, False
    if np.all(cos<-.5):
        return right[::-1].copy(), True
    raise ValueError('Inconsistent left/right corner order')


def detect(pairs):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2718)
    good, failures = [], {}
    for key, (a, b) in pairs.items():
        try:
            l, ls, la = extract(a)
            r, rs, ra = extract(b)
            if ls!=rs:
                raise ValueError('Mismatched left and right sizes')
            row, rev = align(l,r)
            good.append(View(str(key),l,row,ls,(la,ra,rev)))
        except (cv2.error,ValueError) as e:
            failures[str(key)]=str(e)
    return good, failures
