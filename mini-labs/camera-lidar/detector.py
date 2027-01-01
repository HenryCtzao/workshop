"""Inference only, using a pinned off-the-shelf YOLOX-S export from OpenCV Zoo."""
from hashlib import sha256
import cv2
import numpy as np
import onnxruntime as ort

from acquire import MODEL_FILE, MODEL_SHA
from fusion import clip, iou, area

RES = 640
CAR = 2


def load(folder):
    path = folder / MODEL_FILE
    if sha256(path.read_bytes()).hexdigest()!=MODEL_SHA:
        raise ValueError('Model digest mismatch')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])


def prepare(image):
    h,w = image.shape[:2]
    scale = RES / max(w,h)
    target = (int(w*scale),int(h*scale))
    resized = cv2.resize(image,target,interpolation=cv2.INTER_LINEAR)
    rgb = np.full((RES,RES,3),114,dtype=np.float32)
    rgb[:target[1],:target[0]] = resized[:,:,::-1]
    return np.ascontiguousarray(rgb.transpose(2,0,1)[None]), np.array([target[0]/w,target[1]/h])


def anchors():
    return np.array([(x,y,s) for s in (8,16,32)
                     for y in range(RES//s) for x in range(RES//s)], dtype='f4')


GRID = anchors()


def decode(row, scale, view):
    if row.shape!=(8400,85) or not np.isfinite(row).all():
        raise ValueError('Unexpected detector output')
    conf = row[:,4]*row[:,5+CAR]
    ids = np.flatnonzero((conf>=.30)&(row[:,5:].argmax(1)==CAR))
    keep = []
    for i in ids[np.argsort(-conf[ids],kind='stable')]:
        stride = GRID[i,2]
        middle = (row[i,:2]+GRID[i,:2])*stride/scale
        half = .5*np.exp(row[i,2:4])*stride/scale
        box = clip(np.r_[middle-half, middle+half],view)
        if area(box)>0 and all(iou(t['box'],box)<=.45 for t in keep):
            keep.append(dict(box=box,score=float(conf[i])))
    return keep


def cars(session, image, view):
    if image.shape!=(view.height,view.width,3):
        raise ValueError('Image and intrinsics do not match')
    tensor,scale = prepare(image)
    preds = session.run(['output'],{'images':tensor})[0][0]
    return decode(preds,scale,view)
