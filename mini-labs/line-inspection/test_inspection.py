"""Unit checks never need downloads. Set INSPECTION_CACHE for optional local checks."""
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pytest
from sklearn.metrics import average_precision_score
import torch

from benchmark import evaluate_one, residual, predict
from data import partitions, read_grid, check_file
from fit import batches
from infer import prepare, decision, read_model, predict_grid
from metrics import operating_point, dice_by_image, scores_from_grid, summarize
from model import Inspector, features, score_map, loss_fn
from summary import aggregate, group_weights, weighted_aps
import native


torch.set_num_threads(1)
cv2.setNumThreads(1)


def test_minimum_cost_and_ties():
    assert operating_point([2,1,1,0],[1,1,0,0]) == 1
    # Same cost for all-positive and all-negative. Prefer no missed defects.
    assert operating_point([0]*6,[1]+[0]*5) == 0
    # More false positives than a single miss costs. Need a strict no-alarm sentinel.
    cut = operating_point(np.ones(7, dtype='f4'),[1]+[0]*6)
    assert cut > 1.
    result = summarize(np.ones(7,dtype='f4'),[1]+[0]*6,cut,[0]*7)
    assert (result['fp'],result['fn'],result['cost']) == (0,1,5)


@pytest.mark.parametrize('s,y', [([],[]),([.3],[1]),([1,2],[0,2]),
                                 ([.2,np.nan],[1,0]),([1,2],[1])])
def test_invalid_cutoffs(s,y):
    with pytest.raises(ValueError):
        operating_point(s,y)


def test_weighted_ap_matches_reference():
    rng = np.random.default_rng(23)
    y = np.tile([0,1,0], 15)
    s = rng.integers(-2,3,len(y)).astype(float)
    w = group_weights(np.repeat(np.arange(15),3), 266,rng)
    assert np.array_equal(w[:,::3],w[:,2::3])
    assert (w.sum(axis=1)==45).all()
    ref = [average_precision_score(y,s,sample_weight=row) for row in w]
    np.testing.assert_allclose(ref,weighted_aps(y,s,w),rtol=0,atol=1e-12)
    zero = (y==0).astype(int)[None,:]
    assert np.isnan(weighted_aps(y,s,zero)[0])


def test_fold_weighting():
    rows = [dict(seed=17,ap=.4,n=4,tp=1,fp=1,tn=2,fn=0,cost=1,dice_positive=.1),
            dict(seed=17,ap=.6,n=9,tp=2,fp=1,tn=5,fn=1,cost=6,dice_positive=.9)]
    r = aggregate(rows)['mean']
    assert (r['ap'],r['n'],r['recall'],r['cost'])==(.5,13,.75,7)
    assert r['dice_positive']==pytest.approx(.7)


def test_disjoint_by_part():
    part = np.repeat(np.arange(30),4)
    d = dict(fold=part%3, group=part)
    test_parts = []
    for i in range(3):
        tr, val, te = partitions(d,'ksdd',i)
        assert len(val)==28 and len(tr)==52 and len(te)==40
        assert not set(part[tr]) & set(part[val])
        assert not set(part[te]) & set(part[val])
        assert not set(part[tr]) & set(part[te])
        test_parts.extend(te)
    np.testing.assert_array_equal(np.sort(test_parts), np.arange(len(part)))


def test_ksdd2_blocks_and_protection():
    d = dict(fold=np.array([0,0,0,0,1,1]), group=np.array(['20','30','40','59','141','102']))
    tr,val,te = partitions(d,'ksdd2',0)
    np.testing.assert_array_equal([tr,val,te], [[0,1],[2,3],[4,5]])
    d['group'][0] = '141'
    with pytest.raises(ValueError):
        partitions(d,'ksdd2',0)


def test_thresholding_and_grid():
    x = np.arange(48, dtype='f4').reshape(1,6,8)
    assert scores_from_grid(x)[0] == score_map(torch.tensor(x)).item() == 35.5
    p = np.array([[[1,0]],[[0,0]],[[1,1]]])
    g = np.array([[[0,1]],[[0,0]],[[1,0]]])
    np.testing.assert_allclose(dice_by_image(p,g),[0,1,2/3])
    with pytest.raises(ValueError):
        dice_by_image(p,g[:2])


def test_constant_tile_and_features():
    x = torch.full((1,1,32,24),7.)
    for flag in (True,False):
        assert features(x,flag).abs().max().item()==0
    x[0,0,12,10]=90
    z = features(x,True)
    assert z[0,1,12,10] > 0 and z[0,1,12,11] < 0
    assert features(x,False)[:,1].abs().max()==0
    assert residual(np.full((40,24),90,dtype='u1')).max()==0


@pytest.mark.parametrize('flag',[False,True])
def test_network_and_gradients(flag):
    torch.manual_seed(5)
    model = Inspector(flag)
    assert sum(p.numel() for p in model.parameters()) == 96985
    x = torch.rand(3,1,32,24)*255
    for positives in (0,2):
        y = torch.zeros_like(x)
        y[:positives,0,2:5,3]=1
        logits = model(x)
        assert logits.shape==x.shape
        loss_fn(logits,y).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        model.zero_grad(set_to_none=True)


def test_sampling_replacement():
    ids = batches([2,7],[9,10],10,np.random.default_rng(7),'cpu').numpy()
    assert ids.shape == (10,12) and np.isin(ids[:,:4],[2,7]).all()
    assert np.isin(ids[:,4:],[9,10]).all()


def test_cache_pack_roundtrip():
    x = np.random.default_rng(1).integers(0,256,(11,24,32),dtype='u1')
    y = (x>247).astype('u1')
    y[::2]=0
    d = dict(x=x,y=y,group=np.arange(len(x)),name=np.arange(len(x)))
    ix = np.arange(len(x))[::-1].copy()
    row,raw = evaluate_one(d,ix,None,2.,1.,'cpu',{1:y[1]})
    assert row['n']==11 and row['dice_alt']==row['dice_positive']
    scores,maps = predict(x[ix])
    np.testing.assert_array_equal(scores,raw['scores'])
    np.testing.assert_array_equal(np.unpackbits(raw['masks'],axis=1).reshape(y.shape),maps>=1.)


def test_frame_and_review_policy():
    raw = np.full((16,23,3),90,dtype='u1')
    frame = prepare(cv2.imencode('.png',raw)[1].tobytes())
    assert frame.shape==(384,144) and np.all(frame==90)
    g = np.zeros_like(frame,dtype='f4')
    g[:2,:12]=1.
    assert decision(g,1.)['alarm'] and decision(g,1.)['review']
    assert decision(g,1.001)['review'] and not decision(g,1.001)['alarm']
    assert not decision(g,1.005)['review']
    g[3,1]=np.nan
    with pytest.raises(ValueError): decision(g,1.)
    with pytest.raises(ValueError): prepare(b'invalid image')


def test_wrong_checksum(tmp_path):
    x = tmp_path/'archive.zip'
    x.write_bytes(b'incomplete')
    with pytest.raises(ValueError): check_file(x,'a'*64)


CACHE = os.getenv('INSPECTION_CACHE')
local = pytest.mark.skipif(not CACHE,reason='requires a prepared local research cache')


@local
def test_real_partition_counts():
    expected = {'ksdd': [[(192,25),(56,7),(135,18)], [(191,25),(56,7),(136,18)],
                         [(215,28),(56,8),(112,14)]],
                'ksdd2': [[(1871,185),(460,61),(1004,110)]]}
    for key, folds in expected.items():
        d = read_grid(Path(CACHE),key)
        for fold, counts in enumerate(folds):
            ix = partitions(d,key,fold)
            assert [(len(j),int(d['y'][j].any((1,2)).sum())) for j in ix] == counts
            if key=='ksdd':
                assert not {'kos01','kos27'} & set(d['group'][ix[1]])
        del d


@local
def test_native_contract():
    base = Path(CACHE)
    model = base/'deploy'/'ksdd2-0-contrast-17.onnx'
    sess,cfg = read_model(model)
    cmd = native.command(base,model,cfg['cutoff'])
    cases = np.random.default_rng(10).integers(0,256,(4,384,144),dtype='u1')
    cases[0]=75
    rows = native.execute(cmd,cases)
    for r,x in zip(rows,cases):
        ref = decision(predict_grid(sess,x),cfg['cutoff'])
        assert r['score']==pytest.approx(ref['score'],abs=1e-5)
        for name in ('pixels','alarm','review'):
            assert r[name]==ref[name]
    for data, last in [(b'',cmd[-1]), (bytes(17),cmd[-1]), (b'','nan'), (b'','xyz')]:
        out = subprocess.run(cmd[:-1]+[last],input=data,capture_output=True,timeout=20)
        assert out.returncode!=0 and not out.stdout
    with pytest.raises(ValueError): native.execute(cmd,cases.astype('f4'))
