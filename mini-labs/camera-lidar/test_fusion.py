"""Synthetic checks for geometry, temporal alignment and log-level accounting."""
from pathlib import Path
import unittest

import numpy as np

from detector import decode, prepare
from evaluate import interval, report
from fusion import (View, assign, iou, motion, pose, predict, project, project_cloud,
                    ranges, reference, score, transform)
from run import view_at


def entity(x=0., y=0., z=20.):
    return dict(qw=1.,qx=0.,qy=0.,qz=0.,tx_m=x,ty_m=y,tz_m=z,
                category='REGULAR_VEHICLE',length_m=4.,width_m=2.,height_m=2.)


def camera():
    return View(640,480,500.,500.,320.,240.,np.eye(4))


class TestFusion(unittest.TestCase):
    def test_translation_and_rotation(self):
        obj = entity(3.,-7.,0.)
        obj.update(qw=np.sqrt(.5),qz=np.sqrt(.5))
        m = pose(obj)
        point = np.array([[1.,0.,0.]])
        np.testing.assert_allclose(transform(point,m),[[3.,-6.,0.]],atol=1e-9)
        obj.update(qz=1.)
        with self.assertRaises(ValueError):
            pose(obj)

    def test_extrinsic_and_timing(self):
        # Vehicle moves forward 1 m and camera center is a further 0.4 m forward.
        transform2 = motion(pose(entity(z=.4)),pose(entity(z=1)),pose(entity(z=2)))
        np.testing.assert_allclose(transform(np.array([[0,0,10]]),transform2),[[0,0,8.6]])
        with self.assertRaises(ValueError):
            view_at((None,None,None),0,26_000_001)

    def test_projection_suppresses_invalid_and_offscreen(self):
        v = camera()
        a = np.array([[1.,0,5],[0,0,-1],[0,1,0],[500,0,2],[np.nan,1,2]])
        pts,ids = project_cloud(a,v)
        np.testing.assert_equal(pts,[[420.,240.,5.]])
        np.testing.assert_equal(ids,[0])
        with self.assertRaises(ValueError):
            project(a,v)
        off,_ = project_cloud(a,v,True)
        self.assertGreater(off[0,0],420.)

    def test_monocular_and_sparse_fallback(self):
        v = camera()
        box = [220.,190.,420.,290.]
        under = np.array([[300.,220.,5.],[301.,220.,3.]])
        r = ranges(box,v,under,under)
        self.assertEqual(r['central'],7.75)
        self.assertEqual(r['yaw'],r['camera'])
        self.assertEqual(r['whole'],r['camera'])
        cloud = np.vstack([under,[321,242,9],[230,201,42],[500,210,50]])
        r = ranges(box,v,cloud,under)
        self.assertEqual((r['central'],r['whole'],r['yaw']),(4.,7.,7.75))
        self.assertEqual((r['n_center'],r['n_full']),(3,4))

    def test_box_depth_and_occluder_check(self):
        v = camera()
        refs = reference([entity(), entity(z=-1),entity(z=99),entity(x=400)],v)
        self.assertEqual(len(refs),1)
        self.assertEqual(refs[0]['depth'],19.)
        det = dict(box=refs[0]['box'],score=.9)
        pts = np.array([[0,0,12],[0,.1,19.2],[-.1,0,19.5],[0,0,-1]])
        d,cloud,ix = predict([det],pts,v)
        a = score(d,refs,cloud,ix,pts)[0]
        self.assertEqual((a['match'],a['n_center'],a['inliers']),(0,3,2))
        self.assertNotIn('truth',d[0])
        self.assertLess(a['central'],19.)

    def test_matching(self):
        a = [1,2,5,8]
        b = [1,2,3,8]
        self.assertEqual(iou(a,b),.5)
        pairs = assign([dict(box=b,score=.4),dict(box=b,score=.7)],[dict(box=a)])
        self.assertEqual(pairs,{1:(0,.5)})

    def test_decode_scale_and_nms(self):
        img = np.full((240,320,3),[10,20,30],dtype='u1')
        blob,s = prepare(img)
        self.assertEqual(blob.shape,(1,3,640,640))
        np.testing.assert_equal(blob[0,:,0,0],[30.,20.,10.])
        np.testing.assert_equal(blob[0,:,500,0],[114.]*3)
        raw = np.zeros((8400,85),dtype='f4')
        raw[0,[0,1,4,7]] = [7.,5.,1.,.6]
        raw[1,[0,1,4,7]] = [6.,5.,1.,.9]
        raw[2,[0,1,4,5,7]] = [15.,16.,1.,.9,.8]
        out = decode(raw,s,camera())
        self.assertEqual(len(out),1)
        self.assertAlmostEqual(out[0]['score'],.9,places=5)
        np.testing.assert_equal(out[0]['box'],[26,18,30,22])
        raw[0,3]=np.inf
        with self.assertRaises(ValueError):
            decode(raw,s,camera())

    def test_missing_frames_and_clustered_interval(self):
        def frame(n,d):
            return dict(labels=[None]*n,predictions=[
                dict(camera=d, truth=10.,central=10.,whole=10.,yaw=10.,
                     n_center=4,n_shifted=5,n_full=4,inliers=4,match=i) for i in range(n)])
        f,g = frame(2,12.),frame(1,9.)
        a = interval([dict(frames=[x]) for x in (f,g)])
        self.assertAlmostEqual(a['observed'],5/3)
        self.assertEqual(a['percentile_95'],[1.,2.])
        self.assertIsNone(interval([dict(frames=[f])]))
        self.assertIsNone(report([])['coverage'])
        f['predictions'][1]['match'] = 0
        with self.assertRaises(ValueError):
            report([f])


class TestConfirmation(unittest.TestCase):
    def test_gate_and_cluster_selection(self):
        from robust import filter_depths
        results,ids = filter_depths([1,20,20.2,20.4,42,15,15.1,15.2],20)
        self.assertEqual(results['n_gated'],6)
        self.assertEqual(results['n_grouped'],3)
        self.assertAlmostEqual(results['grouped'],20.1)
        self.assertTrue(results['gated']<16)
        self.assertEqual(ids.tolist(),[1,2,3])

    def test_fractured_depths(self):
        from robust import filter_depths
        for z in [[],[13,14,15],[5,9,11.1,13]]:
            r,ix=filter_depths(z,10.)
            self.assertEqual(len(ix),0)
            self.assertEqual(r['grouped'],10.)
        for z in [[1.,-2.],[np.nan]]:
            with self.assertRaises(ValueError):
                filter_depths(z,10.)

    def test_clustered_comparison_does_not_double_count_empty_logs(self):
        from robust import paired
        p = dict(truth=12,grouped=11,whole=9)
        a = paired([[],[p,p],[p]],'whole')
        self.assertEqual(a['percentile_95_m'],[2.,2.])
        self.assertEqual(a['n_with_matches'],2)
        self.assertLess(a['valid_draws'],2000)


if __name__=='__main__':
    unittest.main()
