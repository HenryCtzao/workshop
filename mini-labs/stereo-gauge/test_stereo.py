"""Geometry, split and uncertainty invariants. Run with python -m unittest."""
from pathlib import Path
import unittest

import cv2
import numpy as np

from corners import N, View, align, edges, planar
from images import collect,verify
from simulation import PITCH, examples, ground_truth, describe
from stereo import fit, measure, rectify, experiment


class StabilityTests(unittest.TestCase):
    def test_intervention_only_moves_one_corner(self):
        from stability import shift,signature
        src=[View(str(i),np.zeros((N,2)),np.ones((N,2)),(640,480)) for i in (1,9)]
        original=signature(src)
        changed=shift(src,1.12)
        self.assertEqual(changed[1].left[27,0],1.12)
        self.assertEqual(sum(int((x.left!=y.left).sum()) for x,y in zip(src,changed)),1)
        self.assertEqual(original,signature(src))
        self.assertNotEqual(original,signature(changed))
        with self.assertRaises(ValueError):
            shift(src[:1],0.)

    def test_repeatability_record(self):
        import json
        data=json.loads(Path('stability.json').read_text('utf8'))
        self.assertEqual(len(data['runs']),6)
        for run in data['runs']:
            v=run['values']
            self.assertAlmostEqual(v['gap_pp'],v['standard5']-v['radial2'])
        self.assertEqual([r['dx_px'] for r in data['intervention']],[-1.12,-.5,0.,.5,1.12])


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_lattice(self):
        e = edges()
        self.assertEqual(len(e),93)
        self.assertEqual(len(np.unique(e,axis=0)),93)
        lengths = np.linalg.norm(np.diff(planar()[e],axis=1),axis=2)
        np.testing.assert_allclose(lengths,1.)

    def test_match_order(self):
        uv = planar()[:,:2]*15
        right = uv - [13.,1.]
        aligned, flipped = align(uv,right[::-1])
        self.assertTrue(flipped)
        np.testing.assert_equal(aligned,right)
        self.assertFalse(align(uv,right)[1])
        with self.assertRaises(ValueError):
            align(uv,uv*[1,-1])

    def test_failure_modes(self):
        bad = np.zeros((N,2))
        with self.assertRaises(ValueError):
            align(bad,bad)
        with self.assertRaises(ValueError):
            fit([])
        with self.assertRaises(ValueError):
            verify('left01.jpg',b'no image')

    def test_noiseless_truth(self):
        rig = ground_truth()
        for v,truth in examples(72,'test',6,sigma=0):
            a,b,p = rectify(rig,v)
            np.testing.assert_allclose(p,truth,atol=1e-4)
            self.assertLess(np.abs(a[:,1]-b[:,1]).max(),1e-4)
            row,_ = measure(rig,v,PITCH,truth)
            self.assertLess(row['median_depth_mm'],1e-5)
            self.assertLess(row['median_edge_pct'],1e-5)

    def test_holdout_guard(self):
        train = [v for v,_ in examples(1702,'diverse',12,sigma=0)]
        model = fit(train,pitch=PITCH)
        with self.assertRaises(ValueError):
            rectify(model,train[0])
        with self.assertRaises(ValueError):
            fit(train+[train[-1]],pitch=PITCH)
        v,truth=next(examples(1702,'test',1,sigma=0))
        self.assertLess(measure(model,v,PITCH,truth)[0]['median_depth_mm'],.02)

    def test_points_behind(self):
        v,_=next(examples(18,'test',1))
        with self.assertRaises(ValueError):
            rectify(ground_truth(),View('swap',v.right,v.left,v.size))

    def test_repeated_seed(self):
        v1,_=next(examples(27,'test',1))
        v2,_=next(examples(27,'test',1))
        np.testing.assert_equal(v1.right,v2.right)

    def test_bootstrap_excludes_failure_from_pairs_only(self):
        def ok(z):
            return dict(median_depth_mm=z,median_edge_pct=4.,rms_fit_px=.3,fitted_baseline_mm=95.)
        result=describe([dict(front=ok(13),diverse=ok(10)),dict(front=dict(error='bad'),diverse=ok(6))])
        self.assertEqual(result['paired']['complete'],1)
        self.assertEqual(result['paired']['percentile_95_mm'],[3.,3.])
        self.assertEqual(result['front']['failures'],{'bad':1})
        self.assertEqual(result['diverse']['valid'],2)

    @unittest.skipUnless(Path('local/images/stereo_calib.xml').is_file(),'Download data to run this check')
    def test_public_pairs(self):
        folder=Path('local/images')
        pairs=collect(folder)
        self.assertEqual(len(pairs),13)
        result,local=experiment(folder)
        self.assertEqual(len(local),13)
        for rows in result['folds'].values():
            self.assertEqual(len(rows),13)
            self.assertTrue(all(r['views_fit']==12 for r in rows))


if __name__=='__main__':
    unittest.main()
