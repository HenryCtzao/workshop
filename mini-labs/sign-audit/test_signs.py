import os
from pathlib import Path
import unittest

import numpy as np
from calibration import allocation,metrics,paired,temperature,stable_logits


class MetricsTests(unittest.TestCase):
    def test_exact_overlap_and_invalid_labels(self):
        from overlap import lookup
        a=np.arange(54,dtype=np.uint8).reshape(3,2,3,3)
        b=a[[1,0]].copy()
        self.assertEqual(lookup(a,b,[3,7,9],[7,3]),[(0,1),(1,0)])
        with self.assertRaisesRegex(ValueError,'Repeated test'):
            lookup(a,a[[0,0]],[3,7,9],[3,3])
        with self.assertRaisesRegex(ValueError,'Training inputs'):
            lookup(b[[1,1]],a,[3,3],[3,7,9])
        with self.assertRaisesRegex(ValueError,'Label'):
            lookup(a,b,[3,7,9],[7,2])

    def test_blur_transition_counts(self):
        from slice_metrics import slices
        y=np.array([0,1,2,1])
        a=np.eye(43)[[0,2,2,0]]
        b=np.eye(43)[[1,1,2,0]]
        s=slices(a,b,y,1.3)
        self.assertEqual(s['lost'][:3],[1,0,0])
        self.assertEqual(s['recovered'][:3],[0,1,0])
        for bins in s['bins'].values():
            self.assertEqual(sum(v[0] for v in bins),4)
            self.assertEqual(sum(v[1] for v in bins),2)

    def test_same_probes_distinct_neighbors(self):
        g=np.repeat(np.arange(50),30)
        y=g//10
        d=allocation(y,g,42)
        a,b,q,c=(d[k] for k in ['isolated','adjacent','probe','cal'])
        self.assertEqual(len(q),60)
        self.assertEqual(len(c),150)
        self.assertEqual(len(a),1050)
        self.assertEqual((a!=b).sum(),60)
        np.testing.assert_array_equal(y[a],y[b])
        self.assertEqual(set(g[a])&set(g[q]),set())
        self.assertEqual(set(g[b])&set(g[q]),set(g[q]))
        self.assertFalse(set(g[c])&set(g[np.r_[a,b,q]]))
        self.assertFalse(set(q)&set(np.r_[a,b]))
        near=b[a!=b]
        np.testing.assert_array_equal(np.abs(np.sort(near)-np.sort(q)),np.ones(len(q)))
        for k,v in d.items():
            np.testing.assert_array_equal(v,allocation(y,g,42)[k])

    def test_macro_and_calibration(self):
        y=np.array([0,1,1,1])
        z=np.array([[3.,0.],[2.,0.],[1.,3.],[0.,3.]])
        r=metrics(z,y)
        self.assertAlmostEqual(r['accuracy'],.75)
        self.assertAlmostEqual(r['macro_f1'],.5*(2/3+4/5))
        self.assertAlmostEqual(r['coverage'],.5)
        self.assertAlmostEqual(r['accuracy_kept'],1.)
        t=temperature(z,y)
        self.assertGreaterEqual(t,.2)
        self.assertLessEqual(t,5.)
        self.assertLessEqual(metrics(z,y,t)['nll'],r['nll']+1e-12)
        self.assertEqual(metrics(z,y,t)['correct'],r['correct'])
        self.assertAlmostEqual(temperature(np.zeros_like(z),y),1.)

    def test_extremes(self):
        z=np.array([[1e6,-1e6],[-1e6,1e6]])
        self.assertTrue(np.isfinite(stable_logits(z,1.)).all())
        self.assertEqual(metrics(z,np.array([0,1]))['ece'],0.)
        with self.assertRaises(ValueError):temperature(np.array([[np.inf,1]]),[0])

    def test_paired_bootstrap_tracks(self):
        y=np.zeros(12,dtype=int);g=np.arange(12)//6
        a=np.tile([1.,0.],(12,1))
        b=a.copy();b[:6]=[0.,1.]
        result=paired(a,b,y,g,99)
        self.assertEqual((result['delta'],result['low'],result['high']),(-.5,-1.,0.))
        self.assertEqual(paired(a,a,y,g,99)['high'],0.)

    @unittest.skipUnless(os.getenv('GTSRB_CACHE'),'local archive not loaded')
    def test_training_cache(self):
        from prepare import read
        x,y,g=read(Path(os.environ['GTSRB_CACHE']),'train')
        self.assertEqual(x.shape,(39209,30,30,3))
        self.assertEqual(len(set(g)),1307)
        for seed in (42,43,44):
            d=allocation(y,g,seed)
            self.assertEqual(len(d['probe']),1566)
            changed=d['isolated']!=d['adjacent']
            self.assertEqual(changed.sum(),1566)
            near=np.sort(d['adjacent'][changed])
            probes=np.sort(d['probe'])
            np.testing.assert_array_equal(g[near],g[probes])
            self.assertTrue(np.all(np.abs(near-probes)==1))
            self.assertEqual(len(set(g[d['cal']])),133)


class NetworkTests(unittest.TestCase):
    def test_shared_initialization_and_shapes(self):
        import torch
        from sign_train import SignNet,augment
        torch.set_num_threads(1)
        torch.manual_seed(7);a=SignNet(False)
        torch.manual_seed(7);b=SignNet(True)
        for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k])
        x=torch.rand((4,3,30,30))*255
        inputs=augment(x,np.random.default_rng(9))
        self.assertTrue(0<=inputs.min() and inputs.max()<=255)
        for net in (a,b):
            z=net(inputs)
            self.assertEqual(z.shape,(4,43))
            z.sum().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))


if __name__=='__main__':
    unittest.main()

