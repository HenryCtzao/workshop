"""Small reference cases. Does not need the MNIST archive."""
import unittest
import math
import numpy as np

from network import init, gradients, scores, objective, Optimizer, shift, derivative_check
from study import batches, vectors, split, outcomes, overlap


class TrainingChecks(unittest.TestCase):
    def test_derivatives(self):
        c=derivative_check()
        self.assertEqual(c['n'],43)
        self.assertLess(max(c['max_error'].values()),1e-8)
        self.assertAlmostEqual(c['extreme']['stable_loss'],40.)
        self.assertAlmostEqual(c['extreme']['stable_gradient'],-1.)

    def test_extreme_and_offset(self):
        z=np.array([[0.,-10000.,2.],[-10000.,0.,0.]])
        y=np.array([1,2])
        l,g=objective(z,y)
        np.testing.assert_allclose(l,[10002.+math.log1p(math.exp(-2)),math.log(2)])
        np.testing.assert_allclose(g.sum(axis=1),0.,atol=1e-15)
        for t,u in zip((l,g),objective(z+1e6,y)):
            np.testing.assert_array_equal(t,u)

    def test_bad_input(self):
        bad=[([0.,1.],-1),([0.,np.nan],0),([2.,3.],2)]
        for z,y in bad:
            with self.assertRaises(ValueError):
                objective(np.array([z]),np.array([y]))
        with self.assertRaises(ValueError):
            objective(np.zeros((2,2)),np.array([1.,0.]))

    def test_two_adam_steps_by_hand(self):
        p={'w':np.array([1.,-1.])}
        opt=Optimizer('adam',p)
        for i,g in enumerate([(1.,0.),(-2.,3.)],1):
            opt.step(p,{'w':np.array(g)})
            if i==1:
                np.testing.assert_allclose(p['w'],[1.-.001/(1+1e-8),-1.],atol=1e-14,rtol=0)
        a=(.9-2)/1.9
        b=(.999+4)/1.999
        expected=[1.-.001/(1+1e-8)-.001*a/(math.sqrt(b)+1e-8),
                  -1.-.001*(3/1.9)/(math.sqrt(9/1.999)+1e-8)]
        np.testing.assert_allclose(p['w'],expected,atol=1e-14,rtol=0)

    def test_sgd_and_nonfinite(self):
        p={'w':np.array([1.,-1.])}
        opt=Optimizer('sgd',p)
        with self.assertRaises(FloatingPointError):
            opt.step(p,{'w':np.array([.5,np.nan])})
        self.assertEqual(opt.t,0)
        opt.step(p,{'w':np.array([.25,-2.])})
        np.testing.assert_allclose(p['w'],[.975,-.8])

    def test_class_repetition(self):
        rng=np.random.default_rng(22)
        p=init(rng,(3,4,2),np.float64)
        x,y=rng.normal(size=(5,3)),np.arange(5)%2
        before,g=gradients(p,x,y)
        twice,other=gradients(p,np.tile(x,(2,1)),np.tile(y,2))
        self.assertAlmostEqual(before,twice)
        for k in g:
            np.testing.assert_allclose(g[k],other[k])

    def test_offsets_by_pixel(self):
        a=np.arange(4*5*6).reshape(4,5,6)
        for dx in ([-2,0,1,2],[-7,7,-5,5]):
            for dy in range(-6,7):
                expected=np.zeros_like(a)
                for i,j,k in np.ndindex(a.shape):
                    if 0<=j+dy<a.shape[1] and 0<=k+dx[i]<a.shape[2]:
                        expected[i,j+dy,k+dx[i]]=a[i,j,k]
                np.testing.assert_array_equal(shift(a,dx,dy),expected)
        with self.assertRaises(ValueError):
            shift(a,dx=.5)
        self.assertTrue(np.array_equal(a,shift(a)))

    def test_pairing(self):
        for seed in (101,108):
            a=list(batches(12000,seed,False,epochs=2))
            b=list(batches(12000,seed,True,epochs=2))
            self.assertEqual((len(a),len(a[-1][1])),(188,96))
            for (ep,i,_),(ep2,j,dx) in zip(a,b,strict=True):
                self.assertEqual(ep,ep2)
                np.testing.assert_array_equal(i,j)
                self.assertLessEqual(abs(dx).max(),2)
            for k in (0,1):
                np.testing.assert_array_equal(np.sort(np.concatenate([i for e,i,_ in a if e==k])),
                                              np.arange(12000))

    def test_balanced_split(self):
        y=np.repeat(np.arange(10),1600)
        t,v=split(y)
        np.testing.assert_array_equal(np.bincount(y[t]),np.full(10,1200))
        np.testing.assert_array_equal(np.bincount(y[v]),np.full(10,300))
        self.assertFalse(np.intersect1d(t,v).size)
        for a,b in zip((t,v),split(y)):
            np.testing.assert_array_equal(a,b)

    def test_pairing_counts(self):
        a=np.array([0,1,0,1,0],bool)
        self.assertEqual(outcomes(a,~a),[3,2])
        with self.assertRaises(ValueError):
            outcomes(a,a[:-1])
        x=np.array([[0,1],[0,2],[0,2]],np.uint8)
        self.assertEqual(overlap(x,x[:1],x[::-1]),
                         dict(unique=[2,1,2],valid_in_train=1,test_in_train=3,test_in_valid=1))

    def test_scale_and_forward_shape(self):
        p=init(np.random.default_rng(1))
        self.assertEqual(sum(a.size for a in p.values()),50890)
        a=vectors(np.array([0,255],np.uint8).reshape(1,1,2))
        np.testing.assert_array_equal(a,[[0.,1.]])
        logits,h=scores(p,np.zeros((4,784),np.float32))
        self.assertEqual(logits.shape,(4,10))
        self.assertEqual(h.shape,(4,64))
        self.assertTrue((logits==0).all())


if __name__=='__main__':
    unittest.main()
