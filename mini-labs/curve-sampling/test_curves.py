"""Independent boundary checks, brute force oracles and regression tests."""
from itertools import combinations
from math import dist
from random import Random
import unittest
from curves import adaptive,budget,cubic,distance,leaf,measure,split,uniform,value
from partition import minimize,solve
from study import generate,simpson


class CurveTests(unittest.TestCase):
    def test_casteljau_exact_against_bernstein(self):
        for c in generate(17).values():
            for t in [0.,.25,.433,.77,1.]:
                a,b=split(c,t)
                for k in range(11):
                    u=k/10
                    self.assertLess(dist(value(a,u),value(c,u*t)),2e-12)
                    self.assertLess(dist(value(b,u),value(c,t+u*(1-t))),2e-12)

    def test_horner_matches(self):
        def horner(a,b,c,d,t):
            k=3*(b-a)
            q=3*(c-b)-k
            return a+t*(k+t*(q+t*(d-a-k-q)))
        for c in generate(21).values():
            for i in range(51):
                p=value(c,i/50)
                self.assertLess(dist(p,[horner(*a,i/50) for a in zip(*c)]),2e-12)

    def test_literal_only(self):
        from audit_segments import read_matrix
        src='control_points = [ -1., 0, 2, 3, 4, 5, .6, 7e0; ]; % local'
        self.assertEqual(read_matrix(src)[0][3],(.6,7.))
        for text in [src+chr(10)+src,src.replace('2,','2*x,'),src.replace('.6','nan'),src.replace('.6,','')]:
            with self.assertRaises(ValueError):
                read_matrix(text)

    def test_straight_and_point(self):
        for x in [((0,0),(1,0),(2,0),(3,0)),((4,3),)*4]:
            m=measure(x,adaptive(x,.001,.001))
            self.assertEqual(m['n'],1)
            self.assertEqual(m['gap'],0.)
            self.assertAlmostEqual(m['lower'],dist(x[0],x[-1]))

    def test_finite_chord_handles_backtracking_and_loops(self):
        self.assertEqual(distance((3.,4.),(0.,0.),(0.,0.)),5.)
        for c in [((0,0),(4,0),(-3,0),(1,0)),((0,0),(2,1),(-1,2),(0,0))]:
            coarse=measure(c,uniform(c,1))
            self.assertGreater(coarse['worst'],.1)
            self.assertLessEqual(coarse['worst'],coarse['bound'])
            self.assertGreater(len(adaptive(c,.005)),1)

    def test_midpoint_can_miss_inflection(self):
        c=((0,0),(1,8),(2,-8),(3,0))
        self.assertEqual(distance(value(c,.5),c[0],c[3]),0.)
        self.assertGreater(measure(c,uniform(c,1))['worst'],1.)

    def test_geometric_and_global_length(self):
        for c in generate(12).values():
            p=adaptive(c,.05,.02)
            m=measure(c,p,128)
            self.assertLessEqual(m['bound'],.05)
            self.assertLessEqual(m['gap'],.02)
            s=simpson(c,8192)
            self.assertTrue(m['lower']<=s<=m['upper'])

    def test_invalid_and_exhausted(self):
        for shape in [[],[(0,1)]*3,[(0,float('nan'))]*4,[(float('inf'),0)]*4]:
            with self.assertRaises(ValueError):
                cubic(shape)
        c=generate(5)['return']
        for bad in [0,-1,float('inf'),float('nan')]:
            with self.assertRaises(ValueError):
                adaptive(c,bad)
        with self.assertRaises(ArithmeticError):
            adaptive(c,1e-7,cap=2)
        with self.assertRaises(ValueError):
            minimize(c,4,15)

    def test_partition_detects_missing_piece(self):
        c=generate(26)['return']
        p=uniform(c,10)
        with self.assertRaises(ValueError):
            measure(c,p[:5]+p[6:])

    def test_weakest_case_is_real(self):
        c=generate(5)['closed']
        self.assertGreater(measure(c,budget(c))['worst'],2*measure(c,uniform(c))['worst'])

    def test_exact_grid_oracle_with_independent_splitting(self):
        # Every partition of 8 intervals into 4 segments, no tangent restriction.
        def bound(c,i,j):
            a,_=split(c,j/8)
            _,b=split(a,i/j)
            return leaf(i/8,j/8,b).bound
        for c in generate(98).values():
            choices=[]
            for mid in combinations(range(1,8),3):
                chain=(0,)+mid+(8,)
                choices.append(max(bound(c,i,j) for i,j in zip(chain,chain[1:])))
            p=minimize(c,4,8)
            self.assertAlmostEqual(min(choices),measure(c,p)['bound'],places=11)

    def test_nonmonotone_generic_edges(self):
        rng=Random(774)
        for _ in range(35):
            costs=[[(i,rng.random()) for i in range(j)] for j in range(10)]
            chain,score=solve(costs,9,3)
            reference=min(max(costs[i][0][1],costs[j][i][1],costs[9][j][1])
                          for i,j in combinations(range(1,9),2))
            self.assertEqual(reference,score)
            self.assertEqual(len(chain),4)
        with self.assertRaises(ArithmeticError):
            solve([[],[],[]],2,2)

    def test_lowest_bound_need_not_improve_measured_error(self):
        c=generate(99)['closed']
        a,b=measure(c,uniform(c),512),measure(c,minimize(c),512)
        self.assertLessEqual(b['bound'],a['bound']+1e-8)
        self.assertGreater(b['worst'],a['worst'])


if __name__=='__main__':
    unittest.main()
