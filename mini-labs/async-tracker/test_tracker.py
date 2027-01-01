"""Independent checks for the compiled tracker, using Python's standard library."""
import math
import subprocess
import unittest

from study import BINARY, MOTIONS, SCENARIOS, Event, estimate, feed, metrics, world, bootstrap


def transpose(a):
    return [list(col) for col in zip(*a)]


def mul(a,b):
    bt=transpose(b)
    return [[sum(u*v for u,v in zip(r,c)) for c in bt] for r in a]


def combine(a,b,sign=1):
    return [[x+sign*y for x,y in zip(r,s)] for r,s in zip(a,b)]


def inv(a):
    """Gauss-Jordan with pivoting for the 2D or 3D innovation."""
    n=len(a)
    m=[list(row)+[float(i==j) for j in range(n)] for i,row in enumerate(a)]
    for i in range(n):
        k=max(range(i,n),key=lambda k:abs(m[k][i]))
        m[i],m[k]=m[k],m[i]
        m[i]=[x/m[i][i] for x in m[i]]
        for j in range(n):
            if i!=j:
                m[j]=[x-m[j][i]*y for x,y in zip(m[j],m[i])]
    return [row[n:] for row in m]


def diag(values):
    return [[x if i==j else 0. for j in range(len(values))] for i,x in enumerate(values)]


def measurement(v,laser):
    if laser:
        return v[:2]
    x,y,vx,vy=v
    r=math.hypot(x,y)
    return [r,math.atan2(y,x),(x*vx+y*vy)/r]


def jacobian(v,laser):
    """Central differences, also wrapping differences across the bearing branch cut."""
    cols=[]
    for i in range(4):
        plus=list(v)
        minus=list(v)
        step=1e-5
        plus[i]+=step
        minus[i]-=step
        diff=[a-b for a,b in zip(measurement(plus,laser),measurement(minus,laser))]
        if not laser:
            diff[1]=math.remainder(diff[1],math.tau)
        cols.append([x/(2*step) for x in diff])
    return transpose(cols)


def ideal_prefix(initial,events,tick,gate=True):
    """Restart with *all* usable samples received by this tick, sorted by capture time."""
    x=[*initial,0.,0.]
    p=diag([.18**2,.18**2,144.,144.])
    last=0
    valid=sorted((e for e in events if e.arrival<=tick and e.arrival-e.capture<=250),
                 key=lambda e:(e.capture,e.sensor))
    for e in [*valid,None]:
        now=e.capture if e else tick
        dt=(now-last)/1000
        last=now
        f=diag([1.]*4)
        f[0][2]=f[1][3]=dt
        q=diag([dt**3,dt**3,3*dt,3*dt])
        q[0][2]=q[2][0]=q[1][3]=q[3][1]=1.5*dt**2
        x=[x[0]+dt*x[2],x[1]+dt*x[3],x[2],x[3]]
        p=combine(mul(mul(f,p),transpose(f)),q)
        if e is None:
            return (*x,p[0][0],p[0][1],p[1][1])
        laser=e.sensor=='L'
        noise=diag([.18**2,.18**2] if laser else [.28**2,.012**2,.22**2])
        diff=[a-b for a,b in zip(e.readings,measurement(x,laser))]
        if not laser:
            diff[1]=math.remainder(diff[1],math.tau)
        h=jacobian(x,laser)
        s_inv=inv(combine(mul(mul(h,p),transpose(h)),noise))
        nis=mul(mul([diff],s_inv),transpose([diff]))[0][0]
        if gate and nis>(9.210 if laser else 11.345):
            continue
        gain=mul(mul(p,transpose(h)),s_inv)
        x=[u+d[0] for u,d in zip(x,mul(gain,transpose([diff])))]
        p=combine(p,mul(mul(gain,h),p),-1)


def trace(packets,ticks,initial=(10.,0.)):
    return estimate(BINARY,[(initial,packets,None)],ticks)[0]


class TestSimulation(unittest.TestCase):
    def test_derivative(self):
        for motion in MOTIONS:
            truth=world(motion,9)
            for t in (1200,5700,11300):
                for j in (0,1):
                    d=(truth(t+.01)[j]-truth(t-.01)[j])/.00002
                    self.assertAlmostEqual(d,truth(t)[j+2],places=6)

    def test_shared_input_draws(self):
        runs=[feed('straight',0,c) for c in SCENARIOS]
        self.assertTrue(all(a[0]==runs[0][0] for a in runs))
        same,delay,spike,blackout=[{z.capture:z for z in seq} for _,seq,_ in runs]
        self.assertEqual(len(same),360)
        self.assertEqual(len(spike)-len(blackout),30)
        for key,e in delay.items():
            self.assertEqual(e.readings,same[key].readings)
            self.assertEqual(e.arrival,spike[key].arrival)
            self.assertEqual(e.readings!=spike[key].readings,spike[key].spike)
        for key,e in blackout.items():
            self.assertEqual(e,spike[key])

    def test_exact_metrics(self):
        self.assertEqual(metrics([(1.,2.,3.,4.,1.,0.,1.)]*241,
                                 lambda _:(1.,2.,3.,4.))['ellipse95_coverage'],1.)
        with self.assertRaises(ValueError):
            bootstrap([])

    def test_reference_rebuild(self):
        for motion in MOTIONS:
            src=feed(motion,4,'blackout')
            ticks=(100,1100,4250,5850,8100,12000)
            observed,counts=estimate(BINARY,[src],ticks)[0]
            self.assertGreater(counts['replay']['recomputed'],0)
            for method in ['plain','replay']:
                for t,v in zip(ticks,observed[method]):
                    expected=ideal_prefix(src[0],src[1],t,method=='replay')
                    with self.subTest(motion=motion,method=method,tick=t):
                        self.assertLess(max(abs(a-b) for a,b in zip(v,expected)),2e-6)

    def test_no_future_and_stale_edge(self):
        pair=[Event('L',50,300,(11.,-.3)),Event('L',51,302,(11.,-.3))]
        states,counts=trace(pair,[299,300,302])
        empty,_=trace([],[299,300,302])
        self.assertEqual(states['replay'][0],empty['replay'][0])
        self.assertNotEqual(states['replay'][1],empty['replay'][1])
        self.assertEqual(counts['replay']['late'],1)
        self.assertEqual(counts['replay']['processed'],1)

    def test_ordering_at_same_capture(self):
        a=Event('R',100,105,(10.1,.02,1.))
        b=Event('L',100,112,(10.22,.04))
        result,counts=trace([a,b],[112])
        expected=ideal_prefix((10.,0.),[a,b],112)
        self.assertLess(max(abs(z-y) for z,y in zip(result['replay'][0],expected)),1e-6)
        self.assertEqual(counts['drop']['late'],1)
        self.assertEqual(counts['replay']['recomputed'],1)

    def test_duplicate_and_conflict(self):
        p=Event('L',50,55,(10.02,-.1))
        same,counts=trace([p,p],[60])
        plain,_=trace([p],[60])
        self.assertEqual(same['replay'],plain['replay'])
        self.assertEqual(counts['replay']['ignored'],1)
        with self.assertRaisesRegex(ValueError,'conflicting'):
            trace([p,Event('L',50,56,(11.,.2))],[60])

    def test_bearing_wrap(self):
        one=Event('R',10,10,(10.,-math.pi+.0001,0.))
        _,counts=trace([one],[10],initial=(-10.,.001))
        self.assertEqual(counts['replay']['rejected'],0)

    def test_replay_replaces_old_gate_decision(self):
        # The first laser update is plausible under the wide initial velocity prior.
        # A late earlier hit narrows that prior and invalidates the second hit.
        early=Event('L',900,1050,(10.,0.))
        late=Event('L',1000,1010,(16.,0.))
        prefix,first=trace([late],[1010])
        both,count=trace([late,early],[1010,1050])
        ordered,_=trace([Event('L',900,950,(10.,0.)),late],[1050])
        self.assertEqual(first['replay']['rejected'],0)
        self.assertEqual(count['replay']['rejected'],1)
        self.assertEqual(count['replay']['recomputed'],1)
        self.assertEqual(prefix['replay'][0],both['replay'][0])
        self.assertEqual(both['replay'][1],ordered['replay'][0])

    def test_diagnostic_causal_intervention(self):
        from diagnose import inspect_one
        import json
        from study import BASE
        report=json.loads((BASE/'results.json').read_text('utf8'))
        details,_=inspect_one(report)
        for name in ('original','repaired'):
            self.assertEqual(details[name]['laser_prefixes'][0]['t_ms'],6082)
        self.assertEqual(details['original']['laser_prefixes'][0],
                         details['repaired']['laser_prefixes'][0])
        self.assertEqual(details['original']['laser_rejections'],48)
        self.assertEqual(details['repaired']['laser_rejections'],0)
        self.assertLess(details['repaired']['rmse_m']['lidar'],1.02)

    def test_gross_outlier(self):
        states,counts=trace([Event('L',4,5,(16.,0.))],[5])
        self.assertEqual(counts['replay']['rejected'],1)
        self.assertEqual(states['replay'][0][0],10.)
        self.assertGreater(states['plain'][0][0],12.)

    def test_invalid_packets(self):
        for sample in ['','S 1 2\n','S 1 2\nT 1\nT 1\nE','S 1 1\nR 1 1 -1 0 0\nT 1\nE',
                       'S 1 2\nL 120 100 1 2\nT 121\nE','S 0 0\nR 1 1 1 0 0\nT 2\nE',
                       'S 1 1\nL 1 2 3 4 unused\nT 2\nE','S 1 1\nT 20\nL 5 10 1 1\nE',
                       'S nan 0\nT 1\nE','S 1 2\nR 100 110 10 0 0\nT 90\nE']:
            with self.subTest(sample=sample):
                p=subprocess.run([str(BINARY)],input=sample,text=True,capture_output=True,timeout=10)
                self.assertNotEqual(p.returncode,0)


if __name__=='__main__':
    unittest.main()
