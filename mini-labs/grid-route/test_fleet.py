from pathlib import Path
import os
import subprocess
import unittest

from fleet_demo import case,verify,issues,illustrations,oracle,solve,choke,exhaustive
from route import bfs,plan


class Playback(unittest.TestCase):
    def test_staying_and_swaps(self):
        self.assertEqual(issues([[0,1],[3,2,1]])[0]['kind'],'vertex')
        self.assertEqual(issues([[0,1],[1,0]])[0]['kind'],'swap')
        self.assertEqual(issues([[0,1],[1,2]]),[])
        self.assertEqual(issues([[0],[1]]),[])

    def test_invalid_endpoints(self):
        for a,b in [((-1,0),(0,0)),((0,0),(2,0)),((0,1),(0,1))]:
            self.assertEqual(bfs(a,b,{(0,1)},2),-1)
            self.assertEqual(plan(a,b,{(0,1)},2)[0],[])

    def test_reference(self):
        c=illustrations()
        self.assertEqual(oracle(c[0]),7)
        self.assertEqual(oracle(c[1]),9)
        self.assertEqual(oracle(c[4]),-1)
        self.assertEqual(oracle(case('empty',['..'],[(0,0),(1,1)],0)),0)


@unittest.skipUnless(os.getenv('FLEET_EXE'),'Set FLEET_EXE to a compiled planner')
class Native(unittest.TestCase):
    def setUp(self):
        self.program=Path(os.environ['FLEET_EXE'])

    def test_oracle(self):
        r=exhaustive(self.program)
        self.assertEqual(sum(q['cases'] for q in r),1080)
        self.assertEqual(sum(q['feasible'] for q in r),1062)

    def test_known_conflicts(self):
        cases=illustrations()
        output=[verify(c,r) for c,r in zip(cases,solve(self.program,cases))]
        self.assertEqual(output[0]['fixed']['status'],'blocked_order')
        self.assertEqual(output[0]['cbs']['cost'],7)
        self.assertEqual(output[2]['solo']['issues'][0]['kind'],'swap')
        self.assertEqual(output[4]['cbs']['status'],'no_plan_in_horizon')
        self.assertEqual(output[5]['cbs']['status'],'budget')

    def test_recovery(self):
        rows=choke(count=10)
        results=[verify(c,r) for c,r in zip(rows,solve(self.program,rows))]
        self.assertTrue(any(r['hybrid']['orders']>0 and r['hybrid']['status']=='ok' for r in results))

    def test_start_on_goal_and_disconnected(self):
        sample=[case('done',['.'],[(0,0)],0),case('blocked',['.#.'],[(0,2)],5)]
        output=solve(self.program,sample)
        self.assertEqual(output[0]['cbs']['paths'],[[0]])
        self.assertEqual(output[1]['cbs']['status'],'no_plan_in_horizon')

    def test_contract_rejects_damage(self):
        bad=['2 1 1 2 16\n..\n0 2','2 1 1 2 16\n.#\n0 1','2 1 1 -1 2\n..\n0 1',
             '3 1 2 3 16\n...\n0 1\n0 2','3 1 2 3 16\n...\n0 1\n2 1','2 1 1 3 2\n!.']
        for text in bad:
            p=subprocess.run([self.program],input=text,text=True,capture_output=True,timeout=5)
            self.assertNotEqual(p.returncode,0)
            self.assertFalse(p.stdout)


if __name__=='__main__':
    unittest.main()
