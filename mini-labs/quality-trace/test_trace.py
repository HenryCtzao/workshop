"""Run with python -m unittest -v. No data, camera, or GPU required."""
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import random
import sqlite3
import unittest

from dashboard import render
from demo import simulate,BOUNDARY
from ledger import connect,ingest,history,snapshot,baseline,limits,analyze,rows,read_events
from replay import make_events

SCAN=dict(id='M1',station='A',unit='U',lot='L',attempt=1,
          kind='scan',model='A',score=1.,cutoff=1.,at='2026-05-05T19:59:59.999999+08:00')
REVIEW=dict(id='R1',station='A',unit='U',lot='L',attempt=1,
            kind='review',revision=1,defect=False,at='2026-05-05T20:01:00+08:00')


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.db=connect(':memory:')
        self.addCleanup(self.db.close)

    def test_retries_equal_after_normalization(self):
        utc=dict(SCAN,at='2026-05-05T11:59:59.999999Z')
        self.assertEqual(ingest(self.db,[SCAN,utc]),dict(inserted=1,retries=1))
        self.assertEqual(snapshot(self.db)['shifts'][0]['alerts'],1)
        self.assertEqual(snapshot(self.db)['states'],{'pending':1})

    def test_rollback_collision(self):
        for bad in [dict(SCAN,score=0.),dict(SCAN,id='another')]:
            with self.assertRaises(ValueError):
                ingest(self.db,[SCAN,REVIEW,bad])
            self.assertEqual(snapshot(self.db)['shifts'],[])
            self.assertEqual(snapshot(self.db)['orphan_revisions'],0)

    def test_malformed(self):
        invalid=[dict(SCAN,score=math.nan),dict(SCAN,score=True),dict(SCAN,model='<script>'),
                 dict(SCAN,attempt=0),dict(SCAN,cutoff=float('inf')),dict(SCAN,at='2026-01-01'),
                 dict(SCAN,extra=1),dict(SCAN,defect=0),dict(REVIEW,defect=1),
                 dict(REVIEW,revision=True),None,[]]
        for event in invalid:
            with self.assertRaises(ValueError):ingest(self.db,[event])

    def test_jsonl_late_failure_rolls_back(self):
        import json
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.jsonl'
            path.write_text(json.dumps(SCAN)+'\n!\n',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'line 2'):
                ingest(self.db,read_events(path))
        self.assertEqual(snapshot(self.db)['shifts'],[])

    def test_out_of_order_and_revisions(self):
        new=dict(REVIEW,id='R2',revision=2,defect=True,at='2026-05-05T20:05:00+08:00')
        ingest(self.db,[new,REVIEW])
        self.assertEqual(snapshot(self.db)['orphan_revisions'],2)
        ingest(self.db,[SCAN])
        s=snapshot(self.db)
        self.assertEqual(s['orphan_revisions'],0)
        self.assertEqual(s['states'],{'defect':1})
        self.assertEqual(s['shifts'][0]['tp'],1)
        self.assertEqual(len(history(self.db,'A','L','U')),3)

    def test_contradictory_times(self):
        earlier=dict(REVIEW,at='2026-05-05T19:55:00+08:00')
        for pair in ([SCAN,earlier],[earlier,SCAN]):
            with self.assertRaises(ValueError):ingest(self.db,pair)
        with self.assertRaises(ValueError):
            ingest(self.db,[REVIEW,dict(earlier,revision=2,id='R2')])

    def test_immutable(self):
        ingest(self.db,[SCAN])
        with self.assertRaises(sqlite3.IntegrityError):self.db.execute('UPDATE events SET score=0')
        with self.assertRaises(sqlite3.IntegrityError):self.db.execute('DELETE FROM events')

    def test_reinspection_and_missing_attempt(self):
        ingest(self.db,[dict(SCAN,id='S3',attempt=3,score=-2.,at='2026-05-05T21:22:00+08:00')])
        self.assertEqual(snapshot(self.db)['states'],{'incomplete':1})
        ingest(self.db,[SCAN,REVIEW])
        self.assertEqual(snapshot(self.db)['states'],{'incomplete':1})
        ingest(self.db,[dict(SCAN,id='S2',attempt=2,score=-2.,at='2026-05-05T21:00:00+08:00')])
        s=snapshot(self.db)
        self.assertEqual(s['states'],{'pending':1})
        self.assertEqual((len(s['shifts']),s['shifts'][0]['fp']),(1,1))

    def test_shift_boundaries(self):
        times=['2026-05-05T19:59:59.999999+08:00','2026-05-05T20:00:00+08:00',
               '2026-05-06T01:48:11+08:00','2026-05-06T07:59:59.999999+08:00',
               '2026-05-06T08:00:00+08:00']
        ingest(self.db,[dict(SCAN,unit=str(i),id=str(i),at=t) for i,t in enumerate(times)])
        self.assertEqual([(r['shift'],r['n']) for r in snapshot(self.db)['shifts']],
                         [('2026-05-05 08:00',1),('2026-05-05 20:00',3),('2026-05-06 08:00',1)])

    def test_parallel_identical_imports(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'events.db'
            with closing(connect(path)):pass
            def worker(i):
                with closing(connect(path)) as conn:
                    return ingest(conn,[SCAN,REVIEW])['inserted']
            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(sum(pool.map(worker,range(8))),2)

    def test_chart_and_coverage(self):
        p=limits({'n':1000,'alerts':100},100)
        self.assertAlmostEqual(p['upper'],.19)
        self.assertAlmostEqual(p['lower'],.01)
        self.assertIsNone(limits({'n':100,'alerts':1},10))
        self.assertIsNone(limits({'n':50,'alerts':0},50))
        ingest(self.db,[SCAN])
        r=analyze(snapshot(self.db))['shifts'][0]
        self.assertEqual(r['signal'],'unavailable')
        self.assertIsNone(r['confirmed_rate'])

    def test_no_pooling_or_future_data(self):
        records,_=simulate()
        ingest(self.db,records)
        data=snapshot(self.db)
        self.assertEqual(sum(r['n'] for r in data['shifts']),3636)
        ref=baseline(data['shifts'],BOUNDARY)
        self.assertEqual(ref['values'][0]['n'],1840)
        data['shifts'][-1]['alerts']+=10
        self.assertEqual(ref,baseline(data['shifts'],BOUNDARY))
        data['shifts'][-1]['model']='new'
        self.assertEqual(analyze(data,ref)['shifts'][-1]['signal'],'unavailable')
        data['shifts'][-1].update(model='sim-v1',cutoff=2)
        self.assertEqual(analyze(data,ref)['shifts'][-1]['signal'],'unavailable')

    def test_demo_metrics_invariant_to_order(self):
        events,_=simulate()
        self.assertEqual(ingest(self.db,events),dict(inserted=7295,retries=154))
        ref=baseline(snapshot(self.db)['shifts'],BOUNDARY)
        a=analyze(snapshot(self.db),ref)
        random.Random(3).shuffle(events)
        self.assertEqual(ingest(self.db,events)['inserted'],0)
        with closing(connect(':memory:')) as other:
            ingest(other,events)
            self.assertEqual(snapshot(self.db),snapshot(other))
        alerts=[(r['fp'],r['fn'],r['confirmed']) for r in a['shifts'] if r['signal']=='high']
        self.assertEqual(alerts,[(40,1,3),(2,5,38)])
        self.assertEqual(a['states']['pending'],292)
        for r in a['shifts']:
            self.assertEqual(r['reviewed'],r['fp']+r['fn']+r['tp']+r['tn'])

    def test_inference_bridge(self):
        records=[dict(index=i,score=i,alarm=i>=2) for i in range(4)]
        e=list(make_events(records,[True,False,True,False],2,'model'))
        ingest(self.db,reversed(e))
        shifts=snapshot(self.db)['shifts']
        for k in ['tp','tn','fp','fn']:
            self.assertEqual(sum(s[k] for s in shifts),1)
        records[0]['alarm']=True
        with self.assertRaises(ValueError):list(make_events(records,[0]*4,2,'model'))

    def test_html_data_escaping(self):
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/'view.html'
            attack='</script><img src=x onerror=alert(1)>'
            render(snapshot(self.db),out,attack)
            self.assertNotIn(attack,out.read_text('utf8'))
            with self.assertRaises(FileExistsError): render(snapshot(self.db),out,'x')


if __name__=='__main__':
    unittest.main()
