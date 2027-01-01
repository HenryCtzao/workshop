from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from report import build, verify, pack
from study import SEEDS,METHODS,init


class SummaryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf8'))

    def test_paired_bootstrap(self):
        r=verify(self.d)
        draws=np.random.default_rng(8101).choice(8,size=(2000,8),replace=True)
        for m in METHODS:
            delta=[(r[s,m,'jitter']['test']['right'][0]-r[s,m,'plain']['test']['right'][0])/100 for s in SEEDS]
            samples=[sum(delta[i] for i in row)/8 for row in draws]
            np.testing.assert_allclose(self.d['primary'][m]['ci'],np.percentile(samples,[2.5,97.5]),atol=1e-11)

    def test_mismatch(self):
        for how in ('changes','columns','budget','paired','counts'):
            d=deepcopy(self.d)
            if how=='changes':
                d['source']['network.py']='0'*64
            elif how=='columns':
                d['runs'][0]['test']['left'][-1][0]+=1
            elif how=='budget':
                d['runs'][2]['updates']-=1
            elif how=='paired':
                d['paired'][0][4]+=1
            else:
                d['class_n'][5]+=1
            with self.assertRaises(ValueError):
                verify(d)

    def test_summary_without_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'test.html'
            build(self.d,out)
            text=out.read_text(encoding='utf8')
            self.assertIn('"models":{}',text)
            self.assertNotIn('/*DATA*/null',text)
            self.assertNotIn('http://',text)
            self.assertNotIn('https://',text)

    def test_no_stale_demo_weights(self):
        p=init(np.random.default_rng(2))
        with self.assertRaises(ValueError):
            pack({'adam_jitter':p},verify(self.d))


if __name__=='__main__':
    unittest.main()
