"""Test aggregate decision audits independently of data and GPU software."""
from pathlib import Path
from copy import deepcopy
import unittest

from evidence import load, validate, check_trial


ROOT=Path(__file__).resolve().parent


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.records=load(ROOT/'deployment.json')

    def test_consistent_trials(self):
        self.assertEqual(set(validate(self.records,ROOT)),{'int8','rewrite'})

    def test_swapped_dataset(self):
        with self.assertRaises(ValueError):
            validate(self.records[::-1],ROOT)

    def test_wrong_trial(self):
        trial=load(ROOT/'int8-results.json')
        for field,value in [('cutoff',trial['cutoff']+1),('n',459),('decision_changes',-1)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                check_trial({**trial,field:value},self.records[1])

    def test_bad_cost_and_policy(self):
        trial=load(ROOT/'rewrite-results.json')
        for field in ['cost','p50_ms']:
            altered=deepcopy(trial)
            altered['int8'][field]=-1
            with self.subTest(field=field),self.assertRaises(ValueError):
                check_trial(altered,self.records[1])
        with self.assertRaises(ValueError):
            check_trial({**trial,'qualifies_for_further_study':not trial['qualifies_for_further_study']},
                        self.records[1])

    def test_reject_counter_disagreement(self):
        self.records[1]['cpp_vs_python']['decision_changes']=1
        with self.assertRaises(ValueError):
            validate(self.records,ROOT)


if __name__=='__main__':
    unittest.main()
