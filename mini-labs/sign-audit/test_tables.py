"""Small smoke and negative controls for post-fit evidence."""
import copy
import unittest

from report import read,verify,verify_sensitivity


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=read('cnn-results.json')
        cls.bins=read('cnn-results.slices.json')
        cls.second=read('sensitivity.json')
        cls.audit=read('overlap.json')

    def test_all_tables_consistent(self):
        self.assertEqual(verify(self.raw,self.bins),12)
        verify_sensitivity(self.raw,self.bins,self.audit,self.second)

    def test_false_recovery_raises(self):
        rows=copy.deepcopy(self.bins)
        rows[-1]['recovered'][0]+=1
        with self.assertRaisesRegex(ValueError,'Transition counts'):
            verify(self.raw,rows)

    def test_changed_bin_raises(self):
        rows=copy.deepcopy(self.bins)
        rows[0]['bins']['scaled_blur'][-1][1]-=1
        with self.assertRaisesRegex(ValueError,'Correct count'):
            verify(self.raw,rows)

    def test_different_subset_raises(self):
        edited=copy.deepcopy(self.second)
        edited['outside_n']-=1
        with self.assertRaisesRegex(ValueError,'denominator'):
            verify_sensitivity(self.raw,self.bins,self.audit,edited)

    def test_unknown_overlap_raises(self):
        edited=copy.deepcopy(self.audit)
        edited['membership'][1]['adjacent']=0
        with self.assertRaisesRegex(ValueError,'attribution'):
            verify_sensitivity(self.raw,self.bins,edited,self.second)


if __name__=='__main__':
    unittest.main()
