"""Analysis boundaries and reporting integrity, independent of sensor files."""
import unittest
from tails import summarize_pairs
from viewer import gallery


def pair(z,a,b,inliers=5):
    return dict(truth=z, whole=z+a, grouped=z+b, central=z+b, yaw=z,
                camera=z+3, n_grouped=3, n_center=7, inliers=inliers, match=0)


class DiagnosisTest(unittest.TestCase):
    def test_transitions(self):
        s=summarize_pairs([pair(19,5,5),pair(20,-7,5),pair(39,4,-6,1),pair(40,-7,7)])
        self.assertEqual(s['over_5m'],dict(neither=1,new=1,recovered=1,both=1))
        self.assertEqual(s['new_errors']['too_near'],1)
        self.assertEqual(s['new_errors']['minority_inliers'],1)
        self.assertEqual(s['by_truth_depth']['mid']['n'],2)
        self.assertEqual(s['by_truth_depth']['far']['both'],1)

    def test_empty_and_unique_gallery(self):
        self.assertEqual(gallery({'logs':{}}),set())
        sample={'logs':{'road':{'frames':[dict(predictions=[pair(50,i,i),pair(30,i,i)])
                                         for i in range(8)]}}}
        selected=gallery(sample)
        self.assertIn((1,8),selected)
        self.assertEqual(len(selected),4)

    def test_unmatched_cannot_enter_gallery(self):
        sample={'logs':{'road':{'frames':[dict(predictions=[dict(score=.9)]),
                                         dict(predictions=[pair(10,2,3)])]}}}
        self.assertEqual(gallery(sample),{(1,2)})


if __name__=='__main__':
    unittest.main()
