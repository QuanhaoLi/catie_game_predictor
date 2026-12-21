import unittest
import numpy as np
from stats_baseline.elo import elo400_expected_score,higher_rated_side

class EloRuleTests(unittest.TestCase):
    def test_higher_rated_side_and_ties(self):
        np.testing.assert_array_equal(higher_rated_side(np.array([100.,0.,-100.])),[0,1,2])

    def test_elo400_is_symmetric_and_half_at_tie(self):
        p=elo400_expected_score(np.array([-400.,0.,400.]))
        self.assertAlmostEqual(p[1],.5)
        self.assertAlmostEqual(p[0]+p[2],1.)
        self.assertLess(p[0],p[1]); self.assertGreater(p[2],p[1])

if __name__=="__main__": unittest.main()
