import unittest

import numpy as np

from scripts.run_auto_k_gap_synthetic import select_gap_k


class TestGapStatisticSelection(unittest.TestCase):
    def test_selects_first_k_meeting_one_se_rule(self):
        self.assertEqual(select_gap_k(np.asarray([0.1, 0.2, 0.19]), np.asarray([0.01, 0.02, 0.03])), 2)

    def test_falls_back_to_maximum_when_no_early_stop(self):
        self.assertEqual(select_gap_k(np.asarray([0.1, 0.2, 0.3]), np.asarray([0.01, 0.01, 0.01])), 3)

    def test_rejects_malformed_or_nonfinite_curve(self):
        with self.assertRaises(ValueError):
            select_gap_k(np.asarray([0.1]), np.asarray([0.01]))
        with self.assertRaises(ValueError):
            select_gap_k(np.asarray([0.1, np.nan]), np.asarray([0.01, 0.01]))


if __name__ == "__main__":
    unittest.main()
