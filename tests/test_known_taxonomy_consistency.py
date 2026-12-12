import unittest

import numpy as np

from scripts.audit_known_taxonomy_consistency import aggregate_coarse_logits, summarize_consistency


class KnownTaxonomyConsistencyTests(unittest.TestCase):
    def test_aggregate_coarse_scores_are_log_probability_sums(self):
        logits = np.log(np.asarray([[0.2, 0.3, 0.1, 0.4]], dtype=np.float64))
        coarse_logits, groups = aggregate_coarse_logits(logits, [4, 4, 9, 9])
        self.assertEqual(groups, [4, 9])
        np.testing.assert_allclose(np.exp(coarse_logits), [[0.5, 0.5]])

    def test_reports_fine_error_that_remains_coarse_correct(self):
        logits = np.log(np.asarray([[0.30, 0.35, 0.20, 0.15], [0.55, 0.05, 0.25, 0.15]]))
        result = summarize_consistency(logits, np.asarray([0, 0]), [0, 0, 1, 1])
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["coarse_group_count"], 2)
        self.assertEqual(result["fine_accuracy"], 0.5)
        self.assertEqual(result["coarse_accuracy_from_aggregated_fine_probabilities"], 1.0)
        self.assertEqual(result["coarse_correct_given_fine_error"], 1.0)

    def test_rejects_misaligned_logits_and_taxonomy(self):
        with self.assertRaises(ValueError):
            aggregate_coarse_logits(np.ones((2, 3)), [0, 1])


if __name__ == "__main__":
    unittest.main()
