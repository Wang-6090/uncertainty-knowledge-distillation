import unittest

import numpy as np
from sklearn.datasets import make_blobs

from novel_discovery.auto_k_uncertainty import (
    _one_se_selection,
    estimate_k_by_subsample_silhouette,
)


class TestSubsampleSilhouetteAutoK(unittest.TestCase):
    def test_one_se_rule_chooses_smallest_eligible_k(self):
        selected, peak, cutoff, eligible = _one_se_selection(
            np.asarray([2, 3, 4]),
            np.asarray([0.94, 0.95, 0.92]),
            np.asarray([0.01, 0.02, 0.01]),
            1.0,
        )
        self.assertEqual(peak, 1)
        self.assertAlmostEqual(cutoff, 0.93)
        self.assertEqual(selected, 0)
        self.assertEqual(eligible.tolist(), [True, True, False])

    def test_selects_clear_synthetic_cluster_count_without_labels(self):
        features, _ = make_blobs(
            n_samples=240,
            centers=[[-8.0, 0.0], [0.0, 8.0], [8.0, 0.0]],
            cluster_std=0.3,
            random_state=91,
        )
        result = estimate_k_by_subsample_silhouette(
            features,
            max_clusters=6,
            repeats=8,
            sample_fraction=0.8,
            n_init=5,
            random_state=17,
        )

        self.assertEqual(result["selected_k"], 3)
        self.assertEqual(result["peak_mean_k"], 3)
        self.assertEqual(result["repeats"], 8)
        self.assertEqual(len(result["diagnostics"]), 5)
        self.assertTrue(all("mean_silhouette" in row for row in result["diagnostics"]))

    def test_is_deterministic_for_fixed_seed(self):
        features, _ = make_blobs(
            n_samples=90,
            centers=4,
            cluster_std=0.7,
            random_state=4,
        )
        kwargs = dict(
            max_clusters=6,
            repeats=5,
            sample_fraction=0.75,
            n_init=3,
            random_state=23,
        )
        first = estimate_k_by_subsample_silhouette(features, **kwargs)
        second = estimate_k_by_subsample_silhouette(features, **kwargs)
        self.assertEqual(first, second)

    def test_rejects_invalid_shapes_and_degenerate_partitions(self):
        with self.assertRaisesRegex(ValueError, "2-D"):
            estimate_k_by_subsample_silhouette(np.ones(5), max_clusters=2)
        with self.assertRaisesRegex(RuntimeError, "invalid KMeans partition"):
            estimate_k_by_subsample_silhouette(
                np.ones((8, 2)), max_clusters=3, sample_fraction=0.5
            )


if __name__ == "__main__":
    unittest.main()
