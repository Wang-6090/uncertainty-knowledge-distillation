from __future__ import annotations

import unittest

from scripts.audit_ema_student_neighborhood_attribution import _metric_deltas


def _row(accuracy: float, nll: float, within: float, scatter: float, purity: float, hit: float):
    return {
        "accuracy": accuracy,
        "nll": nll,
        "geometry": {
            "normalized_within_cosine_distance_mean": within,
            "normalized_between_total_scatter_ratio": scatter,
        },
        "neighbors": {"macro_purity_at_5": purity, "hit_at_5": hit},
    }


class EmaStudentNeighborhoodAttributionTests(unittest.TestCase):
    def test_metric_deltas_are_right_minus_left_for_every_registered_measure(self):
        metrics = {
            "base": _row(0.70, 1.2, 0.25, 0.30, 0.60, 0.80),
            "candidate": _row(0.72, 1.0, 0.20, 0.35, 0.65, 0.85),
        }
        delta = _metric_deltas(metrics, "base", "candidate")
        self.assertAlmostEqual(delta["accuracy"], 0.02)
        self.assertAlmostEqual(delta["nll"], -0.2)
        self.assertAlmostEqual(delta["normalized_within_cosine_distance_mean"], -0.05)
        self.assertAlmostEqual(delta["normalized_between_total_scatter_ratio"], 0.05)
        self.assertAlmostEqual(delta["macro_purity_at_5"], 0.05)
        self.assertAlmostEqual(delta["hit_at_5"], 0.05)

    def test_identical_models_have_zero_descriptive_deltas(self):
        row = _row(0.70, 1.2, 0.25, 0.30, 0.60, 0.80)
        delta = _metric_deltas({"a": row, "b": row}, "a", "b")
        self.assertTrue(all(value == 0.0 for value in delta.values()))


if __name__ == "__main__":
    unittest.main()
