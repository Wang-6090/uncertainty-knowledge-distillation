import numpy as np

from scripts.audit_ema_kd_ce_calibration import calibration_summary, paired_error_transitions


def test_calibration_summary_reports_perfect_confidence_and_metrics():
    logits = np.array([[8.0, 0.0], [0.0, 8.0]], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int64)
    result = calibration_summary(logits, labels, bins=10)
    assert result["accuracy"] == 1.0
    assert result["ece_fixed_bins"] < 0.001
    assert result["nll"] < 0.001


def test_paired_nll_partition_sums_and_counts_every_sample():
    ce = np.array([[5.0, 0.0], [0.0, 5.0], [1.0, 2.0], [5.0, 0.0]])
    ema = np.array([[0.0, 4.0], [0.0, 4.0], [3.0, 0.0], [4.0, 0.0]])
    labels = np.array([0, 0, 0, 0])
    result = paired_error_transitions(ce, ema, labels)
    transitions = result["transitions"]
    assert sum(cell["count"] for cell in transitions.values()) == len(labels)
    assert np.isclose(result["weighted_partition_sum"], result["nll_delta_ema_minus_ce"])
    assert transitions["both_correct"]["count"] == 1
    assert transitions["ce_correct_ema_wrong"]["count"] == 1
    assert transitions["ce_wrong_ema_correct"]["count"] == 1
    assert transitions["both_wrong"]["count"] == 1
