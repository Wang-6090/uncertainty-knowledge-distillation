import numpy as np
import pytest

from scripts.audit_online_ema_logit_ensemble import (
    classification_metrics,
    compare_predictions,
    mean_logits,
)


def test_mean_logits_is_fixed_arithmetic_average():
    online = np.array([[2.0, 0.0], [0.0, 2.0]])
    ema = np.array([[0.0, 2.0], [2.0, 0.0]])
    np.testing.assert_array_equal(mean_logits(online, ema), np.ones((2, 2)))


def test_mean_logits_rejects_misaligned_or_nonfinite_values():
    with pytest.raises(ValueError, match="aligned"):
        mean_logits(np.zeros((2, 3)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="finite"):
        mean_logits(np.array([[np.nan, 0.0]]), np.zeros((1, 2)))


def test_classification_metrics_and_paired_transitions():
    labels = np.array([0, 1, 0])
    online = np.array([[3.0, 0.0], [4.0, 2.0], [0.0, 2.0]])
    ensemble = np.array([[3.0, 0.0], [0.0, 4.0], [0.0, 2.0]])
    metrics = classification_metrics(ensemble, labels)
    assert metrics["samples"] == 3
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["top5_accuracy"] == 1.0
    transitions = compare_predictions(online, ensemble, labels)
    assert transitions["error_to_correct_rate"] == pytest.approx(1 / 3)
    assert transitions["correct_to_error_rate"] == 0.0
