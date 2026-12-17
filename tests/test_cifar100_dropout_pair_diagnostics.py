import numpy as np
import pytest

from scripts.evaluate_cifar100_dropout_pair import (
    previous_pilot_unseen_class_indices, summarize_predictions,
)


def test_mi_ranking_and_probability_metrics_are_finite():
    logits = np.array([[3., 0.], [3., 0.], [0., 3.], [0., 3.]])
    result = summarize_predictions(logits, np.array([0, 1, 1, 0]), np.array([0., .3, 0., .4]))
    assert result["accuracy"] == .5
    assert result["mi_error_auroc"] == 1.
    assert result["max_softmax_error_auroc"] == .5
    assert result["mi_minus_baseline_auroc"] == .5
    assert result["error_global_diagnostic_weight_mass"] < .5
    assert 0 < result["diagnostic_weight_ess_fraction"] <= 1.
    assert result["nll"] > 0 and result["brier"] > 0


def test_error_auroc_is_undefined_without_errors():
    result = summarize_predictions(np.array([[3., 0.], [0., 3.]]), [0, 1], [0., 0.])
    assert result["mi_error_auroc"] is None
    assert result["mi_minus_baseline_auroc"] is None
    assert result["error_global_diagnostic_weight_mass"] == 0.


@pytest.mark.parametrize("mi", [[0.], [0., float("nan")], [0., -.1]])
def test_bad_mi_values_fail(mi):
    with pytest.raises(ValueError):
        summarize_predictions(np.array([[3., 0.], [0., 3.]]), [0, 1], mi)


def test_previous_pilot_unseen_class_indices_are_internal_positions():
    current = [10, 20, 30, 40]
    previous = [10, 30]
    assert previous_pilot_unseen_class_indices(current, previous) == [1, 3]
