import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_dian_kd_clean_anchor_reliability import (
    classification_metrics,
    summarize_views,
)


def test_classification_metrics_reports_accuracy_nll_and_true_probability():
    logits = np.array([[4.0, 0.0], [0.0, 2.0]])
    labels = np.array([0, 0])

    result = classification_metrics(logits, labels)

    assert result["accuracy"] == 0.5
    assert result["nll"] > 0.0
    assert 0.5 < result["mean_true_class_probability"] < 1.0


def test_summarize_views_reports_paired_prediction_changes_and_correctness_transitions():
    clean = np.array([[4.0, 0.0], [0.0, 4.0], [3.0, 0.0]])
    views = [
        np.array([[0.0, 4.0], [0.0, 4.0], [3.0, 0.0]]),
        np.array([[4.0, 0.0], [4.0, 0.0], [0.0, 3.0]]),
        np.array([[4.0, 0.0], [0.0, 4.0], [3.0, 0.0]]),
    ]
    labels = np.array([0, 1, 1])
    indices = np.array([10, 11, 12])

    result = summarize_views(
        clean, views, labels, indices,
        [indices.copy() for _ in views], [labels.copy() for _ in views],
    )

    assert result["samples"] == 3
    assert result["clean"]["accuracy"] == pytest.approx(2 / 3)
    assert result["clean_augmented_top1_disagreement_rate"] == pytest.approx(1 / 3)
    assert result["correctness_transitions_over_three_views"] == {
        "clean_correct_aug_correct": 4,
        "clean_correct_aug_wrong": 2,
        "clean_wrong_aug_correct": 1,
        "clean_wrong_aug_wrong": 2,
    }
    assert result["clean_minus_augmented_mean"]["accuracy"] == pytest.approx(1 / 9)


def test_summarize_views_rejects_misaligned_sample_identity_or_labels():
    logits = np.array([[1.0, 0.0]])
    labels = np.array([0])
    indices = np.array([5])
    views = [logits.copy()] * 3

    with pytest.raises(ValueError, match="source indices"):
        summarize_views(
            logits, views, labels, indices,
            [np.array([6]), indices, indices], [labels, labels, labels],
        )
    with pytest.raises(ValueError, match="mapped labels"):
        summarize_views(
            logits, views, labels, indices,
            [indices, indices, indices], [np.array([1]), labels, labels],
        )


def test_classification_metrics_rejects_nonfinite_logits_and_invalid_labels():
    with pytest.raises(ValueError, match="finite"):
        classification_metrics(np.array([[np.nan, 0.0]]), np.array([0]))
    with pytest.raises(ValueError, match="within the class range"):
        classification_metrics(np.array([[1.0, 0.0]]), np.array([2]))
