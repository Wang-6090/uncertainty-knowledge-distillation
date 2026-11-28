import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_teacher_uncertainty_alignment import (
    binned_true_class_probability_error,
    classwise_alignment,
    minibatch_weight_diagnostics,
)
from scripts.audit_teacher_uncertainty_shared_encoder_ablation import calibration_metrics
from train import freeze_encoder_parameters
import torch
from torch import nn


def test_calibration_metrics_are_zero_for_correct_confident_predictions():
    logits = np.asarray([[8.0, 0.0], [0.0, 8.0]])
    labels = np.asarray([0, 1])

    result = calibration_metrics(logits, labels, bins=4)

    assert result["ece"] < 0.001
    assert result["multiclass_brier"] < 1e-6
    assert result["mean_confidence"] > 0.99
    assert result["nll_on_correct_predictions"] < 1e-3
    assert result["nll_on_incorrect_predictions"] is None


def test_calibration_metrics_detect_overconfident_error_and_invalid_labels():
    logits = np.asarray([[8.0, 0.0], [0.0, 8.0]])
    labels = np.asarray([0, 0])

    result = calibration_metrics(logits, labels, bins=4)

    assert result["ece"] > 0.4
    assert result["multiclass_brier"] > 0.4
    assert result["nll_on_incorrect_predictions"] > result["nll_on_correct_predictions"]
    with np.testing.assert_raises(ValueError):
        calibration_metrics(logits, np.asarray([0, 2]), bins=4)


def test_freeze_encoder_freezes_only_encoder_parameters():
    model = nn.Module()
    model.encoder = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
    model.classifier = nn.Linear(4, 2)

    frozen_numel = freeze_encoder_parameters(model)

    assert frozen_numel == sum(p.numel() for p in model.encoder.parameters())
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())


def test_classwise_alignment_separates_within_class_and_between_class_signals():
    values = {
        "labels": np.repeat(np.arange(3), 4),
        "uncertainty": np.asarray(
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.3, 0.4, 0.5, 0.6]
        ),
        "confidence": np.asarray(
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.7, 0.6, 0.5, 0.4]
        ),
        "error": np.asarray(
            [False, False, False, True, False, True, True, True, False, False, True, True]
        ),
    }

    result = classwise_alignment(values, [12, 28, 49])

    assert result["class_count"] == 3
    assert result["within_class_error_uncertainty_valid_class_count"] == 3
    assert result["within_class_error_uncertainty_macro_auroc"] == 1.0
    assert result["spearman_class_error_rate_vs_mean_uncertainty"] == 1.0
    assert [row["raw_class_id"] for row in result["classes"]] == [12, 28, 49]
    assert [row["teacher_error_rate"] for row in result["classes"]] == [0.25, 0.75, 0.5]


def test_classwise_alignment_handles_classes_without_both_error_outcomes():
    values = {
        "labels": np.asarray([0, 0, 1, 1]),
        "uncertainty": np.asarray([0.1, 0.2, 0.7, 0.8]),
        "confidence": np.asarray([0.9, 0.8, 0.3, 0.2]),
        "error": np.asarray([False, False, True, True]),
    }

    result = classwise_alignment(values)

    assert result["class_count"] == 2
    assert result["within_class_error_uncertainty_valid_class_count"] == 0
    assert result["within_class_error_uncertainty_macro_auroc"] is None


def test_class_balanced_weights_remove_between_class_only_variation():
    result = minibatch_weight_diagnostics(
        labels=np.asarray([0, 0, 1, 1]),
        uncertainty=np.asarray([0.1, 0.1, 0.8, 0.8]),
        batch_size=4,
        repeats=1,
        seed=3,
    )

    assert result["global_uncertainty"]["mean_batch_weight_std"] > 0.0
    assert result["within_class_uncertainty"]["mean_batch_weight_std"] == 0.0
    assert np.isclose(result["within_class_uncertainty"]["mean_batch_ess_fraction"], 1.0)
    assert result["singleton_class_exposure_fraction"] == 0.0


def test_class_balanced_weights_keep_within_class_signal_and_count_singletons():
    result = minibatch_weight_diagnostics(
        labels=np.asarray([0, 0, 1]),
        uncertainty=np.asarray([0.1, 0.9, 0.4]),
        batch_size=3,
        repeats=1,
        seed=3,
    )

    assert result["within_class_uncertainty"]["mean_batch_weight_std"] > 0.0
    assert result["within_class_uncertainty"]["mean_batch_ess_fraction"] < 1.0
    assert result["singleton_class_exposure_fraction"] == 1 / 3


def test_true_class_probability_bins_report_error_and_repair_strength_in_order():
    probability = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    error = np.asarray([True, True, True, False, True, False, False, False, False, False])

    bins = binned_true_class_probability_error(probability, error)

    np.testing.assert_allclose(
        [row["true_class_probability_mean"] for row in bins],
        [0.15, 0.35, 0.55, 0.75, 0.95],
    )
    assert [row["teacher_error_rate"] for row in bins] == [1.0, 0.5, 0.5, 0.0, 0.0]
    np.testing.assert_allclose(
        [row["repair_strength_mean"] for row in bins],
        [0.85, 0.65, 0.45, 0.25, 0.05],
    )


def test_true_class_probability_bins_reject_invalid_values():
    with np.testing.assert_raises(ValueError):
        binned_true_class_probability_error(np.asarray([0.2, 1.1]), np.asarray([False, True]))
