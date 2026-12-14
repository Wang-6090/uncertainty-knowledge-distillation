import pytest
import torch

from scripts.audit_teacher_temperature_scaling import (
    _metrics,
    cross_validate_temperature,
    fit_temperature,
)


def test_temperature_fit_uses_positive_bounded_scalar_and_improves_calibration_nll():
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    logits = torch.full((6, 3), -4.0, dtype=torch.float64)
    logits[torch.arange(6), labels] = 1.0

    fit = fit_temperature(logits, labels, bounds=(0.05, 20.0))
    assert 0.05 <= fit["temperature"] <= 20.0
    assert fit["fit_role"] == "calibration"
    assert _metrics(logits, labels, fit["temperature"])["nll"] < _metrics(logits, labels, 1.0)["nll"]


def test_temperature_scaling_changes_probability_metrics_not_accuracy():
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    logits = torch.full((6, 3), -3.0, dtype=torch.float64)
    logits[torch.arange(6), labels] = 1.0
    raw = _metrics(logits, labels, 1.0)
    scaled = _metrics(logits, labels, 1.8)
    assert scaled["accuracy"] == raw["accuracy"] == 1.0
    assert scaled["nll"] > raw["nll"]


def test_temperature_fit_rejects_invalid_bounds_or_misaligned_data():
    with pytest.raises(ValueError, match="bounds"):
        fit_temperature(torch.ones((2, 2)), torch.tensor([0, 1]), bounds=(0.0, 2.0))
    with pytest.raises(ValueError, match="aligned"):
        fit_temperature(torch.ones((2, 2)), torch.tensor([0]))


def test_temperature_fit_rejects_nonfinite_logits():
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        fit_temperature(torch.tensor([[float("nan"), 0.0]]), torch.tensor([0]))


def test_cross_validation_keeps_fit_and_heldout_rows_disjoint_and_reports_transfer():
    labels = torch.arange(3).repeat_interleave(9)
    logits = torch.full((labels.numel(), 3), -2.0, dtype=torch.float64)
    logits[torch.arange(labels.numel()), labels] = 0.5
    report = cross_validate_temperature(logits, labels, n_splits=3, seed=7)
    assert report["n_splits"] == 3
    assert len(report["folds"]) == 3
    assert all(fold["fit_rows"] == 18 and fold["heldout_rows"] == 9 for fold in report["folds"])
    assert report["heldout_nll_temperature_scaled"]["mean"] < report["heldout_nll_raw"]["mean"]


def test_cross_validation_rejects_too_few_rows_per_class():
    labels = torch.tensor([0, 0, 1])
    with pytest.raises(ValueError, match="at least n_splits"):
        cross_validate_temperature(torch.ones((3, 2)), labels, n_splits=2)
