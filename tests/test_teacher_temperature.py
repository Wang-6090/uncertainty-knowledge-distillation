import pytest
import torch

from novel_discovery.teacher_temperature import (
    evaluate_teacher_gate,
    fit_scalar_temperature,
    scale_teacher_logits_for_kd,
)


def _synthetic_roles(classes=3, rows_per_class=12):
    labels = torch.arange(classes).repeat_interleave(rows_per_class)
    generator = torch.Generator().manual_seed(11)
    logits = torch.randn(labels.numel(), classes, generator=generator) * 1.3
    logits[torch.arange(labels.numel()), labels] += 1.0
    return logits, labels


def test_temperature_fit_returns_finite_interior_solution():
    logits, labels = _synthetic_roles()
    result = fit_scalar_temperature(logits, labels)
    assert 0.05 < result["temperature"] < 20.0
    assert result["nll"] > 0
    assert result["hit_search_boundary"] is False


def test_pilot_c_gate_uses_selection_accuracy_and_pooled_oof_nll():
    fit_logits, fit_labels = _synthetic_roles()
    selection_logits = fit_logits[:9].clone()
    selection_labels = selection_logits.argmax(dim=1)
    result = evaluate_teacher_gate(
        selection_logits, selection_labels, fit_logits, fit_labels,
        expected_classes=3, n_splits=3,
    )
    assert result["gate_passed"] is True
    assert result["selection_accuracy_passed"] is True
    assert result["oof_nll_passed"] is True
    assert result["temperature_fit_role_rows"] == 36
    assert len(result["cross_validation"]["folds"]) == 3
    assert result["final_temperature_fit"]["role"] == "teacher_temperature_fit"
    assert result["temperature_scope"] == "teacher_KD_targets_only"


def test_pilot_c_gate_fails_when_selection_accuracy_does_not_exceed_chance():
    fit_logits, fit_labels = _synthetic_roles()
    selection_labels = torch.arange(3).repeat_interleave(4)
    selection_logits = torch.zeros(12, 3)
    result = evaluate_teacher_gate(
        selection_logits, selection_labels, fit_logits, fit_labels,
        expected_classes=3, n_splits=3,
    )
    assert result["selection_accuracy"] == pytest.approx(1 / 3)
    assert result["selection_accuracy_passed"] is False
    assert result["gate_passed"] is False


def test_pilot_c_gate_fails_when_oof_nll_is_not_better_than_uniform():
    labels = torch.arange(3).repeat_interleave(12)
    uniform_logits = torch.zeros(labels.numel(), 3)
    selection = torch.eye(3).repeat(4, 1) * 4
    selection_labels = selection.argmax(dim=1)
    result = evaluate_teacher_gate(
        selection, selection_labels, uniform_logits, labels,
        expected_classes=3, n_splits=3,
    )
    assert result["selection_accuracy_passed"] is True
    assert result["oof_nll_passed"] is False
    assert result["gate_passed"] is False
    assert result["final_temperature_fit"] is None


def test_temperature_gate_rejects_missing_class_and_nonfinite_logits():
    logits, labels = _synthetic_roles()
    with pytest.raises(ValueError, match="cover all known classes"):
        evaluate_teacher_gate(
            logits[:24], labels[:24], logits[:24], labels[:24],
            expected_classes=3, n_splits=3,
        )
    bad_logits = logits.clone()
    bad_logits[0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        fit_scalar_temperature(bad_logits, labels)


def test_teacher_calibration_temperature_scales_only_teacher_logits():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    scaled = scale_teacher_logits_for_kd(logits, 4.0)
    # The ordinary KD temperature is applied downstream, yielding T_cal * T_kd.
    assert torch.allclose(torch.softmax(scaled / 2.0, dim=1), torch.softmax(logits / 8.0, dim=1))
    with pytest.raises(ValueError, match="finite and positive"):
        scale_teacher_logits_for_kd(logits, 0.0)
