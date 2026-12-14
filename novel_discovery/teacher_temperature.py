"""Known-only temperature fitting and the registered Pilot-C teacher gate."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedKFold


def scale_teacher_logits_for_kd(logits: torch.Tensor, calibration_temperature: float) -> torch.Tensor:
    """Scale teacher logits only; callers apply the ordinary KD temperature later."""
    temperature = float(calibration_temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("teacher calibration temperature must be finite and positive")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("teacher logits contain NaN or Inf")
    return logits / temperature


def fit_scalar_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> dict[str, float | bool | int]:
    """Fit one positive scalar on known labels by bounded NLL minimization."""
    low, high = (float(value) for value in bounds)
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low < high):
        raise ValueError("temperature bounds must be finite, positive and increasing")
    logits = torch.as_tensor(logits, dtype=torch.float64, device="cpu")
    labels = torch.as_tensor(labels, dtype=torch.long, device="cpu")
    _validate_logits_labels(logits, labels)

    def objective(log_temperature: float) -> float:
        temperature = math.exp(float(log_temperature))
        return float(F.cross_entropy(logits / temperature, labels))

    result = minimize_scalar(
        objective, bounds=(math.log(low), math.log(high)), method="bounded",
        options={"xatol": 1e-8, "maxiter": 500},
    )
    if not result.success or not math.isfinite(float(result.fun)):
        raise RuntimeError(f"temperature optimization failed: {result.message}")
    temperature = math.exp(float(result.x))
    if not math.isfinite(temperature):
        raise FloatingPointError("temperature optimizer returned a non-finite value")
    hit_boundary = abs(temperature - low) < 1e-5 or abs(temperature - high) < 1e-4
    return {
        "temperature": temperature,
        "nll": float(result.fun),
        "iterations": int(result.nfev),
        "hit_search_boundary": hit_boundary,
    }


def evaluate_teacher_gate(
    selection_logits: torch.Tensor,
    selection_labels: torch.Tensor,
    temperature_fit_logits: torch.Tensor,
    temperature_fit_labels: torch.Tensor,
    *,
    expected_classes: int = 72,
    n_splits: int = 3,
    random_state: int = 42,
    temperature_bounds: tuple[float, float] = (0.05, 20.0),
) -> dict:
    """Evaluate Pilot-C's known-only accuracy and pooled OOF calibrated-NLL gate.

    The selection role supplies only the registered accuracy criterion. The
    separate temperature-fit role is stratified into folds; each held-out row
    receives predictions scaled by a temperature fitted without that fold.
    """
    if isinstance(expected_classes, bool) or expected_classes < 2:
        raise ValueError("expected_classes must be an integer of at least two")
    selection_logits = torch.as_tensor(selection_logits, dtype=torch.float64, device="cpu")
    selection_labels = torch.as_tensor(selection_labels, dtype=torch.long, device="cpu")
    fit_logits = torch.as_tensor(temperature_fit_logits, dtype=torch.float64, device="cpu")
    fit_labels = torch.as_tensor(temperature_fit_labels, dtype=torch.long, device="cpu")
    _validate_logits_labels(selection_logits, selection_labels, expected_classes)
    _validate_logits_labels(fit_logits, fit_labels, expected_classes)
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    if int(selection_labels.min()) < 0 or int(selection_labels.max()) >= expected_classes:
        raise ValueError("selection labels fall outside the frozen known-class range")
    if int(fit_labels.min()) < 0 or int(fit_labels.max()) >= expected_classes:
        raise ValueError("temperature-fit labels fall outside the frozen known-class range")
    unique, counts = np.unique(fit_labels.numpy(), return_counts=True)
    if unique.size != expected_classes or int(counts.min()) < n_splits:
        raise ValueError("temperature-fit role must cover all known classes with enough rows per fold")

    selection_accuracy = float(selection_logits.argmax(dim=1).eq(selection_labels).double().mean())
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_scaled_logits = torch.empty_like(fit_logits)
    fold_rows = []
    for fold, (train_indices, held_indices) in enumerate(
        splitter.split(np.zeros(fit_labels.numel()), fit_labels.numpy()), start=1
    ):
        train_index = torch.as_tensor(train_indices, dtype=torch.long)
        held_index = torch.as_tensor(held_indices, dtype=torch.long)
        fitted = fit_scalar_temperature(
            fit_logits[train_index], fit_labels[train_index], bounds=temperature_bounds
        )
        temperature = float(fitted["temperature"])
        oof_scaled_logits[held_index] = fit_logits[held_index] / temperature
        fold_rows.append({
            "fold": fold,
            "fit_rows": len(train_indices),
            "heldout_rows": len(held_indices),
            "temperature": temperature,
            "hit_search_boundary": bool(fitted["hit_search_boundary"]),
            "heldout_nll": float(F.cross_entropy(
                fit_logits[held_index] / temperature, fit_labels[held_index]
            )),
        })

    pooled_oof_nll = float(F.cross_entropy(oof_scaled_logits, fit_labels))
    finite = math.isfinite(selection_accuracy) and math.isfinite(pooled_oof_nll)
    finite = finite and all(
        math.isfinite(float(row["temperature"]))
        and math.isfinite(float(row["heldout_nll"]))
        for row in fold_rows
    )
    accuracy_pass = selection_accuracy > 1.0 / expected_classes
    # Avoid treating round-off at the exact uniform baseline as an improvement.
    oof_nll_pass = pooled_oof_nll < math.log(expected_classes) - 1e-12
    fold_bounds_pass = not any(row["hit_search_boundary"] for row in fold_rows)
    oof_gate_passed = bool(finite and accuracy_pass and oof_nll_pass and fold_bounds_pass)
    # Fit the final fixed temperature only after the preregistered OOF gate passes.
    full_fit = (
        fit_scalar_temperature(fit_logits, fit_labels, bounds=temperature_bounds)
        if oof_gate_passed else None
    )
    full_fit_finite = full_fit is not None and math.isfinite(float(full_fit["temperature"]))
    full_fit_interior = full_fit_finite and not bool(full_fit["hit_search_boundary"])
    finite = finite and (full_fit is None or full_fit_finite)
    bounds_pass = fold_bounds_pass and (full_fit is None or full_fit_interior)
    gate_passed = bool(oof_gate_passed and full_fit_interior)
    return {
        "gate_passed": gate_passed,
        "selection_accuracy": selection_accuracy,
        "selection_accuracy_threshold_exclusive": 1.0 / expected_classes,
        "selection_accuracy_passed": accuracy_pass,
        "pooled_oof_temperature_scaled_nll": pooled_oof_nll,
        "oof_nll_threshold_exclusive": math.log(expected_classes),
        "oof_nll_comparison_tolerance": 1e-12,
        "oof_nll_passed": oof_nll_pass,
        "all_temperature_fits_interior": bounds_pass,
        "all_values_finite": bool(finite),
        "temperature_fit_role_rows": int(fit_labels.numel()),
        "temperature_fit_role_class_counts": counts.tolist(),
        "cross_validation": {
            "method": "stratified_kfold",
            "n_splits": n_splits,
            "random_state": random_state,
            "folds": fold_rows,
        },
        "final_temperature_fit": (
            {
                **full_fit,
                "role": "teacher_temperature_fit",
                "objective": "multiclass_nll",
                "bounds": list(temperature_bounds),
            }
            if full_fit is not None else None
        ),
        "temperature_scope": "teacher_KD_targets_only",
    }


def _validate_logits_labels(
    logits: torch.Tensor,
    labels: torch.Tensor,
    expected_classes: int | None = None,
) -> None:
    if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.numel():
        raise ValueError("logits and labels must have aligned [rows, classes] and [rows] shapes")
    if logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError("logits and labels must be non-empty and have at least two classes")
    if expected_classes is not None and logits.shape[1] != expected_classes:
        raise ValueError("logit width does not match the frozen known-class count")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("logits contain NaN or Inf")
    if int(labels.min()) < 0 or int(labels.max()) >= logits.shape[1]:
        raise ValueError("labels are outside the logit class range")
