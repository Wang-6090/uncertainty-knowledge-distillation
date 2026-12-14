"""Retrospective known-only temperature-scaling diagnostic for a frozen teacher.

Fits one scalar temperature on the manifest's calibration role and reports
raw/calibrated known metrics on calibration and selection roles.  It never
touches the hidden or final-evaluation views, changes no checkpoint, and must
not be used to retroactively pass a registered teacher gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.models import build_model
from novel_discovery.stanford_dogs import build_stanford_dogs_transforms
from novel_discovery.stanford_dogs_protocol import (
    StanfordDogsKnownRoleDataset,
    load_stanford_dogs_training_views,
)


def _extract_logits(model, dataset, device: torch.device, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    logits, labels = [], []
    model.eval()
    with torch.no_grad():
        for images, targets, _raw, _known, _index in loader:
            output = model(images.to(device))
            values = output["logits"].detach().to(dtype=torch.float64, device="cpu")
            if not torch.isfinite(values).all():
                raise FloatingPointError("known-role logits contain NaN or Inf")
            logits.append(values)
            labels.append(targets.to(dtype=torch.long, device="cpu"))
    if not logits:
        raise ValueError("known role is empty")
    return torch.cat(logits), torch.cat(labels)


def _ece(probabilities: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> float:
    confidence, prediction = probabilities.max(dim=1)
    correct = prediction.eq(labels)
    edges = torch.linspace(0.0, 1.0, bins + 1, dtype=confidence.dtype)
    result = 0.0
    for index in range(bins):
        if index == 0:
            mask = (confidence >= edges[index]) & (confidence <= edges[index + 1])
        else:
            mask = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if mask.any():
            result += float(mask.float().mean()) * abs(
                float(confidence[mask].mean()) - float(correct[mask].double().mean())
            )
    return result


def _metrics(logits: torch.Tensor, labels: torch.Tensor, temperature: float) -> dict:
    probabilities = torch.softmax(logits / float(temperature), dim=1)
    prediction = probabilities.argmax(dim=1)
    one_hot = torch.nn.functional.one_hot(labels, num_classes=logits.shape[1]).to(torch.float64)
    return {
        "accuracy": float(prediction.eq(labels).double().mean()),
        "nll": float(torch.nn.functional.cross_entropy(logits / float(temperature), labels)),
        "ece_15": _ece(probabilities, labels),
        "multiclass_brier": float(((probabilities - one_hot) ** 2).sum(dim=1).mean()),
        "rows": int(labels.numel()),
    }


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, bounds: tuple[float, float] = (0.05, 20.0)) -> dict:
    """Fit T by calibration-role NLL with a bounded 1-D scalar search."""
    low, high = (float(x) for x in bounds)
    if not (0.0 < low < high and math.isfinite(high)):
        raise ValueError("temperature bounds must be finite, positive and increasing")
    if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.numel():
        raise ValueError("logits and labels must be aligned 2-D/1-D arrays")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("calibration logits contain NaN or Inf")

    def objective(log_temperature: float) -> float:
        temperature = math.exp(float(log_temperature))
        return float(torch.nn.functional.cross_entropy(logits / temperature, labels))

    result = minimize_scalar(
        objective,
        bounds=(math.log(low), math.log(high)),
        method="bounded",
        options={"xatol": 1e-8, "maxiter": 500},
    )
    if not result.success or not math.isfinite(float(result.fun)):
        raise RuntimeError(f"temperature optimization failed: {result.message}")
    temperature = float(math.exp(result.x))
    return {
        "temperature": temperature,
        "fit_role": "calibration",
        "objective": "multiclass_nll",
        "bounds": [low, high],
        "optimizer": "scipy_minimize_scalar_bounded_log_temperature",
        "iterations": int(result.nfev),
        "calibration_nll_at_optimum": float(result.fun),
        "hit_search_boundary": bool(
            abs(temperature - low) < 1e-5 or abs(temperature - high) < 1e-4
        ),
    }


def cross_validate_temperature(logits: torch.Tensor, labels: torch.Tensor,
                               n_splits: int = 3, seed: int = 42) -> dict:
    """Check calibration transfer within calibration role using stratified folds."""
    if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.numel():
        raise ValueError("logits and labels must be aligned 2-D/1-D arrays")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    labels_np = labels.detach().cpu().numpy()
    _, counts = np.unique(labels_np, return_counts=True)
    if counts.size < 2 or int(counts.min()) < n_splits:
        raise ValueError("each class must have at least n_splits calibration rows")

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for fold_index, (fit_indices, held_indices) in enumerate(
        splitter.split(np.zeros(labels_np.size), labels_np), start=1
    ):
        fit_idx = torch.as_tensor(fit_indices, dtype=torch.long)
        held_idx = torch.as_tensor(held_indices, dtype=torch.long)
        fit = fit_temperature(logits[fit_idx], labels[fit_idx])
        temperature = fit["temperature"]
        held_logits, held_labels = logits[held_idx], labels[held_idx]
        folds.append({
            "fold": fold_index,
            "fit_rows": int(fit_indices.size),
            "heldout_rows": int(held_indices.size),
            "temperature": temperature,
            "heldout_raw": _metrics(held_logits, held_labels, 1.0),
            "heldout_temperature_scaled": _metrics(held_logits, held_labels, temperature),
        })

    def mean_std(path: tuple[str, str]) -> dict:
        values = np.asarray([float(f[path[0]][path[1]]) for f in folds], dtype=np.float64)
        return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if values.size > 1 else 0.0}

    temperatures = np.asarray([fold["temperature"] for fold in folds], dtype=np.float64)
    return {
        "method": "stratified_cross_validation_within_calibration_role",
        "n_splits": int(n_splits),
        "seed": int(seed),
        "folds": folds,
        "temperature_mean": float(temperatures.mean()),
        "temperature_std": float(temperatures.std(ddof=1)),
        "heldout_nll_raw": mean_std(("heldout_raw", "nll")),
        "heldout_nll_temperature_scaled": mean_std(("heldout_temperature_scaled", "nll")),
        "heldout_ece_raw": mean_std(("heldout_raw", "ece_15")),
        "heldout_ece_temperature_scaled": mean_std(("heldout_temperature_scaled", "ece_15")),
        "interpretation_limit": (
            "All folds are drawn from the calibration role and remain separate from each fold's "
            "temperature fit. This checks calibrator stability on known calibration data; it "
            "does not create a new teacher checkpoint or alter the registered gate."
        ),
    }


def run_diagnostic(data_root: Path, manifest_path: Path, checkpoint_path: Path,
                   seed: int, device: torch.device, batch_size: int) -> dict:
    _, eval_transform = build_stanford_dogs_transforms(224)
    views = load_stanford_dogs_training_views(
        data_root, manifest_path, evaluation_transform=eval_transform
    )
    blob = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(
        len(views.known_classes), backbone="resnet34", proj_dim=128,
        dropout=0.2, pretrained=False,
    )
    model.load_state_dict(blob["state_dict"])
    model.to(device).eval()

    calibration_logits, calibration_labels = _extract_logits(
        model, StanfordDogsKnownRoleDataset(views.calibration), device, batch_size
    )
    selection_logits, selection_labels = _extract_logits(
        model, StanfordDogsKnownRoleDataset(views.selection), device, batch_size
    )
    fit = fit_temperature(calibration_logits, calibration_labels)
    temperature = fit["temperature"]
    calibration_cv = cross_validate_temperature(calibration_logits, calibration_labels)
    classes = len(views.known_classes)
    uniform_nll = math.log(classes)
    return {
        "mode": "retrospective_temperature_scaling_diagnostic",
        "diagnostic_only": True,
        "changes_checkpoint": False,
        "changes_registered_gate": False,
        "uses_selection_for_checkpoint_selection": True,
        "final_evaluation_accessed": False,
        "hidden_pool_constructed": False,
        "seed": int(seed),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "teacher_checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "known_classes": classes,
        "uniform_nll": uniform_nll,
        "temperature_fit": fit,
        "calibration_cross_validation": calibration_cv,
        "calibration": {
            "raw": _metrics(calibration_logits, calibration_labels, 1.0),
            "temperature_scaled": _metrics(calibration_logits, calibration_labels, temperature),
        },
        "selection": {
            "raw": _metrics(selection_logits, selection_labels, 1.0),
            "temperature_scaled": _metrics(selection_logits, selection_labels, temperature),
            "interpretation_limit": (
                "Known-only descriptive check. This role was used to choose the teacher checkpoint, "
                "so its metrics are not an untouched generalization estimate. Temperature fitting "
                "used only the disjoint calibration role."
            ),
        },
        "gate_interpretation": (
            "The registered gate is evaluated on the original unscaled, accuracy-selected checkpoint. "
            "Temperature scaling is post-hoc diagnostic and cannot retroactively change that result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA device requested but not available")
    device = torch.device(args.device)
    report = run_diagnostic(
        args.data_root, args.manifest, args.teacher_checkpoint,
        args.seed, device, args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
