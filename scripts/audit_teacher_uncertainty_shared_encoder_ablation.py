"""Evaluate frozen alpha_unc teacher arms on known train/validation only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import OpenSetCIFAR100, build_transforms, split_known_indices  # noqa: E402
from scripts.audit_frozen_student_classification_impact import classification_values, resolved_path  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


@torch.inference_mode()
def extract(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    logits, features, labels, indices = [], [], [], []
    for images, mapped_labels, _raw_labels, is_known, sample_indices in loader:
        if not bool(is_known.all()):
            raise ValueError("ablation audit received a non-known row")
        output = model(images.to(device, non_blocking=True))
        logits.append(output["logits"].float().cpu().numpy())
        features.append(output["features"].float().cpu())
        labels.append(mapped_labels.cpu().numpy())
        indices.append(sample_indices.cpu().numpy())
    if not logits:
        raise ValueError("empty audit loader")
    return {"logits": np.concatenate(logits), "features": torch.cat(features), "labels": np.concatenate(labels), "indices": np.concatenate(indices)}


def geometry(features: torch.Tensor, labels: np.ndarray, classes: int) -> dict[str, float | int]:
    normalized = torch.nn.functional.normalize(features.float(), dim=-1).numpy()
    centers = np.stack([normalized[labels == cls].mean(axis=0) for cls in range(classes)])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True).clip(1e-8)
    within = [1.0 - float((normalized[labels == cls] @ centers[cls]).mean()) for cls in range(classes)]
    center_sim = centers @ centers.T
    center_sim[np.arange(classes), np.arange(classes)] = -np.inf
    return {"samples": int(len(labels)), "within_cosine_distance": float(np.mean(within)), "nearest_other_center_cosine_distance": float(np.mean(1.0 - center_sim.max(axis=1)))}


def calibration_metrics(logits: np.ndarray, labels: np.ndarray, bins: int = 15) -> dict[str, float | int]:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.size or labels.size == 0:
        raise ValueError("expected non-empty [N, C] logits and [N] labels")
    if bins < 1 or np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError("invalid bin count or labels outside the logit class range")
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == labels
    log_normalizer = np.log(exp_logits.sum(axis=1)) + logits.max(axis=1)
    nll = log_normalizer - logits[np.arange(labels.size), labels]
    one_hot = np.eye(logits.shape[1], dtype=np.float64)[labels]
    ece = 0.0
    bin_rows = []
    bin_index = np.minimum((confidence * bins).astype(np.int64), bins - 1)
    for index in range(bins):
        selected = bin_index == index
        if not selected.any():
            continue
        bin_accuracy = float(correct[selected].mean())
        bin_confidence = float(confidence[selected].mean())
        ece += float(selected.mean()) * abs(bin_accuracy - bin_confidence)
        bin_rows.append({"bin": index, "samples": int(selected.sum()), "accuracy": bin_accuracy, "confidence": bin_confidence})
    return {
        "ece": float(ece),
        "multiclass_brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "mean_confidence": float(confidence.mean()),
        "correct_prediction_fraction": float(correct.mean()),
        "nll_on_correct_predictions": float(nll[correct].mean()) if correct.any() else None,
        "nll_on_incorrect_predictions": float(nll[~correct].mean()) if (~correct).any() else None,
        "bins": bins,
        "nonempty_bin_count": len(bin_rows),
        "bin_details": bin_rows,
    }


def audit(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolved_path(args.split_path)
    split = read_json(split_path)
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if split.get("protocol") != "semantic_hard" or int(split.get("metadata", {}).get("seed", -1)) != args.seed or len(known_classes) != 60 or len(novel_classes) != 40:
        raise ValueError("split does not match semantic-hard 60/40 request")
    configs = {"unc_off": resolved_path(args.unc_off_config), "unc_on": resolved_path(args.unc_on_config)}
    checkpoints = {"unc_off": resolved_path(args.unc_off_checkpoint), "unc_on": resolved_path(args.unc_on_checkpoint)}
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    models, payloads = {}, {}
    for arm in configs:
        config, payload, model = load_teacher(configs[arm], checkpoints[arm], device)
        if int(config.get("seed", -1)) != args.seed or resolved_path(config["split_path"]) != split_path or int(config.get("epochs", -1)) != 15 or config.get("transform_profile") != "cifar" or float(config.get("alpha_unc", -1)) != ({"unc_off": 0.0, "unc_on": 0.1}[arm]):
            raise ValueError(f"{arm} config mismatch")
        if payload.get("known_classes") != known_classes or payload.get("novel_classes") != novel_classes:
            raise ValueError(f"{arm} checkpoint class lists mismatch")
        models[arm], payloads[arm] = model, payload
    source_root = Path(read_json(configs["unc_off"])["data_root"])
    if not source_root.is_absolute(): source_root = ROOT / source_root
    dataset = OpenSetCIFAR100(str(source_root), known_classes, train=True, transform=build_transforms(64, False, "cifar"), download=False, include_unknown=False)
    train_indices, val_indices = split_known_indices(len(dataset), 0.1, args.seed)
    loaders = {
        "known_train": DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=False, num_workers=0),
        "known_validation": DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size, shuffle=False, num_workers=0),
    }
    reports = {}
    for split_name, loader in loaders.items():
        values = {arm: extract(models[arm], loader, device) for arm in models}
        reference = values["unc_off"]
        for arm in values:
            if not np.array_equal(reference["indices"], values[arm]["indices"]) or not np.array_equal(reference["labels"], values[arm]["labels"]):
                raise ValueError(f"{split_name} rows differ between arms")
        metrics = {}
        for arm, value in values.items():
            summary = classification_values(value["logits"], value["labels"])
            metrics[arm] = {"samples": int(len(value["labels"])), "accuracy": float(summary["correct"].mean()), "nll": float(summary["nll"].mean()), "calibration": calibration_metrics(value["logits"], value["labels"]), "geometry": geometry(value["features"], value["labels"], len(known_classes))}
        metrics["unc_off_minus_unc_on"] = {key: metrics["unc_off"][key] - metrics["unc_on"][key] for key in ("accuracy", "nll")}
        reports[split_name] = metrics
    return {"purpose": "known-only alpha_unc teacher ablation", "seed": args.seed, "split_path": str(split_path), "test_split_instantiated": False, "unknown_or_test_examples_iterated": False, "student_trained": False, "results": reports}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2183)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--unc-off-config", required=True)
    parser.add_argument("--unc-off-checkpoint", required=True)
    parser.add_argument("--unc-on-config", required=True)
    parser.add_argument("--unc-on-checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = resolved_path(args.output)
    if output.exists(): raise FileExistsError(f"refusing to overwrite {output}")
    report = audit(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["results"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
