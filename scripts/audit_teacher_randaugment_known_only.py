"""Audit the registered RandAugment teacher pilot on known validation only."""

from __future__ import annotations

import argparse
import hashlib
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
from scripts.audit_frozen_student_classification_impact import (  # noqa: E402
    classification_values,
    resolved_path,
)
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402
from scripts.audit_srd_scale_geometry import summarize as summarize_geometry  # noqa: E402
from scripts.audit_teacher_frozen_encoder_pilot import extract  # noqa: E402
from scripts.audit_teacher_uncertainty_shared_encoder_ablation import calibration_metrics  # noqa: E402


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolved_path(args.split_path)
    split_bytes = split_path.read_bytes()
    split = json.loads(split_bytes)
    split_sha256 = hashlib.sha256(split_bytes).hexdigest().upper()
    if split_sha256 != args.expected_split_sha256.upper():
        raise ValueError("registered split SHA-256 mismatch")
    if split.get("protocol") != "semantic_hard" or int(split["metadata"]["seed"]) != args.seed:
        raise ValueError("expected the registered semantic-hard split")
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if len(known_classes) != 60 or len(novel_classes) != 40 or set(known_classes) & set(novel_classes):
        raise ValueError("expected disjoint semantic-hard 60/40 split")

    arm_paths = {"control": resolved_path(args.control_dir), "randaugment": resolved_path(args.randaugment_dir)}
    configs, histories, models = {}, {}, {}
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    for arm, run_dir in arm_paths.items():
        configs[arm] = read_json(run_dir / "train_teacher_config.json")
        histories[arm] = read_json(run_dir / "train_history.json")
        config, checkpoint, model = load_teacher(run_dir / "train_teacher_config.json", run_dir / "teacher.pt", device)
        if config != configs[arm]:
            raise ValueError(f"{arm} checkpoint/config provenance mismatch")
        if checkpoint.get("known_classes") != known_classes or checkpoint.get("novel_classes") != novel_classes:
            raise ValueError(f"{arm} checkpoint class lists mismatch")
        if len(histories[arm]) != 15 or int(config.get("epochs", -1)) != 15:
            raise ValueError(f"{arm} did not complete the registered 15 epochs")
        best_history = max(histories[arm], key=lambda row: float(row["validation"]["known_acc"]))
        if int(config.get("best_epoch", -1)) != int(best_history["epoch"]):
            raise ValueError(f"{arm} selected epoch does not match its history")
        if not np.isclose(float(config.get("best_val_known_acc", float("nan"))), float(best_history["validation"]["known_acc"]), rtol=0.0, atol=1e-12):
            raise ValueError(f"{arm} selected accuracy does not match its history")
        models[arm] = model

    invariant_fields = (
        "seed", "dataset", "num_known", "split_path", "data_root", "image_size",
        "batch_size", "num_workers", "backbone", "pretrained", "transform_profile",
        "epochs", "lr", "weight_decay", "alpha_unc", "uncertainty_target_mode",
        "known_only_teacher_data", "freeze_encoder", "model_seed", "paired_teacher_loader_rng",
    )
    for field in invariant_fields:
        if configs["control"].get(field) != configs["randaugment"].get(field):
            raise ValueError(f"teacher arms differ unexpectedly on {field}")
    if configs["control"].get("cifar_randaugment_ops") != 0:
        raise ValueError("control must disable RandAugment")
    if (configs["randaugment"].get("cifar_randaugment_ops"), configs["randaugment"].get("cifar_randaugment_magnitude")) != (2, 9):
        raise ValueError("treatment must use fixed RandAugment (2, 9)")
    for arm, expected in (("control", (0, 9)), ("randaugment", (2, 9))):
        for epoch in histories[arm]:
            transform = epoch.get("training_transform", {})
            actual = (int(transform.get("cifar_randaugment_ops", -1)), int(transform.get("cifar_randaugment_magnitude", -1)))
            if actual != expected:
                raise ValueError(f"{arm} history has unexpected augmentation setting: {actual}")
    for arm in arm_paths:
        if not configs[arm].get("known_only_teacher_data"):
            raise ValueError(f"{arm} missing known-only data provenance")
        if not configs[arm].get("paired_teacher_loader_rng"):
            raise ValueError(f"{arm} missing paired loader RNG provenance")
        for field, value in configs[arm].items():
            if field.startswith("alpha_") and field != "alpha_unc" and value != 0.0:
                raise ValueError(f"hard-label auxiliary is active in {arm}: {field}={value}")

    data_root = Path(configs["control"]["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(configs["control"]["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    _train_indices, val_indices = split_known_indices(len(dataset), 0.1, args.seed)
    loader = DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size, shuffle=False, num_workers=0)
    values = {arm: extract(model, loader, device) for arm, model in models.items()}
    reference = values["control"]
    for arm, value in values.items():
        if not np.array_equal(reference["indices"], value["indices"]) or not np.array_equal(reference["labels"], value["labels"]):
            raise ValueError("validation rows differ between teacher arms")

    metrics: dict[str, Any] = {}
    for arm, value in values.items():
        logits, labels = value["logits"], value["labels"]
        classification = classification_values(logits, labels)
        calibration = calibration_metrics(logits, labels, bins=15)
        metrics[arm] = {
            "samples": int(len(labels)),
            "accuracy": float(classification["correct"].mean()),
            "nll": float(classification["nll"].mean()),
            "brier": float(calibration["multiclass_brier"]),
            "ece15": float(calibration["ece"]),
            "geometry": summarize_geometry(value["features"], torch.from_numpy(labels).long(), len(known_classes)),
        }
    control, treatment = metrics["control"], metrics["randaugment"]
    deltas = {key: treatment[key] - control[key] for key in ("accuracy", "nll", "brier", "ece15")}
    deltas["normalized_within_cosine_distance_mean"] = treatment["geometry"]["normalized_within_cosine_distance_mean"] - control["geometry"]["normalized_within_cosine_distance_mean"]
    deltas["normalized_between_total_scatter_ratio"] = treatment["geometry"]["normalized_between_total_scatter_ratio"] - control["geometry"]["normalized_between_total_scatter_ratio"]
    gate = {
        "accuracy_at_least_plus_1pp": deltas["accuracy"] >= 0.01,
        "nll_not_more_than_plus_0_02": deltas["nll"] <= 0.02,
        "within_geometry_not_regressed_over_0_02": deltas["normalized_within_cosine_distance_mean"] <= 0.02,
        "between_total_scatter_not_regressed_over_0_02": deltas["normalized_between_total_scatter_ratio"] >= -0.02,
        "provenance_passed": True,
    }
    return {
        "purpose": "registered known-only RandAugment teacher quality gate",
        "seed": args.seed,
        "split_path": str(split_path),
        "split_sha256": split_sha256,
        "known_validation_samples": int(len(val_indices)),
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "student_trained": False,
        "known_validation_used_for_training_or_tuning": False,
        "metrics": metrics,
        "randaugment_minus_control": deltas,
        "promotion_gate": gate,
        "promote_to_student_transfer": all(gate.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2187)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--expected-split-sha256", required=True)
    parser.add_argument("--control-dir", required=True)
    parser.add_argument("--randaugment-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = resolved_path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    report = audit(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
