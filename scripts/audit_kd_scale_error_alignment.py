"""Audit where reduced KD scale changes known-label student transfer.

This is a read-only Team A diagnostic for a matched CE-only, standard-KD, and
scaled-KD triplet. It evaluates only the known validation rows and groups the
frozen predictions by detached teacher correctness and teacher uncertainty.
Known labels are used only for post-hoc metrics and grouping; no result is
used for training, calibration, checkpoint selection, or tuning.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import OpenSetCIFAR100, build_transforms, split_known_indices  # noqa: E402
from scripts.audit_frozen_student_classification_impact import (  # noqa: E402
    classification_values,
    load_teacher,
    read_json,
    resolved_path,
)


def quintile_masks(values: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(values, kind="stable")
    return [np.isin(np.arange(len(values)), rows) for rows in np.array_split(order, 5)]


def extract(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    logits: list[np.ndarray] = []
    uncertainty: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    with torch.inference_mode():
        for images, mapped_labels, _raw_labels, is_known, sample_indices in loader:
            if not bool(is_known.all()):
                raise ValueError("KD scale alignment audit requires known-only rows")
            output = model(images.to(device, non_blocking=True))
            logits.append(output["logits"].float().cpu().numpy())
            uncertainty.append(output["uncertainty"].reshape(-1).float().cpu().numpy())
            labels.append(mapped_labels.cpu().numpy())
            indices.append(sample_indices.cpu().numpy())
    if not logits:
        raise ValueError("known validation loader is empty")
    return {
        "logits": np.concatenate(logits),
        "uncertainty": np.concatenate(uncertainty),
        "labels": np.concatenate(labels),
        "indices": np.concatenate(indices),
    }


def kd_kl_per_sample(teacher_logits: np.ndarray, student_logits: np.ndarray, temperature: float) -> np.ndarray:
    teacher = torch.from_numpy(teacher_logits).float() / temperature
    student = torch.from_numpy(student_logits).float() / temperature
    value = F.kl_div(
        F.log_softmax(student, dim=1),
        F.softmax(teacher, dim=1),
        reduction="none",
    ).sum(dim=1)
    return (value * (temperature**2)).numpy().astype(np.float64)


def mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if values.size else None


def arm_summary(
    values: dict[str, np.ndarray],
    mask: np.ndarray,
    teacher_logits: np.ndarray,
    teacher_top1: np.ndarray,
    temperature: float,
) -> dict[str, Any]:
    count = int(mask.sum())
    if count == 0:
        return {"count": 0}
    labels = values["labels"]
    classification = classification_values(values["logits"], labels)
    kl = kd_kl_per_sample(teacher_logits, values["logits"], temperature)
    agreement = values["logits"].argmax(axis=1) == teacher_top1
    return {
        "count": count,
        "accuracy": mean(classification["correct"][mask].astype(np.float64)),
        "nll": mean(classification["nll"][mask]),
        "true_margin": mean(classification["true_margin"][mask]),
        "teacher_student_kl": mean(kl[mask]),
        "teacher_student_top1_agreement": mean(agreement[mask].astype(np.float64)),
    }


def audit(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    split_path = resolved_path(args.split_path)
    teacher_config_path = resolved_path(args.teacher_config)
    teacher_checkpoint_path = resolved_path(args.teacher_checkpoint)
    teacher_config, _teacher_payload, teacher = load_teacher(
        teacher_config_path, teacher_checkpoint_path, device
    )
    student_paths = {
        "ce_only": (args.ce_config, args.ce_checkpoint),
        "standard_kd": (args.standard_config, args.standard_checkpoint),
        "scaled_kd": (args.scaled_config, args.scaled_checkpoint),
    }
    student_configs = {
        arm: read_json(resolved_path(paths[0])) for arm, paths in student_paths.items()
    }
    # The teacher and student use different training roles, so fields such as
    # backbone, epochs, and open_val_ratio are expected to differ. Validate
    # only the data/evaluation contract shared by all frozen checkpoints.
    shared_fields = ("data_root", "num_known", "image_size", "transform_profile", "known_split_mode")
    for arm, config in student_configs.items():
        if int(config.get("seed", -1)) != int(args.seed):
            raise ValueError(f"{arm} seed does not match requested seed")
        if resolved_path(config.get("split_path", "")) != split_path:
            raise ValueError(f"{arm} split does not match requested split")
        for field in shared_fields:
            if config.get(field) != teacher_config.get(field):
                raise ValueError(f"{arm} differs from teacher on protocol field {field}")
    for field in shared_fields:
        expected = student_configs["ce_only"].get(field)
        for arm, config in student_configs.items():
            if config.get(field) != expected:
                raise ValueError(f"{arm} differs from ce_only on protocol field {field}")
    for arm, config in student_configs.items():
        if arm == "ce_only" and float(config.get("alpha_kd", -1.0)) != 0.0:
            raise ValueError("CE-only arm must have alpha_kd=0")
        if arm == "standard_kd" and float(config.get("alpha_kd", -1.0)) != 1.0:
            raise ValueError("standard-KD arm must have alpha_kd=1")
        if arm == "scaled_kd" and float(config.get("alpha_kd", -1.0)) != 0.5:
            raise ValueError("scaled-KD arm must have alpha_kd=0.5")

    split = read_json(split_path)
    known_classes = list(split["known_classes"])
    data_root = Path(teacher_config["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    dataset = OpenSetCIFAR100(
        str(data_root),
        known_classes,
        train=True,
        transform=build_transforms(int(teacher_config["image_size"]), False, "cifar"),
        download=False,
        include_unknown=False,
    )
    _train_indices, validation_indices = split_known_indices(len(dataset), 0.1, args.seed)
    if len(validation_indices) != 3000:
        raise ValueError(f"unexpected known validation size: {len(validation_indices)}")
    loader = DataLoader(
        Subset(dataset, validation_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    models: dict[str, torch.nn.Module] = {"teacher": teacher}
    for arm, (config_path, checkpoint_path) in student_paths.items():
        _config, _payload, models[arm] = load_teacher(
            resolved_path(config_path), resolved_path(checkpoint_path), device
        )
    values = {name: extract(model, loader, device) for name, model in models.items()}
    reference = values["teacher"]
    for name, value in values.items():
        if not np.array_equal(value["indices"], reference["indices"]):
            raise ValueError(f"{name} validation sample order differs from teacher")
        if not np.array_equal(value["labels"], reference["labels"]):
            raise ValueError(f"{name} labels differ from teacher")

    labels = reference["labels"]
    teacher_logits = reference["logits"]
    teacher_top1 = teacher_logits.argmax(axis=1)
    teacher_error = teacher_top1 != labels
    teacher_uncertainty = reference["uncertainty"].astype(np.float64)
    raw_weights = np.exp(np.clip(-teacher_uncertainty, -60.0, 60.0))
    normalized_weights = raw_weights / max(float(raw_weights.mean()), 1e-12)
    groups: list[tuple[str, np.ndarray]] = [
        ("all", np.ones(len(labels), dtype=bool)),
        ("teacher_correct", ~teacher_error),
        ("teacher_error", teacher_error),
    ]
    groups.extend(
        (f"uncertainty_q{index}", mask)
        for index, mask in enumerate(quintile_masks(teacher_uncertainty), 1)
    )

    report_groups: dict[str, Any] = {}
    for name, mask in groups:
        report_groups[name] = {
            "count": int(mask.sum()),
            "teacher_error_rate": mean(teacher_error[mask].astype(np.float64)),
            "teacher_uncertainty_mean": mean(teacher_uncertainty[mask]),
            "teacher_kd_weight_mean": mean(normalized_weights[mask]),
            "arms": {
                arm: arm_summary(
                    values[arm], mask, teacher_logits, teacher_top1, args.temperature
                )
                for arm in ("ce_only", "standard_kd", "scaled_kd")
            },
        }
        baseline = report_groups[name]["arms"]["ce_only"]
        for arm in ("standard_kd", "scaled_kd"):
            current = report_groups[name]["arms"][arm]
            current["delta_vs_ce_only"] = {
                key: current[key] - baseline[key]
                for key in ("accuracy", "nll", "true_margin", "teacher_student_kl")
            }
        scaled = report_groups[name]["arms"]["scaled_kd"]
        standard = report_groups[name]["arms"]["standard_kd"]
        scaled["delta_vs_standard_kd"] = {
            key: scaled[key] - standard[key]
            for key in ("accuracy", "nll", "true_margin", "teacher_student_kl")
        }

    return {
        "purpose": "known-only KD scale error-alignment diagnostic",
        "protocol": {
            "seed": int(args.seed),
            "split_path": str(split_path),
            "temperature": float(args.temperature),
            "validation_samples": int(len(labels)),
            "unknown_test_data_instantiated": False,
            "unknown_or_test_labels_used_for_training_or_selection": False,
            "known_labels_used_for": "post-hoc classification metrics and teacher correctness grouping only",
            "checkpoint_selection": "frozen existing checkpoints; no selection in this audit",
        },
        "teacher": {
            "error_rate": float(teacher_error.mean()),
            "uncertainty_mean": float(teacher_uncertainty.mean()),
            "normalized_kd_weight_mean": float(normalized_weights.mean()),
            "normalized_kd_weight_std": float(normalized_weights.std()),
        },
        "groups": report_groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--teacher-config", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    for arm in ("ce", "standard", "scaled"):
        parser.add_argument(f"--{arm}-config", required=True)
        parser.add_argument(f"--{arm}-checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.temperature <= 0.0:
        raise ValueError("temperature must be positive")
    report = audit(args)
    output = resolved_path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["groups"]["all"], indent=2, ensure_ascii=False))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
