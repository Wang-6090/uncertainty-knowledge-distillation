"""Test whether a frozen-pretrained teacher transfers better to CE/KD students."""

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
from scripts.audit_srd_scale_geometry import summarize as summarize_geometry  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402
from scripts.run_teacher_budget_student_transfer import (  # noqa: E402
    build_student_config,
    digest,
    extract,
    make_args,
    read_json,
    write_json,
)
from train import fit_student  # noqa: E402


def validate_teachers(
    seed: int,
    split_path: Path,
    known_classes: list[int],
    novel_classes: list[int],
    config_paths: dict[str, Path],
    checkpoint_paths: dict[str, Path],
) -> dict[str, dict[str, Any]]:
    configs = {arm: read_json(path) for arm, path in config_paths.items()}
    ignored = {"best_epoch", "best_val_known_acc", "freeze_encoder", "freeze_bn_stats", "teacher_ckpt", "work_dir"}
    normalized = {
        arm: {key: value for key, value in config.items() if key not in ignored}
        for arm, config in configs.items()
    }
    if normalized["finetune"] != normalized["frozen_encoder"]:
        differences = sorted(
            key for key in set(normalized["finetune"]) | set(normalized["frozen_encoder"])
            if normalized["finetune"].get(key) != normalized["frozen_encoder"].get(key)
        )
        raise ValueError(f"teacher configs differ outside encoder-freeze treatment: {differences}")
    for arm, config in configs.items():
        if int(config.get("seed", -1)) != seed or resolved_path(config.get("split_path", "")) != split_path:
            raise ValueError(f"{arm} teacher seed/split mismatch")
        if int(config.get("epochs", -1)) != 15 or config.get("transform_profile") != "cifar":
            raise ValueError(f"{arm} teacher does not match the 15-epoch CIFAR recipe")
        expected_frozen = arm == "frozen_encoder"
        if bool(config.get("freeze_encoder", False)) != expected_frozen:
            raise ValueError(f"unexpected encoder-freeze state for {arm}")
        if bool(config.get("freeze_bn_stats", False)) != expected_frozen:
            raise ValueError(f"unexpected BatchNorm-freeze state for {arm}")
        payload = torch.load(checkpoint_paths[arm], map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
            raise ValueError(f"unsupported checkpoint format for {arm}")
        if payload.get("known_classes") != known_classes or payload.get("novel_classes") != novel_classes:
            raise ValueError(f"{arm} teacher checkpoint classes differ from the split")
    return configs


def run(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolved_path(args.split_path)
    source_path = resolved_path(args.student_source_config)
    config_paths = {
        "finetune": resolved_path(args.finetune_config),
        "frozen_encoder": resolved_path(args.frozen_config),
    }
    checkpoint_paths = {
        "finetune": resolved_path(args.finetune_checkpoint),
        "frozen_encoder": resolved_path(args.frozen_checkpoint),
    }
    for path in (split_path, source_path, *config_paths.values(), *checkpoint_paths.values()):
        if not path.is_file():
            raise FileNotFoundError(path)
    split = read_json(split_path)
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if split.get("protocol") != "semantic_hard" or int(split.get("metadata", {}).get("seed", -1)) != args.seed:
        raise ValueError("split metadata does not match the requested semantic-hard seed")
    if len(known_classes) != 60 or len(novel_classes) != 40 or set(known_classes) & set(novel_classes):
        raise ValueError("expected a disjoint CIFAR-100 60/40 split")
    teacher_configs = validate_teachers(args.seed, split_path, known_classes, novel_classes, config_paths, checkpoint_paths)

    source = read_json(source_path)
    if source.get("dataset") != "cifar100" or source.get("backbone") != "resnet18":
        raise ValueError("student source must be the CIFAR-100 ResNet-18 recipe")
    if int(source.get("epochs", -1)) != 4 or source.get("transform_profile") != "cifar":
        raise ValueError("student source must match the fixed four-epoch CIFAR recipe")
    if source.get("checkpoint_selection") != "known_acc" or float(source.get("calibration_ratio", 0.0)) != 0.0:
        raise ValueError("student selection must use the complete known-validation split")
    for arm, teacher_config in teacher_configs.items():
        for field in ("dataset", "data_root", "num_known", "image_size", "transform_profile", "batch_size"):
            if teacher_config.get(field) != source.get(field):
                raise ValueError(f"student and {arm} teacher differ on protocol field {field}")
        if teacher_config.get("backbone") != source.get("teacher_backbone"):
            raise ValueError(f"student teacher_backbone does not match {arm}")

    students = {
        "ce_only": build_student_config(source, args.seed, split_path, 0.0),
        "standard_kd_finetune": build_student_config(source, args.seed, split_path, 1.0),
        "standard_kd_frozen_encoder": build_student_config(source, args.seed, split_path, 1.0),
    }
    reference = {key: value for key, value in students["ce_only"].items() if key != "alpha_kd"}
    for arm, config in students.items():
        candidate = {key: value for key, value in config.items() if key != "alpha_kd"}
        if candidate != reference:
            raise ValueError(f"student recipe differs in arm {arm}")

    teacher_for_arm = {
        "ce_only": checkpoint_paths["finetune"],
        "standard_kd_finetune": checkpoint_paths["finetune"],
        "standard_kd_frozen_encoder": checkpoint_paths["frozen_encoder"],
    }
    run_dirs = {arm: ROOT / "runs" / f"{args.tag}_s{args.seed}_{arm}" for arm in students}
    output_path = resolved_path(args.output)
    protocol_path = ROOT / "analysis" / f"{args.tag}_s{args.seed}_protocol.json"
    protected = [*run_dirs.values(), protocol_path, output_path]
    existing = [path for path in protected if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing outputs: " + ", ".join(map(str, existing)))

    data_root = Path(source["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    known_dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(source["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    train_indices, val_indices = split_known_indices(len(known_dataset), 0.1, args.seed)
    if len(train_indices) != 27000 or len(val_indices) != 3000:
        raise ValueError(f"unexpected known split sizes: {len(train_indices)} train, {len(val_indices)} validation")
    batches = (len(train_indices) + int(source["batch_size"]) - 1) // int(source["batch_size"])
    arms = {
        "ce_only": {"alpha_kd": 0.0, "teacher": str(teacher_for_arm["ce_only"])},
        "standard_kd_finetune": {"alpha_kd": 1.0, "teacher": str(teacher_for_arm["standard_kd_finetune"])},
        "standard_kd_frozen_encoder": {"alpha_kd": 1.0, "teacher": str(teacher_for_arm["standard_kd_frozen_encoder"])},
    }
    if args.dry_run:
        return {
            "dry_run": True, "seed": args.seed, "split_path": str(split_path),
            "known_train_samples": len(train_indices), "known_validation_samples": len(val_indices),
            "batches_per_epoch": batches, "teacher_fit_calls": 0,
            "unknown_or_test_training": False, "student_epochs": source["epochs"],
            "arms": arms, "outputs": {arm: str(path) for arm, path in run_dirs.items()},
        }

    protocol = {
        "purpose": "known-only frozen encoder teacher to student transfer pilot",
        "seed": args.seed, "split_path": str(split_path),
        "student_source_config": str(source_path), "teacher_fit_calls": 0,
        "unknown_or_test_training": False, "known_train_samples": len(train_indices),
        "known_validation_samples": len(val_indices), "batches_per_epoch": batches,
        "checkpoint_selection": "known_acc", "teacher_configs": {k: str(v) for k, v in config_paths.items()},
        "teacher_checkpoints": {k: {"path": str(v), "sha256": digest(v)} for k, v in checkpoint_paths.items()},
        "arms": arms,
    }
    write_json(protocol_path, protocol)
    for arm, config in students.items():
        print(f"[seed={args.seed}] train {arm}; teacher training disabled", flush=True)
        fit_student(make_args(config, run_dirs[arm], teacher_for_arm[arm]))
        for artifact in ("student.pt", "train_history.json", "train_student_config.json"):
            if not (run_dirs[arm] / artifact).is_file():
                raise FileNotFoundError(f"training did not produce {artifact} for {arm}")

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    loader = DataLoader(Subset(known_dataset, val_indices), batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
    models = {}
    for arm, run_dir in run_dirs.items():
        _config, _payload, models[arm] = load_teacher(run_dir / "train_student_config.json", run_dir / "student.pt", device)
    values = {arm: extract(model, loader, device) for arm, model in models.items()}
    reference_ids, reference_labels = values["ce_only"]["indices"], values["ce_only"]["labels"]
    if not torch.equal(reference_ids, values["standard_kd_finetune"]["indices"]):
        raise ValueError("known-validation sample indices differ between arms")
    if not torch.equal(reference_ids, values["standard_kd_frozen_encoder"]["indices"]):
        raise ValueError("known-validation sample indices differ between arms")
    if not np.array_equal(reference_labels, values["standard_kd_finetune"]["labels"]) or not np.array_equal(reference_labels, values["standard_kd_frozen_encoder"]["labels"]):
        raise ValueError("known-validation labels differ between arms")

    metrics, mechanism = {}, {}
    for arm, result in values.items():
        summary = classification_values(result["logits"], result["labels"])
        metrics[arm] = {
            "samples": len(result["labels"]), "accuracy": float(summary["correct"].mean()),
            "nll": float(summary["nll"].mean()),
            "representation_geometry": summarize_geometry(result["features"], torch.from_numpy(result["labels"]).long(), len(known_classes)),
        }
        history = read_json(run_dirs[arm] / "train_history.json")
        alpha = float(read_json(run_dirs[arm] / "train_student_config.json")["alpha_kd"])
        losses = [row.get("train", {}).get("kd") for row in history]
        gradients = [row.get("train", {}).get("gradient_audit_grad_norm_kd") for row in history]
        updates = [row.get("train", {}).get("student_classifier_update_norm") for row in history]
        mechanism[arm] = {
            "epochs_completed": len(history), "alpha_kd": alpha,
            "effective_weighted_kd_loss": [alpha * value for value in losses],
            "effective_weighted_kd_gradient_norm": [alpha * value if value is not None else None for value in gradients],
            "classifier_update_norm": updates,
            "kd_mechanism_verified": bool(alpha > 0 and all(x is not None and x > 0 for x in losses + gradients + updates)),
        }
    for arm in ("standard_kd_finetune", "standard_kd_frozen_encoder"):
        metrics[arm]["delta_vs_ce_only"] = {
            "accuracy": metrics[arm]["accuracy"] - metrics["ce_only"]["accuracy"],
            "nll": metrics[arm]["nll"] - metrics["ce_only"]["nll"],
            "normalized_within_cosine_distance_mean": metrics[arm]["representation_geometry"]["normalized_within_cosine_distance_mean"] - metrics["ce_only"]["representation_geometry"]["normalized_within_cosine_distance_mean"],
            "normalized_between_total_scatter_ratio": metrics[arm]["representation_geometry"]["normalized_between_total_scatter_ratio"] - metrics["ce_only"]["representation_geometry"]["normalized_between_total_scatter_ratio"],
        }
    metrics["standard_kd_frozen_encoder"]["delta_vs_standard_kd_finetune"] = {
        key: metrics["standard_kd_frozen_encoder"][key] - metrics["standard_kd_finetune"][key]
        for key in ("accuracy", "nll")
    }
    report = {
        "purpose": protocol["purpose"], "seed": args.seed, "split_path": str(split_path),
        "test_split_instantiated": False, "unknown_or_test_examples_iterated": False,
        "known_validation_samples": len(reference_labels), "checkpoint_selection": "known_acc",
        "teacher_fit_calls": 0, "arms": arms, "metrics": metrics, "training_mechanism": mechanism,
    }
    write_json(output_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2184)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--student-source-config", required=True)
    parser.add_argument("--finetune-config", required=True)
    parser.add_argument("--finetune-checkpoint", required=True)
    parser.add_argument("--frozen-config", required=True)
    parser.add_argument("--frozen-checkpoint", required=True)
    parser.add_argument("--tag", default="team_a_frozen_encoder_student_transfer_20261128")
    parser.add_argument("--output", default=None)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = str(ROOT / "analysis" / f"{args.tag}_s{args.seed}.json")
    report = run(args)
    print(json.dumps(report if args.dry_run else report["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
