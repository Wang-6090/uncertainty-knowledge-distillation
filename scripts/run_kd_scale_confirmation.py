"""Fresh-seed confirmation for the fixed alpha_kd=0.5 transfer point."""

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
from scripts.audit_frozen_student_classification_impact import classification_values, resolved_path  # noqa: E402
from scripts.audit_srd_scale_geometry import summarize as summarize_geometry  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402
from scripts.make_cifar100_splits import build_protocols, read_cifar100_taxonomy  # noqa: E402
from scripts.run_teacher_budget_student_transfer import build_student_config, extract, make_args, read_json, write_json  # noqa: E402
from train import fit_student, fit_teacher, parse_args  # noqa: E402


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def build_teacher_args(source: dict[str, Any], seed: int, split_path: Path, work_dir: Path):
    args = parse_args(["train_teacher"])
    for key, value in source.items():
        if hasattr(args, key):
            setattr(args, key, value)
    args.seed = seed
    args.model_seed = None
    args.split_path = str(split_path)
    args.work_dir = str(work_dir)
    args.teacher_ckpt = str(work_dir / "teacher.pt")
    args.freeze_encoder = False
    args.device = "auto"
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2185)
    parser.add_argument("--teacher-source-config", required=True)
    parser.add_argument("--student-source-config", required=True)
    parser.add_argument("--split-path", default=None)
    parser.add_argument("--tag", default="team_a_kd_scale_confirmation_20261128")
    parser.add_argument("--alpha-kd", type=float, default=0.5)
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0.0 < args.alpha_kd < 1.0:
        raise ValueError("confirmation requires alpha_kd in (0, 1)")
    teacher_source_path = resolved_path(args.teacher_source_config)
    student_source_path = resolved_path(args.student_source_config)
    if not teacher_source_path.is_file() or not student_source_path.is_file():
        raise FileNotFoundError("missing source config")
    teacher_source = read_json(teacher_source_path)
    student_source = read_json(student_source_path)
    split_path = resolved_path(args.split_path or ROOT / "splits" / "semantic_hard" / f"seed{args.seed}" / "cifar100_60_40_semantic_hard.json")
    if split_path.exists():
        raise FileExistsError(f"refusing to overwrite split: {split_path}")
    output_root = ROOT / "runs"
    teacher_dir = output_root / f"{args.tag}_s{args.seed}_teacher"
    student_dirs = {name: output_root / f"{args.tag}_s{args.seed}_{name}" for name in ("ce_only", "standard_kd", "scaled_kd")}
    output_path = resolved_path(args.output or ROOT / "analysis" / f"{args.tag}_s{args.seed}.json")
    protocol_path = ROOT / "analysis" / f"{args.tag}_s{args.seed}_protocol.json"
    protected = [split_path, teacher_dir, *student_dirs.values(), output_path, protocol_path]
    existing = [path for path in protected if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite outputs: " + ", ".join(map(str, existing)))
    if teacher_source.get("dataset") != "cifar100" or teacher_source.get("backbone") != "resnet34":
        raise ValueError("teacher source must be the ResNet-34 CIFAR recipe")
    if int(teacher_source.get("epochs", -1)) != 15 or teacher_source.get("transform_profile") != "cifar":
        raise ValueError("teacher source must use the registered 15-epoch CIFAR recipe")
    if student_source.get("dataset") != "cifar100" or student_source.get("backbone") != "resnet18":
        raise ValueError("student source must be the ResNet-18 CIFAR recipe")
    if int(student_source.get("epochs", -1)) != 4 or student_source.get("transform_profile") != "cifar":
        raise ValueError("student source must use the registered four-epoch CIFAR recipe")

    data_root = ROOT / str(teacher_source.get("data_root", "data"))
    fine_names, coarse_names, mapping = read_cifar100_taxonomy(data_root)
    split = build_protocols(fine_names, coarse_names, mapping, args.seed)["semantic_hard"]
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(student_source["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    train_indices, val_indices = split_known_indices(len(dataset), 0.1, args.seed)
    if len(train_indices) != 27000 or len(val_indices) != 3000:
        raise ValueError("unexpected known train/validation row counts")
    teacher_args = build_teacher_args(teacher_source, args.seed, split_path, teacher_dir)
    student_configs = {
        "ce_only": build_student_config(student_source, args.seed, split_path, 0.0),
        "standard_kd": build_student_config(student_source, args.seed, split_path, 1.0),
        "scaled_kd": build_student_config(student_source, args.seed, split_path, args.alpha_kd),
    }
    for config in student_configs.values():
        config["teacher_backbone"] = teacher_source["backbone"]
    reference = {key: value for key, value in student_configs["ce_only"].items() if key != "alpha_kd"}
    if any({key: value for key, value in config.items() if key != "alpha_kd"} != reference for config in student_configs.values()):
        raise ValueError("student recipes differ outside alpha_kd")
    teacher_checkpoint = teacher_dir / "teacher.pt"
    if args.dry_run:
        print(json.dumps({
            "dry_run": True, "seed": args.seed, "alpha_kd": args.alpha_kd,
            "split_path": str(split_path), "known_train_samples": len(train_indices),
            "known_validation_samples": len(val_indices), "teacher_fit_calls": 1,
            "unknown_or_test_objectives": False, "teacher": str(teacher_dir),
            "students": {name: {"alpha_kd": config["alpha_kd"], "work_dir": str(student_dirs[name])} for name, config in student_configs.items()},
        }, indent=2, ensure_ascii=False))
        return

    split_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(split_path, split)
    protocol = {
        "purpose": "fresh known-only confirmation of alpha_kd=0.5 transfer",
        "seed": args.seed, "alpha_kd": args.alpha_kd, "split_path": str(split_path),
        "teacher_source_config": str(teacher_source_path), "student_source_config": str(student_source_path),
        "teacher_fit_calls": 1, "unknown_or_test_objectives": False,
        "known_train_samples": len(train_indices), "known_validation_samples": len(val_indices),
        "checkpoint_selection": "known_acc", "arms": {name: {"alpha_kd": config["alpha_kd"], "work_dir": str(student_dirs[name])} for name, config in student_configs.items()},
    }
    write_json(protocol_path, protocol)
    fit_teacher(teacher_args)
    if not teacher_checkpoint.is_file():
        raise FileNotFoundError(teacher_checkpoint)
    protocol["teacher_checkpoint"] = str(teacher_checkpoint)
    protocol["teacher_checkpoint_sha256"] = digest(teacher_checkpoint)
    write_json(protocol_path, protocol)
    for name, config in student_configs.items():
        print(f"[seed={args.seed}] train {name}; teacher already fixed", flush=True)
        fit_student(make_args(config, student_dirs[name], teacher_checkpoint))
        for artifact in ("student.pt", "train_history.json", "train_student_config.json"):
            if not (student_dirs[name] / artifact).is_file():
                raise FileNotFoundError(f"missing {artifact} for {name}")

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    loader = DataLoader(Subset(dataset, val_indices), batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
    checkpoints = {name: (student_dirs[name] / "train_student_config.json", student_dirs[name] / "student.pt") for name in student_configs}
    models = {name: load_teacher(*paths, device)[2] for name, paths in checkpoints.items()}
    values = {name: extract(model, loader, device) for name, model in models.items()}
    reference_ids, reference_labels = values["ce_only"]["indices"], values["ce_only"]["labels"]
    for name, value in values.items():
        if not torch.equal(reference_ids, value["indices"]) or not np.array_equal(reference_labels, value["labels"]):
            raise ValueError(f"validation rows differ for {name}")
    metrics, mechanism = {}, {}
    for name, value in values.items():
        summary = classification_values(value["logits"], value["labels"])
        metrics[name] = {"samples": len(value["labels"]), "accuracy": float(summary["correct"].mean()), "nll": float(summary["nll"].mean()), "representation_geometry": summarize_geometry(value["features"], torch.from_numpy(value["labels"]).long(), len(known_classes))}
        history = read_json(student_dirs[name] / "train_history.json")
        alpha = float(student_configs[name]["alpha_kd"])
        losses = [row.get("train", {}).get("kd") for row in history]
        gradients = [row.get("train", {}).get("gradient_audit_grad_norm_kd") for row in history]
        updates = [row.get("train", {}).get("student_classifier_update_norm") for row in history]
        mechanism[name] = {"epochs_completed": len(history), "alpha_kd": alpha, "effective_weighted_kd_loss": [alpha * value for value in losses], "effective_weighted_kd_gradient_norm": [alpha * value for value in gradients], "classifier_update_norm": updates, "kd_mechanism_verified": bool(alpha == 0.0 or all(value is not None and value > 0 for value in losses + gradients + updates))}
    for name in ("standard_kd", "scaled_kd"):
        metrics[name]["delta_vs_ce_only"] = {key: metrics[name][key] - metrics["ce_only"][key] for key in ("accuracy", "nll")}
    metrics["scaled_kd"]["delta_vs_standard_kd"] = {key: metrics["scaled_kd"][key] - metrics["standard_kd"][key] for key in ("accuracy", "nll")}
    report = {"purpose": protocol["purpose"], "seed": args.seed, "alpha_kd": args.alpha_kd, "split_path": str(split_path), "unknown_or_test_examples_iterated": False, "unknown_or_test_labels_used_for_training_or_selection": False, "known_validation_samples": len(reference_labels), "metrics": metrics, "training_mechanism": mechanism}
    write_json(output_path, report)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
