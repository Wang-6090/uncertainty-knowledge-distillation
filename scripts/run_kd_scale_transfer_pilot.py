"""Train one predeclared KD-scale arm against existing seed-2184 controls."""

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
from scripts.run_teacher_budget_student_transfer import build_student_config, extract, make_args, read_json, write_json  # noqa: E402
from train import fit_student  # noqa: E402


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2184)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--student-source-config", required=True)
    parser.add_argument("--teacher-config", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--existing-ce-config", required=True)
    parser.add_argument("--existing-ce-checkpoint", required=True)
    parser.add_argument("--existing-standard-config", required=True)
    parser.add_argument("--existing-standard-checkpoint", required=True)
    parser.add_argument("--alpha-kd", type=float, default=0.5)
    parser.add_argument("--tag", default="team_a_kd_scale_transfer_20261128")
    parser.add_argument("--output", default=None)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0.0 < args.alpha_kd < 1.0:
        raise ValueError("this pilot requires a single intermediate alpha_kd in (0, 1)")
    split_path = resolved_path(args.split_path)
    source_path = resolved_path(args.student_source_config)
    teacher_config_path = resolved_path(args.teacher_config)
    teacher_checkpoint = resolved_path(args.teacher_checkpoint)
    ce_config_path = resolved_path(args.existing_ce_config)
    ce_checkpoint = resolved_path(args.existing_ce_checkpoint)
    standard_config_path = resolved_path(args.existing_standard_config)
    standard_checkpoint = resolved_path(args.existing_standard_checkpoint)
    required = [split_path, source_path, teacher_config_path, teacher_checkpoint, ce_config_path, ce_checkpoint, standard_config_path, standard_checkpoint]
    if any(not path.is_file() for path in required):
        raise FileNotFoundError(next(path for path in required if not path.is_file()))
    split = read_json(split_path)
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if split.get("protocol") != "semantic_hard" or int(split.get("metadata", {}).get("seed", -1)) != args.seed:
        raise ValueError("split metadata does not match the requested seed")
    if len(known_classes) != 60 or len(novel_classes) != 40 or set(known_classes) & set(novel_classes):
        raise ValueError("expected CIFAR-100 semantic-hard 60/40 classes")
    source = read_json(source_path)
    teacher_config = read_json(teacher_config_path)
    ce_config = read_json(ce_config_path)
    standard_config = read_json(standard_config_path)
    for name, config in (("teacher", teacher_config), ("ce", ce_config), ("standard", standard_config)):
        if int(config.get("seed", -1)) != args.seed or resolved_path(config.get("split_path", "")) != split_path:
            raise ValueError(f"{name} config seed/split mismatch")
    if teacher_config.get("backbone") != source.get("teacher_backbone"):
        raise ValueError("teacher backbone does not match student source")
    if source.get("backbone") != "resnet18" or int(source.get("epochs", -1)) != 4 or source.get("transform_profile") != "cifar":
        raise ValueError("student source is not the registered four-epoch CIFAR recipe")
    if ce_config.get("kd_mode") != "standard" or standard_config.get("kd_mode") != "standard":
        raise ValueError("existing controls must use standard KD mode")
    if float(ce_config.get("alpha_kd", -1)) != 0.0 or float(standard_config.get("alpha_kd", -1)) != 1.0:
        raise ValueError("existing controls do not have alpha_kd 0 and 1")
    payload = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False)
    if payload.get("known_classes") != known_classes or payload.get("novel_classes") != novel_classes:
        raise ValueError("teacher checkpoint classes do not match split")

    config = build_student_config(source, args.seed, split_path, args.alpha_kd)
    run_dir = ROOT / "runs" / f"{args.tag}_s{args.seed}_alpha{args.alpha_kd:g}"
    output_path = resolved_path(args.output or ROOT / "analysis" / f"{args.tag}_s{args.seed}_alpha{args.alpha_kd:g}.json")
    protocol_path = ROOT / "analysis" / f"{args.tag}_s{args.seed}_alpha{args.alpha_kd:g}_protocol.json"
    existing = [run_dir, output_path, protocol_path]
    if any(path.exists() for path in existing):
        raise FileExistsError("refusing to overwrite existing output: " + ", ".join(map(str, existing)))

    data_root = Path(source["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(source["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    train_indices, val_indices = split_known_indices(len(dataset), 0.1, args.seed)
    if len(train_indices) != 27000 or len(val_indices) != 3000:
        raise ValueError("unexpected known train/validation row counts")
    if args.dry_run:
        print(json.dumps({
            "dry_run": True, "seed": args.seed, "alpha_kd": args.alpha_kd,
            "known_train_samples": len(train_indices), "known_validation_samples": len(val_indices),
            "teacher_fit_calls": 0, "unknown_or_test_training": False,
            "new_run": str(run_dir), "existing_controls": {"ce": str(ce_checkpoint), "standard": str(standard_checkpoint)},
        }, indent=2, ensure_ascii=False))
        return

    protocol = {
        "purpose": "known-only single-point KD coefficient transfer pilot",
        "seed": args.seed, "alpha_kd": args.alpha_kd, "split_path": str(split_path),
        "teacher_config": str(teacher_config_path), "teacher_checkpoint": str(teacher_checkpoint),
        "teacher_checkpoint_sha256": digest(teacher_checkpoint), "teacher_fit_calls": 0,
        "unknown_or_test_training": False, "known_train_samples": len(train_indices),
        "known_validation_samples": len(val_indices), "checkpoint_selection": "known_acc",
        "existing_controls": {"ce": str(ce_checkpoint), "standard": str(standard_checkpoint)},
        "new_run": str(run_dir),
    }
    write_json(protocol_path, protocol)
    print(f"[seed={args.seed}] train alpha_kd={args.alpha_kd}; teacher training disabled", flush=True)
    fit_student(make_args(config, run_dir, teacher_checkpoint))
    for artifact in ("student.pt", "train_history.json", "train_student_config.json"):
        if not (run_dir / artifact).is_file():
            raise FileNotFoundError(f"training did not produce {artifact}")
    saved = read_json(run_dir / "train_student_config.json")
    if float(saved.get("alpha_kd", -1)) != args.alpha_kd or saved.get("kd_mode") != "standard":
        raise ValueError("saved student config does not match the declared scale treatment")

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    loader = DataLoader(Subset(dataset, val_indices), batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
    checkpoints = {"ce_only": (ce_config_path, ce_checkpoint), "standard_kd": (standard_config_path, standard_checkpoint), "scaled_kd": (run_dir / "train_student_config.json", run_dir / "student.pt")}
    models = {name: load_teacher(config_path, checkpoint_path, device)[2] for name, (config_path, checkpoint_path) in checkpoints.items()}
    values = {name: extract(model, loader, device) for name, model in models.items()}
    reference_ids = values["ce_only"]["indices"]
    reference_labels = values["ce_only"]["labels"]
    for name, value in values.items():
        if not torch.equal(reference_ids, value["indices"]) or not np.array_equal(reference_labels, value["labels"]):
            raise ValueError(f"validation rows differ for {name}")
    metrics, mechanism = {}, {}
    for name, value in values.items():
        summary = classification_values(value["logits"], value["labels"])
        metrics[name] = {
            "samples": len(value["labels"]), "accuracy": float(summary["correct"].mean()),
            "nll": float(summary["nll"].mean()),
            "representation_geometry": summarize_geometry(value["features"], torch.from_numpy(value["labels"]).long(), len(known_classes)),
        }
    for name in ("standard_kd", "scaled_kd"):
        history = read_json((standard_checkpoint.parent if name == "standard_kd" else run_dir) / "train_history.json")
        losses = [row.get("train", {}).get("kd") for row in history]
        gradients = [row.get("train", {}).get("gradient_audit_grad_norm_kd") for row in history]
        updates = [row.get("train", {}).get("student_classifier_update_norm") for row in history]
        alpha = float(read_json(checkpoints[name][0])["alpha_kd"])
        mechanism[name] = {
            "epochs_completed": len(history), "alpha_kd": alpha,
            "effective_weighted_kd_loss": [alpha * value for value in losses],
            "effective_weighted_kd_gradient_norm": [alpha * value for value in gradients],
            "classifier_update_norm": updates,
            "kd_mechanism_verified": bool(all(value is not None and value > 0 for value in losses + gradients + updates)),
        }
    mechanism["ce_only"] = {"alpha_kd": 0.0, "kd_mechanism_verified": False}
    for name in ("standard_kd", "scaled_kd"):
        metrics[name]["delta_vs_ce_only"] = {
            "accuracy": metrics[name]["accuracy"] - metrics["ce_only"]["accuracy"],
            "nll": metrics[name]["nll"] - metrics["ce_only"]["nll"],
        }
    metrics["scaled_kd"]["delta_vs_standard_kd"] = {
        key: metrics["scaled_kd"][key] - metrics["standard_kd"][key]
        for key in ("accuracy", "nll")
    }
    report = {
        "purpose": protocol["purpose"], "seed": args.seed, "alpha_kd": args.alpha_kd,
        "split_path": str(split_path), "test_split_instantiated": False,
        "unknown_or_test_examples_iterated": False, "known_validation_samples": len(reference_labels),
        "metrics": metrics, "training_mechanism": mechanism,
    }
    write_json(output_path, report)
    print(json.dumps(report["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
