"""Run the registered known-only online-versus-EMA student transfer screen."""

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
from scripts.run_teacher_budget_student_transfer import (  # noqa: E402
    build_student_config,
    extract,
    make_args,
    read_json,
)
from train import fit_student  # noqa: E402


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolved_path(args.split_path)
    source_path = resolved_path(args.student_source_config)
    teacher_run = resolved_path(args.teacher_run_dir)
    teacher_config_path = teacher_run / "train_teacher_config.json"
    online_path, ema_path = teacher_run / "teacher.pt", teacher_run / "teacher_ema.pt"
    required = [split_path, source_path, teacher_config_path, online_path, ema_path]
    absent = [path for path in required if not path.is_file()]
    if absent:
        raise FileNotFoundError("required registered input missing: " + ", ".join(map(str, absent)))

    split_bytes = split_path.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest().upper()
    if split_sha != args.expected_split_sha256.upper():
        raise ValueError("registered semantic-hard split SHA-256 mismatch")
    split = json.loads(split_bytes)
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if (split.get("protocol") != "semantic_hard"
            or int(split.get("metadata", {}).get("seed", -1)) != args.seed
            or len(known_classes) != 60 or len(novel_classes) != 40
            or len(set(known_classes)) != 60 or set(known_classes) & set(novel_classes)):
        raise ValueError("split must be the registered disjoint semantic-hard CIFAR-100 60/40 split")

    teacher_config = read_json(teacher_config_path)
    history_path = teacher_run / "train_history.json"
    if not history_path.is_file():
        raise FileNotFoundError(history_path)
    history = read_json(history_path)
    online_payload = torch.load(online_path, map_location="cpu", weights_only=False)
    ema_payload = torch.load(ema_path, map_location="cpu", weights_only=False)
    if (int(teacher_config.get("seed", -1)) != args.seed
            or resolved_path(teacher_config.get("split_path", "")) != split_path
            or int(teacher_config.get("epochs", -1)) != 15
            or float(teacher_config.get("teacher_ema_decay", 0.0)) != 0.99
            or not teacher_config.get("known_only_teacher_data")
            or teacher_config.get("dataset") != "cifar100"
            or len(history) != 15):
        raise ValueError("teacher config/history does not match the registered known-only EMA run")
    for arm, payload in (("online", online_payload), ("ema", ema_payload)):
        if (not isinstance(payload, dict) or not isinstance(payload.get("model"), dict)
                or payload.get("known_classes") != known_classes
                or payload.get("novel_classes") != novel_classes):
            raise ValueError(f"{arm} teacher checkpoint structure or class lists mismatch")
    if (not ema_payload.get("finalization_complete", False)
            or "prototypes" not in ema_payload or "gaussian_stats" not in ema_payload):
        raise ValueError("EMA checkpoint finalization/statistics marker is missing")
    online_best = max(history, key=lambda row: float(row["validation"]["known_acc"]))
    ema_best = max(history, key=lambda row: float(row["ema_validation"]["known_acc"]))
    if (int(teacher_config.get("best_epoch", -1)) != int(online_best["epoch"])
            or int(teacher_config.get("ema_best_epoch", -1)) != int(ema_best["epoch"])
            or int(ema_payload.get("ema_best_epoch", -1)) != int(ema_best["epoch"])):
        raise ValueError("teacher checkpoint best-epoch metadata does not match saved history")

    source = read_json(source_path)
    if (source.get("dataset") != "cifar100" or int(source.get("num_known", -1)) != 60
            or source.get("backbone") != "resnet18" or int(source.get("epochs", -1)) != 4
            or source.get("transform_profile") != "cifar"
            or source.get("checkpoint_selection") != "known_acc"
            or float(source.get("calibration_ratio", 0.0)) != 0.0):
        raise ValueError("student source config is not the registered four-epoch known-only recipe")
    for field in ("dataset", "data_root", "num_known", "image_size", "transform_profile", "batch_size"):
        if teacher_config.get(field) != source.get(field):
            raise ValueError(f"teacher and student differ on shared protocol field {field}")
    if teacher_config.get("backbone") != source.get("teacher_backbone"):
        raise ValueError("frozen teacher architecture does not match student teacher_backbone")

    configs = {
        "ce_only": build_student_config(source, args.seed, split_path, 0.0),
        "standard_kd_online": build_student_config(source, args.seed, split_path, 1.0),
        "standard_kd_ema": build_student_config(source, args.seed, split_path, 1.0),
    }
    for config in configs.values():
        config["known_only_student_data"] = True
    reference = {k: v for k, v in configs["ce_only"].items() if k != "alpha_kd"}
    if any({k: v for k, v in config.items() if k != "alpha_kd"} != reference for config in configs.values()):
        raise ValueError("student arms are not matched outside registered KD activation")
    run_dirs = {arm: ROOT / "runs" / f"{args.tag}_s{args.seed}_{arm}" for arm in configs}
    output_path = resolved_path(args.output)
    protocol_path = ROOT / "analysis" / f"{args.tag}_s{args.seed}_protocol.json"
    protected = [*run_dirs.values(), protocol_path]
    existing = [path for path in protected if path.exists()]
    if existing and not args.resume:
        raise FileExistsError("refusing to overwrite registered training outputs: " + ", ".join(map(str, existing)))
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {output_path}")

    data_root = Path(source["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    known_data = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(source["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    train_indices, val_indices = split_known_indices(len(known_data), 0.1, args.seed)
    if (len(train_indices), len(val_indices)) != (27000, 3000):
        raise ValueError("expected exactly 27,000 known-train and 3,000 known-validation rows")
    arms = {
        "ce_only": {"teacher": str(online_path), "alpha_kd": 0.0},
        "standard_kd_online": {"teacher": str(online_path), "alpha_kd": 1.0},
        "standard_kd_ema": {"teacher": str(ema_path), "alpha_kd": 1.0},
    }
    dry_run_result = {
        "dry_run": True, "seed": args.seed, "split_path": str(split_path),
        "split_sha256": split_sha, "known_train_samples": len(train_indices),
        "known_validation_samples": len(val_indices), "student_epochs": 4,
        "training_batches_per_epoch": (27000 + int(source["batch_size"]) - 1) // int(source["batch_size"]),
        "teacher_fit_calls": 0, "unknown_test_dataset_constructed": False,
        "arms": arms, "outputs": {arm: str(path) for arm, path in run_dirs.items()},
    }
    completed_arms: set[str] = set()
    if args.resume:
        if not protocol_path.is_file():
            raise FileNotFoundError("--resume requires the original protocol record")
        prior_protocol = read_json(protocol_path)
        if (int(prior_protocol.get("seed", -1)) != args.seed
                or prior_protocol.get("split_sha256") != split_sha
                or prior_protocol.get("teacher_checkpoints", {}).get("online", {}).get("sha256") != digest(online_path)
                or prior_protocol.get("teacher_checkpoints", {}).get("ema", {}).get("sha256") != digest(ema_path)):
            raise ValueError("existing protocol does not match the registered split/teacher checkpoints")
        for arm, run_dir in run_dirs.items():
            artifacts = [run_dir / name for name in ("student.pt", "train_history.json", "train_student_config.json")]
            present = [path.is_file() for path in artifacts]
            if all(present):
                saved = read_json(artifacts[2])
                if (int(saved.get("seed", -1)) != args.seed
                        or resolved_path(saved.get("split_path", "")) != split_path
                        or float(saved.get("alpha_kd", -1)) != float(configs[arm]["alpha_kd"])
                        or saved.get("kd_mode") != "standard"
                        or not saved.get("known_only_student_data", False)):
                    raise ValueError(f"completed arm config is inconsistent: {arm}")
                completed_arms.add(arm)
            elif any(present):
                raise FileExistsError(f"incomplete artifacts exist for {arm}; refusing unsafe resume")
            elif run_dir.exists() and any(run_dir.iterdir()):
                raise FileExistsError(f"unrecognized partial output exists for {arm}: {run_dir}")

    if args.dry_run:
        dry_run_result["completed_arms_reused"] = sorted(completed_arms)
        dry_run_result["arms_to_run"] = [arm for arm in configs if arm not in completed_arms]
        return dry_run_result

    protocol = {
        **{k: v for k, v in dry_run_result.items() if k != "dry_run"},
        "student_source_config": str(source_path), "teacher_config": str(teacher_config_path),
        "teacher_checkpoints": {
            "online": {"path": str(online_path), "sha256": digest(online_path)},
            "ema": {"path": str(ema_path), "sha256": digest(ema_path)},
        },
        "teacher_fit_calls": 0, "unknown_or_test_training": False,
        "checkpoint_selection": "known_acc", "temperature": float(source["temperature"]),
    }
    if not protocol_path.exists():
        write_json(protocol_path, protocol)
    teacher_for_arm = {"ce_only": online_path, "standard_kd_online": online_path, "standard_kd_ema": ema_path}
    for arm, config in configs.items():
        if arm in completed_arms:
            print(f"[seed={args.seed}] reuse completed {arm}; no retraining", flush=True)
            continue
        print(f"[seed={args.seed}] train {arm}; teacher fitting disabled", flush=True)
        fit_student(make_args(config, run_dirs[arm], teacher_for_arm[arm]))
        for artifact in ("student.pt", "train_history.json", "train_student_config.json"):
            if not (run_dirs[arm] / artifact).is_file():
                raise FileNotFoundError(f"training did not produce {artifact} for {arm}")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    validation_loader = DataLoader(
        Subset(known_data, val_indices), batch_size=args.eval_batch_size, shuffle=False,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    models = {}
    for arm, run_dir in run_dirs.items():
        _config, _payload, models[arm] = load_teacher(run_dir / "train_student_config.json", run_dir / "student.pt", device)
    values = {arm: extract(model, validation_loader, device) for arm, model in models.items()}
    ref_ids, ref_labels = values["ce_only"]["indices"], values["ce_only"]["labels"]
    for arm, value in values.items():
        if not torch.equal(ref_ids, value["indices"]) or not np.array_equal(ref_labels, value["labels"]):
            raise ValueError(f"validation sample identities differ for {arm}")
    metrics = {}
    mechanism = {}
    for arm, value in values.items():
        cls = classification_values(value["logits"], value["labels"])
        metrics[arm] = {
            "samples": len(value["labels"]), "accuracy": float(cls["correct"].mean()),
            "nll": float(cls["nll"].mean()),
            "geometry": summarize_geometry(value["features"], torch.as_tensor(value["labels"]), 60),
        }
        history = read_json(run_dirs[arm] / "train_history.json")
        alpha = float(read_json(run_dirs[arm] / "train_student_config.json")["alpha_kd"])
        losses = [entry.get("train", {}).get("kd") for entry in history]
        gradients = [entry.get("train", {}).get("gradient_audit_grad_norm_kd") for entry in history]
        updates = [entry.get("train", {}).get("student_classifier_update_norm") for entry in history]
        mechanism[arm] = {
            "epochs_completed": len(history), "alpha_kd": alpha,
            "raw_unweighted_kd_loss": losses, "raw_unweighted_kd_gradient_norm": gradients,
            "total_classifier_update_norm": updates,
            "kd_mechanism_verified": bool(alpha > 0 and len(history) == 4
                and all(x is not None and x > 0 for x in losses)
                and all(x is not None and x > 0 for x in gradients)
                and all(x is not None and x > 0 for x in updates)),
        }
    def delta(left: str, right: str) -> dict[str, float]:
        return {
            "accuracy": metrics[left]["accuracy"] - metrics[right]["accuracy"],
            "nll": metrics[left]["nll"] - metrics[right]["nll"],
            "normalized_within_cosine_distance_mean": (
                metrics[left]["geometry"]["normalized_within_cosine_distance_mean"]
                - metrics[right]["geometry"]["normalized_within_cosine_distance_mean"]),
            "normalized_between_total_scatter_ratio": (
                metrics[left]["geometry"]["normalized_between_total_scatter_ratio"]
                - metrics[right]["geometry"]["normalized_between_total_scatter_ratio"]),
        }
    ema_online, ema_ce = delta("standard_kd_ema", "standard_kd_online"), delta("standard_kd_ema", "ce_only")
    gates = {
        "ema_kd_vs_online_accuracy_plus_1pp": ema_online["accuracy"] >= 0.01,
        "ema_kd_vs_online_nll_delta_at_most_0_02": ema_online["nll"] <= 0.02,
        "ema_kd_vs_online_within_regression_at_most_0_02": ema_online["normalized_within_cosine_distance_mean"] <= 0.02,
        "ema_kd_vs_online_scatter_drop_at_most_0_02": ema_online["normalized_between_total_scatter_ratio"] >= -0.02,
        "both_kd_mechanisms_valid": all(mechanism[a]["kd_mechanism_verified"] for a in ("standard_kd_online", "standard_kd_ema")),
        "ema_kd_vs_ce_accuracy_drop_at_most_1pp": ema_ce["accuracy"] >= -0.01,
        "ema_kd_vs_ce_nll_increase_at_most_0_05": ema_ce["nll"] <= 0.05,
        "ema_kd_vs_ce_within_regression_at_most_0_02": ema_ce["normalized_within_cosine_distance_mean"] <= 0.02,
        "ema_kd_vs_ce_scatter_drop_at_most_0_02": ema_ce["normalized_between_total_scatter_ratio"] >= -0.02,
    }
    report = {
        "purpose": "registered known-only EMA teacher-to-student transfer screen",
        "seed": args.seed, "split_path": str(split_path), "split_sha256": split_sha,
        "known_train_samples": len(train_indices), "known_validation_samples": len(ref_labels),
        "unknown_test_dataset_constructed": False, "unknown_test_examples_iterated": False,
        "teacher_fit_calls": 0, "checkpoint_selection": "known_acc", "arms": arms,
        "metrics": metrics, "deltas": {"ema_kd_minus_online_kd": ema_online, "ema_kd_minus_ce": ema_ce},
        "training_mechanism": mechanism, "registered_gates": gates,
        "screen_pass": all(gates[k] for k in list(gates)[:5]),
        "downstream_registration_eligible": all(gates.values()),
    }
    write_json(output_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2189)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--expected-split-sha256", required=True)
    parser.add_argument("--student-source-config", required=True)
    parser.add_argument("--teacher-run-dir", required=True)
    parser.add_argument("--tag", default="team_a_ema_teacher_student_transfer_20261201")
    parser.add_argument("--output", default=None)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse verified completed arms and run only missing arms.")
    args = parser.parse_args()
    if args.output is None:
        args.output = str(ROOT / "analysis" / f"{args.tag}_s{args.seed}.json")
    result = run(args)
    print(json.dumps(result if args.dry_run else result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
