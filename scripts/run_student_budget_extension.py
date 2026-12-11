"""Run a fixed known-only 15-epoch CE versus standard-KD budget screen."""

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


def history_signature(path: Path) -> list[dict[str, float]]:
    history = read_json(path)
    return [
        {
            "epoch": int(row["epoch"]),
            "known_acc": float(row["validation"]["known_acc"]),
            "train_ce": float(row["train"]["ce"]),
            "train_kd": float(row["train"]["kd"]),
        }
        for row in history[:4]
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolved_path(args.split_path)
    source_path = resolved_path(args.student_source_config)
    teacher_run = resolved_path(args.teacher_run_dir)
    teacher_config_path = teacher_run / "train_teacher_config.json"
    teacher_history_path = teacher_run / "train_history.json"
    teacher_checkpoint = teacher_run / "teacher.pt"
    required = [split_path, source_path, teacher_config_path, teacher_history_path, teacher_checkpoint]
    absent = [path for path in required if not path.is_file()]
    if absent:
        raise FileNotFoundError("registered input missing: " + ", ".join(map(str, absent)))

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
    teacher_history = read_json(teacher_history_path)
    teacher_payload = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False)
    if (int(teacher_config.get("seed", -1)) != args.seed
            or resolved_path(teacher_config.get("split_path", "")) != split_path
            or int(teacher_config.get("epochs", -1)) != 15
            or not teacher_config.get("known_only_teacher_data")
            or teacher_config.get("dataset") != "cifar100"
            or len(teacher_history) != 15
            or teacher_payload.get("known_classes") != known_classes
            or teacher_payload.get("novel_classes") != novel_classes):
        raise ValueError("online teacher is not the registered known-only seed-matched 15-epoch checkpoint")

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
        raise ValueError("online teacher architecture does not match student teacher_backbone")

    configs = {
        "ce_only": build_student_config(source, args.seed, split_path, 0.0),
        "standard_kd_online": build_student_config(source, args.seed, split_path, 1.0),
    }
    for config in configs.values():
        config["epochs"] = args.student_epochs
        config["known_only_student_data"] = True
    reference = {key: value for key, value in configs["ce_only"].items() if key != "alpha_kd"}
    if {key: value for key, value in configs["standard_kd_online"].items() if key != "alpha_kd"} != reference:
        raise ValueError("student arms differ outside registered KD activation")

    run_dirs = {
        arm: ROOT / "runs" / f"{args.tag}_s{args.seed}_{arm}"
        for arm in configs
    }
    protocol_path = ROOT / "analysis" / f"{args.tag}_s{args.seed}_protocol.json"
    output_path = resolved_path(args.output)
    existing_runs = [path for path in run_dirs.values() if path.exists()]
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {output_path}")
    if existing_runs and not args.resume:
        existing = existing_runs
        raise FileExistsError("refusing to overwrite registered outputs: " + ", ".join(map(str, existing)))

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
    dry_run = {
        "dry_run": True,
        "seed": args.seed,
        "split_sha256": split_sha,
        "known_train_samples": len(train_indices),
        "known_validation_samples": len(val_indices),
        "student_epochs": args.student_epochs,
        "training_batches_per_epoch": (27000 + int(source["batch_size"]) - 1) // int(source["batch_size"]),
        "teacher_fit_calls": 0,
        "unknown_test_dataset_constructed": False,
        "arms": {arm: {"alpha_kd": float(config["alpha_kd"]), "teacher": str(teacher_checkpoint)}
                 for arm, config in configs.items()},
        "outputs": {arm: str(path) for arm, path in run_dirs.items()},
        "first_four_epoch_reference_runs": {
            "ce_only": str(ROOT / "runs" / "team_a_ema_teacher_student_transfer_20261201_s2189_ce_only"),
            "standard_kd_online": str(ROOT / "runs" / "team_a_ema_teacher_student_transfer_20261201_s2189_standard_kd_online"),
        },
    }
    if args.dry_run:
        return dry_run

    protocol = {
        **{key: value for key, value in dry_run.items() if key != "dry_run"},
        "protocol_path": str(protocol_path),
        "source_config": {"path": str(source_path), "sha256": digest(source_path)},
        "teacher_config": {"path": str(teacher_config_path), "sha256": digest(teacher_config_path)},
        "teacher_checkpoint": {"path": str(teacher_checkpoint), "sha256": digest(teacher_checkpoint)},
        "runner_sha256": digest(Path(__file__).resolve()),
    }
    completed_arms: set[str] = set()
    if protocol_path.is_file():
        prior = read_json(protocol_path)
        checks = {
            "seed": args.seed,
            "split_sha256": split_sha,
            "student_epochs": args.student_epochs,
            "teacher_fit_calls": 0,
            "unknown_test_dataset_constructed": False,
            "source_config": protocol["source_config"],
            "teacher_config": protocol["teacher_config"],
            "teacher_checkpoint": protocol["teacher_checkpoint"],
        }
        if any(prior.get(key) != expected for key, expected in checks.items()):
            raise ValueError("existing protocol record does not match this registered run")
        for arm, run_dir in run_dirs.items():
            artifacts = [run_dir / name for name in ("student.pt", "train_history.json", "train_student_config.json")]
            present = [path.is_file() for path in artifacts]
            if all(present):
                saved = read_json(artifacts[2])
                if (int(saved.get("seed", -1)) != args.seed
                        or int(saved.get("epochs", -1)) != args.student_epochs
                        or resolved_path(saved.get("split_path", "")) != split_path
                        or float(saved.get("alpha_kd", -1)) != float(configs[arm]["alpha_kd"])
                        or saved.get("kd_mode") != "standard"
                        or not saved.get("known_only_student_data", False)):
                    raise ValueError(f"completed arm config is inconsistent: {arm}")
                history = read_json(artifacts[1])
                if len(history) != args.student_epochs:
                    raise ValueError(f"completed arm history is incomplete: {arm}")
                completed_arms.add(arm)
            elif any(present):
                raise FileExistsError(f"incomplete artifacts exist for {arm}; refusing unsafe resume")
            elif run_dir.exists() and any(run_dir.iterdir()):
                raise FileExistsError(f"unrecognized partial output exists for {arm}: {run_dir}")
        protocol = prior
    else:
        write_json(protocol_path, protocol)
    for arm, config in configs.items():
        if arm in completed_arms:
            print(f"[seed={args.seed}] reuse completed {arm}; no retraining", flush=True)
            continue
        print(f"[seed={args.seed}] train {arm} for {args.student_epochs} epochs; teacher fitting disabled", flush=True)
        fit_student(make_args(config, run_dirs[arm], teacher_checkpoint))
        for artifact in ("student.pt", "train_history.json", "train_student_config.json"):
            if not (run_dirs[arm] / artifact).is_file():
                raise FileNotFoundError(f"training did not produce {artifact} for {arm}")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    validation_loader = DataLoader(
        Subset(known_data, val_indices), batch_size=args.eval_batch_size,
        shuffle=False, num_workers=0, pin_memory=device.type == "cuda",
    )
    models = {
        arm: load_teacher(run_dirs[arm] / "train_student_config.json", run_dirs[arm] / "student.pt", device)[2]
        for arm in configs
    }
    values = {arm: extract(model, validation_loader, device) for arm, model in models.items()}
    ref_ids, ref_labels = values["ce_only"]["indices"], values["ce_only"]["labels"]
    for arm, value in values.items():
        if not torch.equal(ref_ids, value["indices"]) or not np.array_equal(ref_labels, value["labels"]):
            raise ValueError(f"validation sample identities differ for {arm}")

    metrics, mechanism = {}, {}
    for arm, value in values.items():
        cls = classification_values(value["logits"], value["labels"])
        metrics[arm] = {
            "samples": len(value["labels"]),
            "accuracy": float(cls["correct"].mean()),
            "nll": float(cls["nll"].mean()),
            "geometry": summarize_geometry(value["features"], torch.as_tensor(value["labels"]), 60),
        }
        history = read_json(run_dirs[arm] / "train_history.json")
        alpha = float(read_json(run_dirs[arm] / "train_student_config.json")["alpha_kd"])
        mechanism[arm] = {
            "epochs_completed": len(history),
            "alpha_kd": alpha,
            "validation_accuracy_by_epoch": [float(row["validation"]["known_acc"]) for row in history],
            "train_ce_by_epoch": [float(row["train"]["ce"]) for row in history],
            "train_kd_by_epoch": [float(row["train"]["kd"]) for row in history],
            "kd_gradient_norm_by_epoch": [row["train"].get("gradient_audit_grad_norm_kd") for row in history],
            "classifier_update_norm_by_epoch": [row["train"].get("student_classifier_update_norm") for row in history],
        }

    reference_dirs = dry_run["first_four_epoch_reference_runs"]
    first_four = {}
    for arm, ref_dir in reference_dirs.items():
        new_sig = history_signature(run_dirs[arm] / "train_history.json")
        ref_sig = history_signature(Path(ref_dir) / "train_history.json")
        if len(new_sig) != 4 or len(ref_sig) != 4:
            raise ValueError(f"first-four-epoch history is incomplete for {arm}")
        deltas = [
            {key: new[key] - old[key] for key in ("known_acc", "train_ce", "train_kd")}
            for new, old in zip(new_sig, ref_sig)
        ]
        first_four[arm] = {
            "new": new_sig,
            "reference": ref_sig,
            "deltas": deltas,
            "reproduced_within_1e_6": all(abs(delta[key]) <= 1e-6 for delta in deltas for key in delta),
        }

    delta = {
        "accuracy": metrics["standard_kd_online"]["accuracy"] - metrics["ce_only"]["accuracy"],
        "nll": metrics["standard_kd_online"]["nll"] - metrics["ce_only"]["nll"],
        "normalized_within_cosine_distance_mean": (
            metrics["standard_kd_online"]["geometry"]["normalized_within_cosine_distance_mean"]
            - metrics["ce_only"]["geometry"]["normalized_within_cosine_distance_mean"]),
        "normalized_between_total_scatter_ratio": (
            metrics["standard_kd_online"]["geometry"]["normalized_between_total_scatter_ratio"]
            - metrics["ce_only"]["geometry"]["normalized_between_total_scatter_ratio"]),
    }
    kd_history = mechanism["standard_kd_online"]
    kd_valid = bool(
        kd_history["epochs_completed"] == args.student_epochs
        and all(value is not None and value > 0 for value in kd_history["train_kd_by_epoch"])
        and all(value is not None and value > 0 for value in kd_history["kd_gradient_norm_by_epoch"])
        and all(value is not None and value > 0 for value in kd_history["classifier_update_norm_by_epoch"])
    )
    first_four_match = all(value["reproduced_within_1e_6"] for value in first_four.values())
    gates = {
        "both_arms_complete_15_epochs": all(item["epochs_completed"] == args.student_epochs for item in mechanism.values()),
        "standard_kd_mechanism_valid_all_epochs": kd_valid,
        "first_four_epoch_histories_reproduced": first_four_match,
        "kd_within_1pp_accuracy_of_ce": delta["accuracy"] >= -0.01,
        "kd_nll_increase_at_most_0_05": delta["nll"] <= 0.05,
    }
    report = {
        "purpose": "exploratory known-only student-budget extension screen",
        "seed": args.seed,
        "split_sha256": split_sha,
        "known_train_samples": len(train_indices),
        "known_validation_samples": len(ref_labels),
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "teacher_fit_calls": 0,
        "checkpoint_selection": "known_acc",
        "metrics": metrics,
        "standard_kd_minus_ce": delta,
        "training_mechanism": mechanism,
        "first_four_epoch_reproduction": first_four,
        "registered_gates": gates,
        "budget_screen_pass": all(gates.values()),
        "downstream_registration_eligible": False,
    }
    write_json(output_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2189)
    parser.add_argument("--split-path", default="splits/semantic_hard/seed2189/cifar100_60_40_semantic_hard.json")
    parser.add_argument("--expected-split-sha256", default="28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67")
    parser.add_argument("--student-source-config", default="runs/team_a_frozen_encoder_student_transfer_20261128_s2184_ce_only/train_student_config.json")
    parser.add_argument("--teacher-run-dir", default="runs/team_a_teacher_ema_20261201_s2189_confirmation")
    parser.add_argument("--student-epochs", type=int, default=15)
    parser.add_argument("--tag", default="team_a_student_budget_extension_20261202")
    parser.add_argument("--output", default=None)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse verified completed arms from the matching protocol.")
    args = parser.parse_args()
    if args.output is None:
        args.output = str(ROOT / "analysis" / f"{args.tag}_s{args.seed}.json")
    if args.student_epochs != 15:
        parser.error("this registered screen fixes the student budget at 15 epochs")
    if not args.resume and (ROOT / "analysis" / f"{args.tag}_s{args.seed}_protocol.json").exists() and not args.dry_run:
        parser.error("matching protocol already exists; pass --resume to verify and continue it")
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
