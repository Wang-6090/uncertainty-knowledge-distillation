"""Audit online versus EMA teacher checkpoints on known validation only."""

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
from scripts.audit_teacher_frozen_encoder_pilot import extract  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402
from scripts.audit_teacher_uncertainty_shared_encoder_ablation import calibration_metrics  # noqa: E402


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolved_path(args.split_path)
    split_bytes = split_path.read_bytes()
    split = json.loads(split_bytes)
    split_sha = hashlib.sha256(split_bytes).hexdigest().upper()
    if split_sha != args.expected_split_sha256.upper():
        raise ValueError("registered split SHA-256 mismatch")
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if (
        split.get("protocol") != "semantic_hard"
        or int(split.get("metadata", {}).get("seed", -1)) != args.seed
        or len(known_classes) != 60
        or len(novel_classes) != 40
        or set(known_classes) & set(novel_classes)
    ):
        raise ValueError("expected registered semantic-hard CIFAR-100 60/40 split")

    run_dir = resolved_path(args.run_dir)
    config_path = run_dir / "train_teacher_config.json"
    history_path = run_dir / "train_history.json"
    config, history = read_json(config_path), read_json(history_path)
    if len(history) != 15 or int(config.get("epochs", -1)) != 15:
        raise ValueError("teacher EMA pilot did not complete 15 epochs")
    if (
        int(config.get("seed", -1)) != args.seed
        or resolved_path(config["split_path"]) != split_path
        or not config.get("known_only_teacher_data")
        or float(config.get("teacher_ema_decay", 0.0)) != 0.99
        or config.get("dataset") != "cifar100"
    ):
        raise ValueError("teacher config does not match registered EMA protocol")

    online_history = max(history, key=lambda row: float(row["validation"]["known_acc"]))
    ema_history = max(history, key=lambda row: float(row["ema_validation"]["known_acc"]))
    if int(config.get("best_epoch", -1)) != int(online_history["epoch"]):
        raise ValueError("online best epoch does not match history")
    if int(config.get("ema_best_epoch", -1)) != int(ema_history["epoch"]):
        raise ValueError("EMA best epoch does not match history")

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    models, payloads = {}, {}
    for arm, checkpoint_path in {
        "online": run_dir / "teacher.pt",
        "ema": run_dir / "teacher_ema.pt",
    }.items():
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"missing {arm} checkpoint: {checkpoint_path}")
        _loaded_config, payload, model = load_teacher(config_path, checkpoint_path, device)
        if payload.get("known_classes") != known_classes or payload.get("novel_classes") != novel_classes:
            raise ValueError(f"{arm} checkpoint class lists mismatch")
        models[arm], payloads[arm] = model, payload
    if not payloads["ema"].get("finalization_complete", False):
        raise ValueError("EMA checkpoint finalization is incomplete")
    if "prototypes" not in payloads["ema"] or "gaussian_stats" not in payloads["ema"]:
        raise ValueError("EMA checkpoint is missing known-only prototype/statistics artifacts")
    if int(payloads["ema"].get("ema_best_epoch", -1)) != int(ema_history["epoch"]):
        raise ValueError("EMA checkpoint epoch does not match history")

    data_root = Path(config["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(config["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    train_indices, val_indices = split_known_indices(len(dataset), 0.1, args.seed)
    if len(train_indices) != 27000 or len(val_indices) != 3000:
        raise ValueError("unexpected known-only train/validation row counts")
    loader = DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size, shuffle=False, num_workers=0)
    values = {arm: extract(model, loader, device) for arm, model in models.items()}
    if not np.array_equal(values["online"]["indices"], values["ema"]["indices"]):
        raise ValueError("online and EMA validation sample identities differ")
    if not np.array_equal(values["online"]["labels"], values["ema"]["labels"]):
        raise ValueError("online and EMA validation labels differ")

    metrics: dict[str, Any] = {}
    for arm, value in values.items():
        classification = classification_values(value["logits"], value["labels"])
        metrics[arm] = {
            "samples": int(len(value["labels"])),
            "accuracy": float(classification["correct"].mean()),
            "nll": float(classification["nll"].mean()),
            "calibration": calibration_metrics(value["logits"], value["labels"]),
            "geometry": summarize_geometry(value["features"], torch.as_tensor(value["labels"]), len(known_classes)),
        }
    delta = {
        "accuracy": metrics["ema"]["accuracy"] - metrics["online"]["accuracy"],
        "nll": metrics["ema"]["nll"] - metrics["online"]["nll"],
        "normalized_within_cosine_distance_mean": (
            metrics["ema"]["geometry"]["normalized_within_cosine_distance_mean"]
            - metrics["online"]["geometry"]["normalized_within_cosine_distance_mean"]
        ),
        "normalized_between_total_scatter_ratio": (
            metrics["ema"]["geometry"]["normalized_between_total_scatter_ratio"]
            - metrics["online"]["geometry"]["normalized_between_total_scatter_ratio"]
        ),
    }
    gates = {
        "accuracy_at_least_plus_1pp": delta["accuracy"] >= 0.01,
        "nll_not_more_than_plus_0_02": delta["nll"] <= 0.02,
        "within_geometry_not_regressed_over_0_02": delta["normalized_within_cosine_distance_mean"] <= 0.02,
        "between_total_scatter_not_regressed_over_0_02": delta["normalized_between_total_scatter_ratio"] >= -0.02,
    }
    return {
        "purpose": "registered known-only online-versus-EMA teacher checkpoint audit",
        "seed": args.seed,
        "split_path": str(split_path),
        "split_sha256": split_sha,
        "known_train_samples": len(train_indices),
        "known_validation_samples": len(val_indices),
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "student_trained": False,
        "best_epoch": {"online": int(online_history["epoch"]), "ema": int(ema_history["epoch"])},
        "metrics": metrics,
        "ema_minus_online": delta,
        "promotion_gate": gates,
        "promote": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2188)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--expected-split-sha256", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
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
