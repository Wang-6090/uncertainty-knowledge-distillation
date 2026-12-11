"""Known-only comparison of matched ResNet-34 and ResNet-50 teacher checkpoints."""

from __future__ import annotations

import argparse
import hashlib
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
from scripts.audit_frozen_student_classification_impact import classification_values  # noqa: E402
from scripts.audit_srd_scale_geometry import summarize as summarize_geometry  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402
from scripts.audit_known_class_neighborhood_quality import (  # noqa: E402
    neighborhood_metrics,
    ordered_neighbor_labels,
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest().upper()


@torch.inference_mode()
def extract(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    feature_rows: list[torch.Tensor] = []
    logit_rows: list[torch.Tensor] = []
    label_rows: list[torch.Tensor] = []
    index_rows: list[torch.Tensor] = []
    model.eval()
    for images, labels, _raw, is_known, indices in loader:
        if not bool(is_known.all()):
            raise ValueError("audit received a non-known row")
        output = model(images.to(device, non_blocking=True))
        feature_rows.append(output["features"].float().cpu())
        logit_rows.append(output["logits"].float().cpu())
        label_rows.append(labels.cpu())
        index_rows.append(indices.cpu())
    if not label_rows:
        raise ValueError("audit loader is empty")
    return {
        "features": torch.cat(feature_rows),
        "logits": torch.cat(logit_rows).numpy(),
        "labels": torch.cat(label_rows).numpy(),
        "indices": torch.cat(index_rows).numpy(),
    }


def candidate_gates(candidate: dict[str, Any], control: dict[str, Any]) -> dict[str, bool]:
    """Apply the protocol's fixed one-split teacher promotion screen."""
    # Keep exact registered boundaries inclusive despite binary float rounding.
    eps = 1e-12
    return {
        "accuracy_improves_at_least_1pp": candidate["accuracy"] - control["accuracy"] >= 0.01 - eps,
        "nll_delta_at_most_0_02": candidate["nll"] - control["nll"] <= 0.02 + eps,
        "within_regression_at_most_0_02": (
            candidate["geometry"]["normalized_within_cosine_distance_mean"]
            - control["geometry"]["normalized_within_cosine_distance_mean"] <= 0.02 + eps
        ),
        "scatter_drop_at_most_0_02": (
            candidate["geometry"]["normalized_between_total_scatter_ratio"]
            - control["geometry"]["normalized_between_total_scatter_ratio"] >= -0.02 - eps
        ),
        "macro_purity_at_5_regression_at_most_0_02": (
            candidate["neighbors"]["macro_purity_at_5"]
            - control["neighbors"]["macro_purity_at_5"] >= -0.02 - eps
        ),
        "hit_at_5_regression_at_most_0_02": (
            candidate["neighbors"]["hit_at_5"] - control["neighbors"]["hit_at_5"] >= -0.02 - eps
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    split_path = Path(args.split_path).resolve()
    control_config_path = Path(args.control_config).resolve()
    candidate_config_path = Path(args.candidate_config).resolve()
    control_checkpoint_path = Path(args.control_checkpoint).resolve()
    candidate_checkpoint_path = Path(args.candidate_checkpoint).resolve()
    output_path = Path(args.output).resolve()
    inputs = [split_path, control_config_path, candidate_config_path,
              control_checkpoint_path, candidate_checkpoint_path]
    missing = [path for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("required audit input missing: " + ", ".join(map(str, missing)))
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite audit report: {output_path}")

    split_bytes = split_path.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest().upper()
    if split_sha != args.expected_split_sha256.upper():
        raise ValueError("registered semantic-hard split SHA-256 mismatch")
    split = json.loads(split_bytes)
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if (split.get("protocol") != "semantic_hard"
            or int(split.get("metadata", {}).get("seed", -1)) != args.seed
            or len(known_classes) != 60 or len(novel_classes) != 40
            or set(known_classes) & set(novel_classes)):
        raise ValueError("audit requires the registered semantic-hard CIFAR-100 60/40 split")

    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    configs: dict[str, dict[str, Any]] = {}
    models: dict[str, torch.nn.Module] = {}
    paths = {
        "control": (control_config_path, control_checkpoint_path, "resnet34"),
        "candidate": (candidate_config_path, candidate_checkpoint_path, "resnet50"),
    }
    for name, (config_path, checkpoint_path, expected_backbone) in paths.items():
        config, payload, model = load_teacher(config_path, checkpoint_path, device)
        if (int(config.get("seed", -1)) != args.seed
                or Path(config.get("split_path", "")).resolve() != split_path
                or config.get("dataset") != "cifar100"
                or config.get("backbone") != expected_backbone
                or int(config.get("epochs", -1)) != 15
                or int(config.get("image_size", -1)) != 64
                or int(config.get("batch_size", -1)) != 64
                or not config.get("pretrained")
                or not config.get("known_only_teacher_data")
                or float(config.get("alpha_unc", -1)) != 0.1
                or float(config.get("teacher_ema_decay", -1)) != 0.0
                or payload.get("known_classes") != known_classes
                or payload.get("novel_classes") != novel_classes):
            raise ValueError(f"{name} configuration/checkpoint fails registered provenance")
        configs[name], models[name] = config, model

    control_config, candidate_config = configs["control"], configs["candidate"]
    ignored = {"backbone", "teacher_backbone", "best_epoch", "best_val_known_acc", "work_dir", "teacher_ckpt"}
    normalized_control = {k: v for k, v in control_config.items() if k not in ignored}
    normalized_candidate = {k: v for k, v in candidate_config.items() if k not in ignored}
    if normalized_control != normalized_candidate:
        raise ValueError("teacher recipes differ beyond the registered backbone treatment")

    data_root = Path(control_config["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    known_data = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(64, train=False, profile="cifar"),
        download=False, include_unknown=False,
    )
    train_indices, val_indices = split_known_indices(len(known_data), 0.1, args.seed)
    if (len(train_indices), len(val_indices)) != (27000, 3000):
        raise ValueError("expected exactly 27,000 known-train and 3,000 known-validation rows")
    if set(train_indices) & set(val_indices):
        raise ValueError("known train and validation indices overlap")
    bank_loader = DataLoader(Subset(known_data, train_indices), batch_size=args.batch_size,
                             shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    query_loader = DataLoader(Subset(known_data, val_indices), batch_size=args.batch_size,
                              shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    extracted = {
        name: {
            "bank": extract(model, bank_loader, device),
            "query": extract(model, query_loader, device),
        }
        for name, model in models.items()
    }
    for name, values in extracted.items():
        bank, query = values["bank"], values["query"]
        if (set(bank["indices"].tolist()) & set(query["indices"].tolist())
                or len(bank["labels"]) != 27000 or len(query["labels"]) != 3000):
            raise ValueError(f"{name} bank/query identity or count check failed")
        if not np.array_equal(bank["labels"], extracted["control"]["bank"]["labels"]):
            raise ValueError(f"{name} training-bank class order mismatch")
        if not np.array_equal(query["indices"], extracted["control"]["query"]["indices"]):
            raise ValueError(f"{name} query identities mismatch")
        if not np.array_equal(query["labels"], extracted["control"]["query"]["labels"]):
            raise ValueError(f"{name} query labels mismatch")

    metrics: dict[str, Any] = {}
    for name, values in extracted.items():
        query, bank = values["query"], values["bank"]
        cls = classification_values(query["logits"], query["labels"])
        normalized_bank = F.normalize(bank["features"], dim=-1).numpy()
        normalized_query = F.normalize(query["features"], dim=-1).numpy()
        neighbor_labels = ordered_neighbor_labels(
            normalized_query, normalized_bank, bank["labels"], k=5, batch_size=args.batch_size
        )
        metrics[name] = {
            "samples": int(len(query["labels"])),
            "accuracy": float(cls["correct"].mean()),
            "nll": float(cls["nll"].mean()),
            "geometry": summarize_geometry(query["features"], torch.as_tensor(query["labels"]), 60),
            "neighbors": neighborhood_metrics(neighbor_labels, query["labels"]),
        }
    gates = candidate_gates(metrics["candidate"], metrics["control"])
    return {
        "purpose": "known-only ResNet-50 teacher candidate screen",
        "seed": args.seed,
        "split_path": str(split_path),
        "split_sha256": split_sha,
        "known_train_samples": 27000,
        "known_validation_samples": 3000,
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "used_for_training_calibration_checkpoint_or_hyperparameter_selection": False,
        "checkpoint_sha256": {
            "control": digest(control_checkpoint_path),
            "candidate": digest(candidate_checkpoint_path),
        },
        "metrics": metrics,
        "candidate_minus_control": {
            "accuracy": metrics["candidate"]["accuracy"] - metrics["control"]["accuracy"],
            "nll": metrics["candidate"]["nll"] - metrics["control"]["nll"],
            "macro_purity_at_5": metrics["candidate"]["neighbors"]["macro_purity_at_5"] - metrics["control"]["neighbors"]["macro_purity_at_5"],
            "hit_at_5": metrics["candidate"]["neighbors"]["hit_at_5"] - metrics["control"]["neighbors"]["hit_at_5"],
        },
        "registered_gates": gates,
        "screen_pass": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--expected-split-sha256", required=True)
    parser.add_argument("--control-config", required=True)
    parser.add_argument("--control-checkpoint", required=True)
    parser.add_argument("--candidate-config", required=True)
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    report = run(args)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {output}")
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "screen_pass": report["screen_pass"],
                      "registered_gates": report["registered_gates"]}, indent=2))


if __name__ == "__main__":
    main()
