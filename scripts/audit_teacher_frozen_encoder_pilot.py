"""Evaluate fine-tuned and frozen-encoder teachers on known data only."""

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
from scripts.audit_teacher_uncertainty_shared_encoder_ablation import calibration_metrics, geometry  # noqa: E402


def read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"expected JSON object in {path}")
    return result


@torch.inference_mode()
def extract(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    logits, features, labels, indices = [], [], [], []
    for images, mapped_labels, _raw_labels, is_known, sample_indices in loader:
        if not bool(is_known.all()):
            raise ValueError("known-only evaluator received a non-known sample")
        output = model(images.to(device, non_blocking=True))
        logits.append(output["logits"].float().cpu().numpy())
        features.append(output["features"].float().cpu())
        labels.append(mapped_labels.cpu().numpy())
        indices.append(sample_indices.cpu().numpy())
    if not logits:
        raise ValueError("known-only loader is empty")
    return {
        "logits": np.concatenate(logits),
        "features": torch.cat(features),
        "labels": np.concatenate(labels),
        "indices": np.concatenate(indices),
    }


def audit(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolved_path(args.split_path)
    split = read_json(split_path)
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if split.get("protocol") != "semantic_hard" or int(split.get("metadata", {}).get("seed", -1)) != args.seed:
        raise ValueError("expected the registered semantic-hard split for this seed")
    if len(known_classes) != 60 or len(novel_classes) != 40 or set(known_classes) & set(novel_classes):
        raise ValueError("expected disjoint CIFAR-100 60/40 classes")

    configs = {
        "finetune": resolved_path(args.finetune_config),
        "frozen_encoder": resolved_path(args.frozen_config),
    }
    checkpoints = {
        "finetune": resolved_path(args.finetune_checkpoint),
        "frozen_encoder": resolved_path(args.frozen_checkpoint),
    }
    parsed = {arm: read_json(path) for arm, path in configs.items()}
    invariant_fields = (
        "seed", "dataset", "num_known", "image_size", "batch_size", "num_workers",
        "backbone", "pretrained", "transform_profile", "epochs", "lr",
        "weight_decay", "alpha_unc", "alpha_proto",
    )
    for field in invariant_fields:
        if parsed["finetune"].get(field) != parsed["frozen_encoder"].get(field):
            raise ValueError(f"teacher arms differ on invariant field {field}")
    if int(parsed["finetune"].get("seed", -1)) != args.seed or int(parsed["finetune"].get("epochs", -1)) != 15:
        raise ValueError("teacher seed or epoch budget mismatch")
    if float(parsed["finetune"].get("alpha_unc", -1)) != 0.1:
        raise ValueError("unexpected alpha_unc treatment")
    if bool(parsed["finetune"].get("freeze_encoder", False)):
        raise ValueError("finetune arm unexpectedly freezes its encoder")
    if not bool(parsed["frozen_encoder"].get("freeze_encoder", False)) or not bool(parsed["frozen_encoder"].get("freeze_bn_stats", False)):
        raise ValueError("frozen arm did not freeze encoder parameters and BN statistics")
    for arm in configs:
        if resolved_path(parsed[arm]["split_path"]) != split_path:
            raise ValueError(f"{arm} split path mismatch")

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    models = {}
    for arm in configs:
        _config, payload, model = load_teacher(configs[arm], checkpoints[arm], device)
        if payload.get("known_classes") != known_classes or payload.get("novel_classes") != novel_classes:
            raise ValueError(f"{arm} checkpoint classes do not match split")
        models[arm] = model

    data_root = Path(parsed["finetune"]["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(parsed["finetune"]["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    train_indices, val_indices = split_known_indices(len(dataset), 0.1, args.seed)
    reports = {}
    for name, indices in (("known_train", train_indices), ("known_validation", val_indices)):
        loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, shuffle=False, num_workers=0)
        values = {arm: extract(model, loader, device) for arm, model in models.items()}
        reference = values["finetune"]
        for arm in values:
            if not np.array_equal(reference["indices"], values[arm]["indices"]) or not np.array_equal(reference["labels"], values[arm]["labels"]):
                raise ValueError(f"{name} sample rows differ between arms")
        metrics = {}
        for arm, value in values.items():
            summary = classification_values(value["logits"], value["labels"])
            metrics[arm] = {
                "samples": int(len(value["labels"])),
                "accuracy": float(summary["correct"].mean()),
                "nll": float(summary["nll"].mean()),
                "calibration": calibration_metrics(value["logits"], value["labels"]),
                "geometry": geometry(value["features"], value["labels"], len(known_classes)),
            }
        metrics["frozen_minus_finetune"] = {
            key: metrics["frozen_encoder"][key] - metrics["finetune"][key]
            for key in ("accuracy", "nll")
        }
        reports[name] = metrics
    return {
        "purpose": "known-only frozen-pretrained encoder teacher pilot",
        "seed": args.seed,
        "split_path": str(split_path),
        "test_split_instantiated": False,
        "unknown_or_test_examples_iterated": False,
        "student_trained": False,
        "unknown_metrics_used_for_selection": False,
        "results": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2184)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--finetune-config", required=True)
    parser.add_argument("--finetune-checkpoint", required=True)
    parser.add_argument("--frozen-config", required=True)
    parser.add_argument("--frozen-checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = resolved_path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    result = audit(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["results"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
