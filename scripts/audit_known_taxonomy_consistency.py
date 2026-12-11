"""Read-only known-validation audit of fine/coarse prediction consistency."""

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
from scripts.audit_teacher_ce_rank_complementarity import extract, read_json, resolve_path  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402


def aggregate_coarse_logits(
    fine_logits: np.ndarray, known_class_coarse_ids: list[int]
) -> tuple[np.ndarray, list[int]]:
    """Aggregate known fine-class probabilities into coarse-class log scores."""
    logits = np.asarray(fine_logits, dtype=np.float64)
    coarse_ids = np.asarray(known_class_coarse_ids, dtype=np.int64)
    if logits.ndim != 2 or coarse_ids.ndim != 1 or logits.shape[1] != coarse_ids.size:
        raise ValueError("fine logits must be [N,C] and have one coarse id per class")
    if logits.shape[0] == 0 or coarse_ids.size == 0 or not np.isfinite(logits).all():
        raise ValueError("fine logits must be non-empty and finite")
    if np.any(coarse_ids < 0):
        raise ValueError("coarse ids must be non-negative")
    classes = sorted(set(coarse_ids.tolist()))
    grouped = np.stack(
        [np.logaddexp.reduce(logits[:, coarse_ids == coarse_id], axis=1) for coarse_id in classes],
        axis=1,
    )
    return grouped, classes


def summarize_consistency(
    fine_logits: np.ndarray,
    mapped_labels: np.ndarray,
    known_class_coarse_ids: list[int],
) -> dict[str, Any]:
    logits = np.asarray(fine_logits, dtype=np.float64)
    labels = np.asarray(mapped_labels, dtype=np.int64)
    if labels.ndim != 1 or labels.size != logits.shape[0]:
        raise ValueError("mapped labels must align with fine-logit rows")
    if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError("mapped labels must index the known fine classes")
    coarse_logits, coarse_classes = aggregate_coarse_logits(logits, known_class_coarse_ids)
    fine_pred = logits.argmax(axis=1)
    coarse_pred = np.asarray(coarse_classes, dtype=np.int64)[coarse_logits.argmax(axis=1)]
    true_coarse = np.asarray(known_class_coarse_ids, dtype=np.int64)[labels]
    fine_correct = fine_pred == labels
    coarse_correct = coarse_pred == true_coarse
    fine_prob = np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True))
    coarse_probability = np.stack(
        [fine_prob[:, np.asarray(known_class_coarse_ids) == coarse_id].sum(axis=1)
         for coarse_id in coarse_classes],
        axis=1,
    )
    true_coarse_column = np.asarray(
        [coarse_classes.index(int(coarse_id)) for coarse_id in true_coarse], dtype=np.int64
    )
    true_coarse_probability = coarse_probability[
        np.arange(labels.size), true_coarse_column
    ]
    coarse_nll = -np.log(np.clip(true_coarse_probability, np.finfo(np.float64).tiny, 1.0))
    fine_error = ~fine_correct
    return {
        "count": int(labels.size),
        "fine_accuracy": float(fine_correct.mean()),
        "coarse_accuracy_from_aggregated_fine_probabilities": float(coarse_correct.mean()),
        "coarse_correct_given_fine_error": (
            float(coarse_correct[fine_error].mean()) if bool(fine_error.any()) else None
        ),
        "fine_error_rate_within_true_coarse_group": (
            float((fine_error & coarse_correct).mean()) if bool(fine_error.any()) else None
        ),
        "mean_coarse_nll": float(coarse_nll.mean()),
        "coarse_group_count": len(coarse_classes),
        "coarse_group_sizes": {
            str(coarse_id): int(np.sum(np.asarray(known_class_coarse_ids) == coarse_id))
            for coarse_id in coarse_classes
        },
    }


def audit(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolve_path(args.split_path)
    split = read_json(split_path)
    if split.get("protocol") != "semantic_hard" or int(split.get("metadata", {}).get("seed", -1)) != args.seed:
        raise ValueError("split metadata does not match the requested semantic-hard seed")
    known_classes = list(map(int, split["known_classes"]))
    if len(known_classes) != 60 or len(set(known_classes)) != 60:
        raise ValueError("expected 60 unique known CIFAR-100 classes")
    fine_to_coarse = {int(k): int(v) for k, v in split["fine_to_coarse"].items()}
    if any(raw_id not in fine_to_coarse for raw_id in known_classes):
        raise ValueError("taxonomy is missing a known fine class")
    known_class_coarse_ids = [fine_to_coarse[raw_id] for raw_id in known_classes]

    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    models: dict[str, tuple[dict[str, Any], dict[str, Any], torch.nn.Module]] = {}
    for name, config_arg, checkpoint_arg in (
        ("teacher", args.teacher_config, args.teacher_checkpoint),
        ("ce_only", args.ce_config, args.ce_checkpoint),
    ):
        config_path, checkpoint_path = resolve_path(config_arg), resolve_path(checkpoint_arg)
        config, payload, model = load_teacher(config_path, checkpoint_path, device)
        if (
            int(config.get("seed", -1)) != args.seed
            or resolve_path(config["split_path"]) != split_path
            or config.get("dataset") != "cifar100"
            or config.get("transform_profile") != "cifar"
            or int(config.get("num_known", -1)) != 60
        ):
            raise ValueError(f"{name} config does not match the known-only audit protocol")
        if payload.get("known_classes") != known_classes:
            raise ValueError(f"{name} checkpoint class order differs from split")
        if name == "ce_only" and float(config.get("alpha_kd", -1)) != 0.0:
            raise ValueError("student checkpoint must be the CE-only control")
        models[name] = (config, payload, model)

    source_root = Path(models["teacher"][0]["data_root"])
    if not source_root.is_absolute():
        source_root = ROOT / source_root
    dataset = OpenSetCIFAR100(
        str(source_root), known_classes, train=True,
        transform=build_transforms(int(models["teacher"][0]["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    _, validation_indices = split_known_indices(len(dataset), 0.1, args.seed)
    if len(validation_indices) != 3000:
        raise ValueError(f"expected 3000 known-validation rows, got {len(validation_indices)}")
    loader = DataLoader(
        Subset(dataset, validation_indices), batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    extracted = {name: extract(model, loader, device) for name, (_cfg, _ckpt, model) in models.items()}
    teacher_values, ce_values = extracted["teacher"], extracted["ce_only"]
    for key in ("indices", "labels"):
        if not np.array_equal(teacher_values[key], ce_values[key]):
            raise ValueError(f"teacher and CE {key} differ")
    if len(teacher_values["labels"]) != 3000:
        raise ValueError("unexpected known validation row count")
    metrics = {
        name: summarize_consistency(values["logits"], values["labels"], known_class_coarse_ids)
        for name, values in extracted.items()
    }
    return {
        "purpose": "post-hoc known-validation fine/coarse taxonomy consistency",
        "protocol": {
            "seed": args.seed,
            "split_path": str(split_path),
            "known_validation_samples": 3000,
            "unknown_test_dataset_constructed": False,
            "unknown_test_examples_iterated": False,
            "taxonomy_used_for": "mapping known fine-class logits/labels to coarse groups only",
            "known_labels_used_for": "post-hoc fine/coarse accuracy and NLL only",
            "used_for_training_calibration_checkpoint_or_method_selection": False,
        },
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--teacher-config", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--ce-config", required=True)
    parser.add_argument("--ce-checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = resolve_path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    report = audit(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2, ensure_ascii=False))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
