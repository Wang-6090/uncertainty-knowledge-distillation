"""Read-only, known-validation audit of clean versus augmented EMA teacher targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import OpenSetCIFAR100, build_transforms, split_known_indices  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


class PairedCleanAugmentDataset(Dataset):
    """Pair clean and stochastic transforms without exposing unknown classes."""

    def __init__(self, clean: Dataset, augmented: Dataset, indices: list[int]) -> None:
        if len(clean) != len(augmented):
            raise ValueError("clean and augmented known-only datasets differ in length")
        self.clean = Subset(clean, indices)
        self.augmented = Subset(augmented, indices)

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, index: int):
        clean = self.clean[index]
        augmented = self.augmented[index]
        if clean[1:] != augmented[1:]:
            raise ValueError("paired transforms returned mismatched known metadata")
        return clean[0], augmented[0], *clean[1:]


def classification_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if logits.ndim != 2 or labels.shape != (len(logits),) or len(labels) == 0:
        raise ValueError("expected non-empty aligned [N,C] logits and [N] labels")
    if not np.isfinite(logits).all() or np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError("logits must be finite and labels within the class range")
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    row = np.arange(len(labels))
    return {
        "accuracy": float((logits.argmax(axis=1) == labels).mean()),
        "nll": float(-log_probs[row, labels].mean()),
        "mean_true_class_probability": float(np.exp(log_probs[row, labels]).mean()),
    }


def summarize_views(
    clean_logits: np.ndarray,
    augmented_logits: list[np.ndarray],
    labels: np.ndarray,
    indices: np.ndarray,
    augmented_indices: list[np.ndarray],
    augmented_labels: list[np.ndarray],
) -> dict[str, Any]:
    if len(augmented_logits) != 3 or len(augmented_indices) != 3 or len(augmented_labels) != 3:
        raise ValueError("exactly three aligned augmented views are required")
    clean_logits = np.asarray(clean_logits)
    labels = np.asarray(labels, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    if clean_logits.shape[0] != len(labels) or indices.shape != labels.shape:
        raise ValueError("clean logits, labels, and source indices are not aligned")
    for view_logits, view_labels, view_indices in zip(
        augmented_logits, augmented_labels, augmented_indices
    ):
        if not np.array_equal(np.asarray(view_labels), labels):
            raise ValueError("clean and augmented mapped labels differ")
        if not np.array_equal(np.asarray(view_indices), indices):
            raise ValueError("clean and augmented source indices differ")
        if np.asarray(view_logits).shape != clean_logits.shape:
            raise ValueError("clean and augmented logit shapes differ")

    clean_metrics = classification_metrics(clean_logits, labels)
    clean_prediction = clean_logits.argmax(axis=1)
    view_metrics = [classification_metrics(view, labels) for view in augmented_logits]
    augmented_prediction = np.stack([view.argmax(axis=1) for view in augmented_logits])
    clean_correct = clean_prediction == labels
    aug_correct = augmented_prediction == labels[None, :]
    transitions = {
        "clean_correct_aug_correct": int(np.logical_and(clean_correct[None, :], aug_correct).sum()),
        "clean_correct_aug_wrong": int(np.logical_and(clean_correct[None, :], ~aug_correct).sum()),
        "clean_wrong_aug_correct": int(np.logical_and(~clean_correct[None, :], aug_correct).sum()),
        "clean_wrong_aug_wrong": int(np.logical_and(~clean_correct[None, :], ~aug_correct).sum()),
    }
    return {
        "samples": int(len(labels)),
        "clean": clean_metrics,
        "augmented_views": view_metrics,
        "augmented_mean": {
            key: float(np.mean([row[key] for row in view_metrics]))
            for key in ("accuracy", "nll", "mean_true_class_probability")
        },
        "clean_minus_augmented_mean": {
            "accuracy": clean_metrics["accuracy"]
            - float(np.mean([row["accuracy"] for row in view_metrics])),
            "nll": clean_metrics["nll"]
            - float(np.mean([row["nll"] for row in view_metrics])),
            "mean_true_class_probability": clean_metrics["mean_true_class_probability"]
            - float(np.mean([row["mean_true_class_probability"] for row in view_metrics])),
        },
        "clean_augmented_top1_disagreement_rate": float(
            (augmented_prediction != clean_prediction[None, :]).mean()
        ),
        "correctness_transitions_over_three_views": transitions,
    }


@torch.inference_mode()
def extract(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    clean_logits: list[np.ndarray] = []
    augmented_logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    for clean, augmented, mapped, _raw, is_known, sample_index in loader:
        if not bool(is_known.all()) or bool((mapped < 0).any()):
            raise ValueError("audit loader contains a non-known row")
        clean_output = model(clean.to(device, non_blocking=True))
        augmented_output = model(augmented.to(device, non_blocking=True))
        clean_logits.append(clean_output["logits"].float().cpu().numpy())
        augmented_logits.append(augmented_output["logits"].float().cpu().numpy())
        labels.append(mapped.cpu().numpy())
        indices.append(sample_index.cpu().numpy())
    if not labels:
        raise ValueError("known-validation loader is empty")
    return (
        np.concatenate(clean_logits),
        np.concatenate(augmented_logits),
        np.concatenate(labels),
        np.concatenate(indices),
    )


def audit(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolve_path(args.split_path)
    run_dir = resolve_path(args.run_dir)
    split_bytes = split_path.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest().upper()
    if split_sha != args.expected_split_sha256.upper():
        raise ValueError("registered split SHA-256 mismatch")
    split = json.loads(split_bytes)
    seed = int(args.seed)
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if (
        split.get("protocol") != "semantic_hard"
        or int(split.get("metadata", {}).get("seed", -1)) != seed
        or len(known_classes) != 60
        or len(set(known_classes)) != 60
        or len(novel_classes) != 40
        or set(known_classes) & set(novel_classes)
    ):
        raise ValueError("expected registered semantic-hard CIFAR-100 60/40 split")

    config_path = run_dir / "train_teacher_config.json"
    history_path = run_dir / "train_history.json"
    checkpoint_path = run_dir / "teacher_ema.pt"
    for path in (config_path, history_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    config = read_json(config_path)
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if (
        int(config.get("seed", -1)) != seed
        or resolve_path(config["split_path"]) != split_path
        or config.get("dataset") != "cifar100"
        or int(config.get("num_known", -1)) != 60
        or not config.get("known_only_teacher_data")
        or float(config.get("teacher_ema_decay", 0.0)) != 0.99
        or len(history) != 15
    ):
        raise ValueError("EMA teacher configuration/history does not match the registered run")
    if not isinstance(history, list):
        raise ValueError("EMA teacher history must be a completed epoch list")
    best_ema_row = max(history, key=lambda row: float(row["ema_validation"]["known_acc"]))
    best_ema_epoch = int(best_ema_row["epoch"])
    if int(config.get("ema_best_epoch", -1)) != best_ema_epoch:
        raise ValueError("EMA checkpoint selection metadata does not match training history")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    _loaded_config, payload, model = load_teacher(config_path, checkpoint_path, device)
    if (
        payload.get("known_classes") != known_classes
        or payload.get("novel_classes") != novel_classes
        or int(payload.get("ema_best_epoch", -1)) != best_ema_epoch
        or not payload.get("finalization_complete", False)
        or "prototypes" not in payload
        or "gaussian_stats" not in payload
    ):
        raise ValueError("EMA checkpoint class lists or known-only finalization artifacts are invalid")

    data_root = Path(config["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    clean_dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(config["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    augmented_dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(config["image_size"]), True, "cifar"),
        download=False, include_unknown=False,
    )
    if (
        clean_dataset.allowed_indices != augmented_dataset.allowed_indices
        or clean_dataset.known_to_idx != augmented_dataset.known_to_idx
    ):
        raise ValueError("clean and augmented datasets do not share identical known rows/classes")
    train_indices, validation_indices = split_known_indices(len(clean_dataset), 0.1, seed)
    if len(clean_dataset) != 30000 or len(train_indices) != 27000 or len(validation_indices) != 3000:
        raise ValueError("unexpected known-only data row counts")
    paired_dataset = PairedCleanAugmentDataset(clean_dataset, augmented_dataset, validation_indices)
    if len(paired_dataset) != 3000:
        raise ValueError("known-validation pair count is not 3000")
    clean_logits: np.ndarray | None = None
    labels: np.ndarray | None = None
    indices: np.ndarray | None = None
    augmented_logits: list[np.ndarray] = []
    augmented_labels: list[np.ndarray] = []
    augmented_indices: list[np.ndarray] = []
    augmentation_seeds = [int(args.augmentation_seed) + seed * 100 + view for view in range(3)]
    for augmentation_seed in augmentation_seeds:
        # Workers are deliberately zero: torchvision transforms draw from this
        # main-process RNG, so the view-generation seeds are explicit/replayable.
        torch.manual_seed(augmentation_seed)
        loader = DataLoader(
            paired_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
            pin_memory=device.type == "cuda",
        )
        clean, augmented, view_labels, view_indices = extract(model, loader, device)
        if clean_logits is None:
            clean_logits, labels, indices = clean, view_labels, view_indices
        elif not np.array_equal(clean_logits, clean):
            raise ValueError("clean teacher logits changed between deterministic passes")
        if not np.array_equal(view_labels, labels) or not np.array_equal(view_indices, indices):
            raise ValueError("paired known-validation sample order changed across views")
        augmented_logits.append(augmented)
        augmented_labels.append(view_labels)
        augmented_indices.append(view_indices)
    assert clean_logits is not None and labels is not None and indices is not None
    summary = summarize_views(
        clean_logits, augmented_logits, labels, indices,
        augmented_indices, augmented_labels,
    )
    return {
        "purpose": "read-only DIAN-KD clean-anchor teacher reliability prerequisite audit",
        "seed": seed,
        "split_path": str(split_path),
        "split_sha256": split_sha,
        "teacher_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest().upper(),
        "teacher_ema_checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest().upper(),
        "teacher_ema_best_epoch": int(payload["ema_best_epoch"]),
        "known_train_samples": len(train_indices),
        "known_validation_samples": len(validation_indices),
        "augmentation": {
            "transform": "repository CIFAR train transform: resize, padded random crop, horizontal flip",
            "randaugment_ops": 0,
            "views": 3,
            "torch_rng_seeds": augmentation_seeds,
            "num_workers": 0,
        },
        "known_labels_used_for": "post-inference known-class accuracy/NLL/true-class probability only",
        "unknown_or_test_dataset_constructed": False,
        "unknown_or_test_examples_iterated": False,
        "training_or_checkpoint_selection": False,
        "metrics": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--expected-split-sha256", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--augmentation-seed", type=int, default=31003)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = resolve_path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    report = audit(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
