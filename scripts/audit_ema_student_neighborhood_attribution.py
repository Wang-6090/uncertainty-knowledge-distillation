"""Read-only known-only neighborhood audit of the seed-2189 EMA transfer."""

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
from scripts.audit_frozen_student_classification_impact import classification_values, resolved_path  # noqa: E402
from scripts.audit_known_class_neighborhood_quality import (  # noqa: E402
    neighborhood_metrics,
    ordered_neighbor_labels,
)
from scripts.audit_srd_scale_geometry import summarize as summarize_geometry  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402

SEED = 2189
EXPECTED_SPLIT_SHA256 = "28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67"
TAG = "team_a_ema_student_neighborhood_attribution_20261205_s2189"
ROLES = ("online_teacher", "ema_teacher", "ce_only", "online_kd", "ema_kd")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _read_json(path: Path) -> Any:
    value = json.loads(path.read_text(encoding="utf-8"))
    return value


def _input_paths() -> dict[str, dict[str, Path]]:
    teacher_dir = ROOT / "runs/team_a_teacher_ema_20261201_s2189_confirmation"
    return {
        "online_teacher": {
            "config": teacher_dir / "train_teacher_config.json",
            "history": teacher_dir / "train_history.json",
            "checkpoint": teacher_dir / "teacher.pt",
        },
        "ema_teacher": {
            "config": teacher_dir / "train_teacher_config.json",
            "history": teacher_dir / "train_history.json",
            "checkpoint": teacher_dir / "teacher_ema.pt",
        },
        "ce_only": {
            "config": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_ce_only/train_student_config.json",
            "history": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_ce_only/train_history.json",
            "checkpoint": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_ce_only/student.pt",
        },
        "online_kd": {
            "config": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_standard_kd_online/train_student_config.json",
            "history": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_standard_kd_online/train_history.json",
            "checkpoint": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_standard_kd_online/student.pt",
        },
        "ema_kd": {
            "config": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_standard_kd_ema/train_student_config.json",
            "history": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_standard_kd_ema/train_history.json",
            "checkpoint": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_standard_kd_ema/student.pt",
        },
    }


def _validate_inputs(paths: dict[str, dict[str, Path]], split_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    missing = [str(path) for group in paths.values() for path in group.values() if not path.is_file()]
    if not split_path.is_file():
        missing.append(str(split_path))
    if missing:
        raise FileNotFoundError("missing registered audit inputs: " + ", ".join(missing))
    split_sha = sha256(split_path)
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise ValueError("seed-2189 split SHA-256 mismatch")
    split = _read_json(split_path)
    known_classes, novel_classes = split.get("known_classes"), split.get("novel_classes")
    if (
        split.get("protocol") != "semantic_hard"
        or int(split.get("metadata", {}).get("seed", -1)) != SEED
        or not isinstance(known_classes, list)
        or not isinstance(novel_classes, list)
        or len(known_classes) != 60
        or len(set(known_classes)) != 60
        or len(novel_classes) != 40
        or len(set(novel_classes)) != 40
        or set(known_classes) & set(novel_classes)
        or set(known_classes) | set(novel_classes) != set(range(100))
    ):
        raise ValueError("split is not a complete, disjoint semantic-hard 60/40 protocol")

    configs: dict[str, dict[str, Any]] = {}
    histories: dict[str, dict[str, Any]] = {}
    for role, group in paths.items():
        config = _read_json(group["config"])
        history = _read_json(group["history"])
        if not isinstance(history, list):
            raise ValueError(f"{role} history must be a list")
        expected_teacher = role in {"online_teacher", "ema_teacher"}
        expected_epochs = 15 if expected_teacher else 4
        expected_backbone = "resnet34" if expected_teacher else "resnet18"
        config_split = resolved_path(config.get("split_path", ""))
        if (
            int(config.get("seed", -1)) != SEED
            or config_split != split_path.resolve()
            or config.get("dataset") != "cifar100"
            or int(config.get("num_known", -1)) != 60
            or int(config.get("epochs", -1)) != expected_epochs
            or len(history) != expected_epochs
            or int(config.get("image_size", -1)) != 64
            or config.get("transform_profile") != "cifar"
            or config.get("backbone") != expected_backbone
        ):
            raise ValueError(f"{role} config/history does not match registered seed-2189 recipe")
        if expected_teacher:
            if not config.get("known_only_teacher_data") or not config.get("pretrained"):
                raise ValueError(f"{role} must be an ImageNet-initialized known-only teacher")
            expected_ema_decay = 0.99
            if float(config.get("teacher_ema_decay", -1)) != expected_ema_decay:
                raise ValueError(f"{role} teacher EMA configuration mismatch")
        else:
            expected_alpha = 0.0 if role == "ce_only" else 1.0
            if float(config.get("alpha_kd", -1)) != expected_alpha or config.get("kd_mode") != "standard":
                raise ValueError(f"{role} does not match its registered CE/KD treatment")
            if role in {"online_kd", "ema_kd"}:
                expected_teacher_name = "teacher.pt" if role == "online_kd" else "teacher_ema.pt"
                if Path(config.get("teacher_ckpt", "")).name != expected_teacher_name:
                    raise ValueError(f"{role} points to the wrong frozen teacher checkpoint")
        best_epoch_key = "ema_best_epoch" if role == "ema_teacher" else "best_epoch"
        best_epoch = int(config.get(best_epoch_key, -1))
        if not 1 <= best_epoch <= expected_epochs:
            raise ValueError(f"{role} has invalid selected epoch")
        history_metric = "ema_validation" if role == "ema_teacher" else "validation"
        if any(history_metric not in row or "known_acc" not in row[history_metric] for row in history):
            raise ValueError(f"{role} history lacks its checkpoint-selection accuracy")
        history_best = max(
            history,
            key=lambda row: float(row[history_metric]["known_acc"]),
        )
        if int(history_best.get("epoch", -1)) != best_epoch:
            raise ValueError(f"{role} selected epoch does not match the saved history")
        configs[role], histories[role] = config, {"rows": history, "best_epoch": best_epoch}
    return configs, histories


@torch.inference_mode()
def _extract(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    features: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    model.eval()
    for images, mapped_labels, _raw_labels, is_known, sample_indices in loader:
        if not bool(is_known.all()) or bool((mapped_labels < 0).any()):
            raise ValueError("audit received a non-known or unmapped sample")
        output = model(images.to(device, non_blocking=True))
        features.append(output["features"].float().cpu().numpy())
        logits.append(output["logits"].float().cpu().numpy())
        labels.append(mapped_labels.cpu().numpy().astype(np.int64))
        indices.append(sample_indices.cpu().numpy().astype(np.int64))
    if not features:
        raise ValueError("cannot extract an empty known-only loader")
    return {
        "features": np.concatenate(features),
        "logits": np.concatenate(logits),
        "labels": np.concatenate(labels),
        "indices": np.concatenate(indices),
    }


def _metric_deltas(metrics: dict[str, dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    """Return descriptive right-minus-left changes for a pair of frozen models."""
    a, b = metrics[left], metrics[right]
    return {
        "accuracy": b["accuracy"] - a["accuracy"],
        "nll": b["nll"] - a["nll"],
        "normalized_within_cosine_distance_mean": (
            b["geometry"]["normalized_within_cosine_distance_mean"]
            - a["geometry"]["normalized_within_cosine_distance_mean"]
        ),
        "normalized_between_total_scatter_ratio": (
            b["geometry"]["normalized_between_total_scatter_ratio"]
            - a["geometry"]["normalized_between_total_scatter_ratio"]
        ),
        "macro_purity_at_5": b["neighbors"]["macro_purity_at_5"] - a["neighbors"]["macro_purity_at_5"],
        "hit_at_5": b["neighbors"]["hit_at_5"] - a["neighbors"]["hit_at_5"],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolved_path(args.split_path)
    output_path = resolved_path(args.output)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite audit report: {output_path}")
    paths = _input_paths()
    configs, histories = _validate_inputs(paths, split_path)
    split = _read_json(split_path)
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])

    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    models: dict[str, torch.nn.Module] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for role, group in paths.items():
        config, payload, model = load_teacher(group["config"], group["checkpoint"], device)
        if payload.get("known_classes") != known_classes or payload.get("novel_classes") != novel_classes:
            raise ValueError(f"{role} checkpoint class mapping differs from seed-2189 split")
        if role == "ema_teacher":
            if not payload.get("finalization_complete", False):
                raise ValueError("EMA teacher checkpoint finalization is incomplete")
            if int(payload.get("ema_best_epoch", -1)) != histories[role]["best_epoch"]:
                raise ValueError("EMA checkpoint epoch does not match its selected config epoch")
        elif role == "online_teacher":
            # The historical online teacher artifact did not serialize its epoch
            # in the checkpoint payload; config/history are its available source.
            payload_epoch = payload.get("best_epoch")
            if payload_epoch is not None and int(payload_epoch) != histories[role]["best_epoch"]:
                raise ValueError("online teacher checkpoint epoch does not match selected config epoch")
        models[role], payloads[role] = model, payload

    data_root = Path(configs["online_teacher"]["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(64, train=False, profile="cifar"),
        download=False, include_unknown=False,
    )
    train_indices, validation_indices = split_known_indices(len(dataset), val_ratio=0.1, seed=SEED)
    if len(dataset) != 30000 or len(train_indices) != 27000 or len(validation_indices) != 3000:
        raise ValueError("expected 30,000 known rows split into 27,000/3,000")
    if set(train_indices) & set(validation_indices):
        raise ValueError("known-train retrieval bank overlaps known-validation queries")
    loader_args = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    bank_loader = DataLoader(Subset(dataset, train_indices), **loader_args)
    query_loader = DataLoader(Subset(dataset, validation_indices), **loader_args)

    extracted: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for role, model in models.items():
        extracted[role] = {
            "bank": _extract(model, bank_loader, device),
            "query": _extract(model, query_loader, device),
        }
    base_bank = extracted["online_teacher"]["bank"]
    base_query = extracted["online_teacher"]["query"]
    for role, views in extracted.items():
        for view, expected in (("bank", base_bank), ("query", base_query)):
            actual = views[view]
            if not np.array_equal(actual["indices"], expected["indices"]):
                raise ValueError(f"{role} {view} sample identity mismatch")
            if not np.array_equal(actual["labels"], expected["labels"]):
                raise ValueError(f"{role} {view} known-label alignment mismatch")
    if np.intersect1d(base_bank["indices"], base_query["indices"]).size:
        raise ValueError("retrieval bank and query IDs overlap")

    metrics: dict[str, dict[str, Any]] = {}
    for role, views in extracted.items():
        bank, query = views["bank"], views["query"]
        cls = classification_values(query["logits"], query["labels"])
        normalized_bank = F.normalize(torch.from_numpy(bank["features"]), dim=-1).numpy()
        normalized_query = F.normalize(torch.from_numpy(query["features"]), dim=-1).numpy()
        neighbor_labels = ordered_neighbor_labels(
            normalized_query, normalized_bank, bank["labels"], k=5, batch_size=args.batch_size
        )
        metrics[role] = {
            "known_validation_samples": int(query["labels"].size),
            "accuracy": float(cls["correct"].mean()),
            "nll": float(cls["nll"].mean()),
            "geometry": summarize_geometry(
                torch.from_numpy(query["features"]), torch.from_numpy(query["labels"]), len(known_classes)
            ),
            "neighbors": neighborhood_metrics(neighbor_labels, query["labels"]),
        }
    comparisons = {
        "ema_teacher_vs_online_teacher": _metric_deltas(metrics, "online_teacher", "ema_teacher"),
        "online_kd_vs_ce_only": _metric_deltas(metrics, "ce_only", "online_kd"),
        "ema_kd_vs_ce_only": _metric_deltas(metrics, "ce_only", "ema_kd"),
        "ema_kd_vs_online_kd": _metric_deltas(metrics, "online_kd", "ema_kd"),
        "ce_only_vs_online_teacher": _metric_deltas(metrics, "online_teacher", "ce_only"),
        "ce_only_vs_ema_teacher": _metric_deltas(metrics, "ema_teacher", "ce_only"),
    }
    return {
        "purpose": "retrospective known-only EMA teacher/student neighborhood attribution",
        "seed": SEED,
        "split_path": str(split_path),
        "split_sha256": sha256(split_path),
        "known_train_bank_rows": len(train_indices),
        "known_validation_query_rows": len(validation_indices),
        "roles": {
            role: {
                "config_path": str(group["config"]),
                "config_sha256": sha256(group["config"]),
                "history_sha256": sha256(group["history"]),
                "checkpoint_path": str(group["checkpoint"]),
                "checkpoint_sha256": sha256(group["checkpoint"]),
                "checkpoint_selected_epoch_metadata": {
                    key: payloads[role].get(key)
                    for key in ("best_epoch", "ema_best_epoch", "epoch")
                    if key in payloads[role]
                },
                "selected_epoch": histories[role]["best_epoch"],
            }
            for role, group in paths.items()
        },
        "metrics": metrics,
        "right_minus_left_descriptive_deltas": comparisons,
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "used_for_training_calibration_checkpoint_or_hyperparameter_selection": False,
        "validation_labels_used_for": "post-inference classification, geometry, and known-neighborhood summaries only",
        "promotion_gate_applied": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-path", default=str(ROOT / "splits/semantic_hard/seed2189/cifar100_60_40_semantic_hard.json"))
    parser.add_argument("--output", default=str(ROOT / "analysis" / f"{TAG}.json"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch size must be positive and workers non-negative")
    report = run(args)
    output_path = resolved_path(args.output)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite audit report: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
