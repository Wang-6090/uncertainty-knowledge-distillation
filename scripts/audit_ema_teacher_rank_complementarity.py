"""Exploratory known-only logit-rank audit of online and EMA teachers."""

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
from scripts.audit_teacher_ce_rank_complementarity import (  # noqa: E402
    extract,
    resolve_path,
    summarize_ranks,
    true_class_ranks,
)
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402

SEED = 2189
EXPECTED_SPLIT_SHA256 = "28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67"
TAG = "team_a_ema_teacher_rank_complementarity_20261205_s2189"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def input_paths() -> dict[str, dict[str, Path]]:
    teacher = ROOT / "runs/team_a_teacher_ema_20261201_s2189_confirmation"
    return {
        "online_teacher": {
            "config": teacher / "train_teacher_config.json",
            "history": teacher / "train_history.json",
            "checkpoint": teacher / "teacher.pt",
        },
        "ema_teacher": {
            "config": teacher / "train_teacher_config.json",
            "history": teacher / "train_history.json",
            "checkpoint": teacher / "teacher_ema.pt",
        },
        "ce_only": {
            "config": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_ce_only/train_student_config.json",
            "history": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_ce_only/train_history.json",
            "checkpoint": ROOT / "runs/team_a_ema_teacher_student_transfer_20261201_s2189_ce_only/student.pt",
        },
    }


def validate_inputs(paths: dict[str, dict[str, Path]], split_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    missing = [str(path) for role_paths in paths.values() for path in role_paths.values() if not path.is_file()]
    if not split_path.is_file():
        missing.append(str(split_path))
    if missing:
        raise FileNotFoundError("missing registered inputs: " + ", ".join(missing))
    if sha256(split_path) != EXPECTED_SPLIT_SHA256:
        raise ValueError("seed-2189 split SHA-256 mismatch")
    split = read_json(split_path)
    known, novel = split.get("known_classes"), split.get("novel_classes")
    if (
        split.get("protocol") != "semantic_hard"
        or int(split.get("metadata", {}).get("seed", -1)) != SEED
        or not isinstance(known, list)
        or not isinstance(novel, list)
        or len(known) != 60
        or len(set(known)) != 60
        or len(novel) != 40
        or len(set(novel)) != 40
        or set(known) & set(novel)
        or set(known) | set(novel) != set(range(100))
    ):
        raise ValueError("expected a complete semantic-hard CIFAR-100 60/40 split")

    configs: dict[str, Any] = {}
    histories: dict[str, Any] = {}
    for role, group in paths.items():
        config, history = read_json(group["config"]), read_json(group["history"])
        is_teacher = role != "ce_only"
        epochs = 15 if is_teacher else 4
        backbone = "resnet34" if is_teacher else "resnet18"
        split_from_config = resolve_path(config.get("split_path", ""))
        if (
            int(config.get("seed", -1)) != SEED
            or split_from_config != split_path.resolve()
            or config.get("dataset") != "cifar100"
            or int(config.get("num_known", -1)) != 60
            or int(config.get("epochs", -1)) != epochs
            or config.get("backbone") != backbone
            or int(config.get("image_size", -1)) != 64
            or config.get("transform_profile") != "cifar"
            or not isinstance(history, list)
            or len(history) != epochs
        ):
            raise ValueError(f"{role} config/history does not match the registered recipe")
        if is_teacher:
            if not config.get("known_only_teacher_data") or not config.get("pretrained"):
                raise ValueError(f"{role} must be a known-only pretrained teacher")
            if float(config.get("teacher_ema_decay", -1)) != 0.99:
                raise ValueError("teacher EMA decay differs from registered recipe")
            metric_key = "ema_validation" if role == "ema_teacher" else "validation"
            epoch_key = "ema_best_epoch" if role == "ema_teacher" else "best_epoch"
        else:
            if float(config.get("alpha_kd", -1)) != 0.0 or config.get("kd_mode") != "standard":
                raise ValueError("CE control must use alpha_kd=0 and standard mode")
            metric_key, epoch_key = "validation", "best_epoch"
        best_epoch = int(config.get(epoch_key, -1))
        if not 1 <= best_epoch <= epochs:
            raise ValueError(f"{role} has invalid selected epoch")
        if any(metric_key not in row or "known_acc" not in row[metric_key] for row in history):
            raise ValueError(f"{role} history lacks checkpoint-selection accuracy")
        best_row = max(history, key=lambda row: float(row[metric_key]["known_acc"]))
        if int(best_row.get("epoch", -1)) != best_epoch:
            raise ValueError(f"{role} selected epoch does not match its history")
        configs[role] = config
        histories[role] = {"rows": history, "selected_epoch": best_epoch}
    return configs, histories


def paired_rank_summary(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Positive advantage means candidate ranks the true class higher."""
    delta = reference.astype(np.int64) - candidate.astype(np.int64)
    return {
        "candidate_better_rate": float((delta > 0).mean()),
        "equal_rate": float((delta == 0).mean()),
        "candidate_worse_rate": float((delta < 0).mean()),
        "mean_rank_advantage_reference_minus_candidate": float(delta.mean()),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    split_path, output_path = resolve_path(args.split_path), resolve_path(args.output)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite report: {output_path}")
    paths = input_paths()
    configs, histories = validate_inputs(paths, split_path)
    split = read_json(split_path)
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    models: dict[str, torch.nn.Module] = {}
    payloads: dict[str, Any] = {}
    for role, group in paths.items():
        _config, payload, model = load_teacher(group["config"], group["checkpoint"], device)
        if payload.get("known_classes") != split["known_classes"] or payload.get("novel_classes") != split["novel_classes"]:
            raise ValueError(f"{role} checkpoint class mapping differs from split")
        if role == "ema_teacher":
            if not payload.get("finalization_complete", False):
                raise ValueError("EMA checkpoint finalization is incomplete")
            if int(payload.get("ema_best_epoch", -1)) != histories[role]["selected_epoch"]:
                raise ValueError("EMA checkpoint selected epoch differs from config/history")
        models[role] = model
        payloads[role] = payload

    data_root = Path(configs["online_teacher"]["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    dataset = OpenSetCIFAR100(
        str(data_root), list(split["known_classes"]), train=True,
        transform=build_transforms(64, train=False, profile="cifar"),
        download=False, include_unknown=False,
    )
    train_indices, validation_indices = split_known_indices(len(dataset), val_ratio=0.1, seed=SEED)
    if len(dataset) != 30000 or len(train_indices) != 27000 or len(validation_indices) != 3000:
        raise ValueError("expected 30,000 known rows split into 27,000/3,000")
    loader = DataLoader(
        Subset(dataset, validation_indices), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    values = {role: extract(model, loader, device) for role, model in models.items()}
    base = values["ce_only"]
    for role, result in values.items():
        if not np.array_equal(result["indices"], base["indices"]):
            raise ValueError(f"{role} validation sample identities differ")
        if not np.array_equal(result["labels"], base["labels"]):
            raise ValueError(f"{role} known-label alignments differ")
    if len(base["labels"]) != 3000:
        raise ValueError("unexpected number of known-validation rows")

    labels = base["labels"].astype(np.int64)
    ce_error = base["logits"].argmax(axis=1) != labels
    masks = {"all": np.ones(len(labels), dtype=bool), "ce_error": ce_error, "ce_correct": ~ce_error}
    ranks: dict[str, np.ndarray] = {}
    probabilities: dict[str, np.ndarray] = {}
    for role, result in values.items():
        ranks[role], probabilities[role] = true_class_ranks(result["logits"], labels)
    groups: dict[str, Any] = {}
    for group, mask in masks.items():
        groups[group] = {
            "count": int(mask.sum()),
            "models": {
                role: summarize_ranks(rank[mask], probabilities[role][mask])
                for role, rank in ranks.items()
            },
        }
    groups["ce_error"]["paired_teacher_vs_ce_rank"] = {
        "online_teacher_vs_ce_only": paired_rank_summary(ranks["ce_only"][ce_error], ranks["online_teacher"][ce_error]),
        "ema_teacher_vs_ce_only": paired_rank_summary(ranks["ce_only"][ce_error], ranks["ema_teacher"][ce_error]),
        "ema_teacher_vs_online_teacher": paired_rank_summary(ranks["online_teacher"][ce_error], ranks["ema_teacher"][ce_error]),
    }
    return {
        "purpose": "exploratory retrospective known-only EMA/online teacher logit-rank complementarity",
        "seed": SEED,
        "split_path": str(split_path),
        "split_sha256": sha256(split_path),
        "known_validation_samples": len(labels),
        "roles": {
            role: {
                "config_sha256": sha256(group["config"]),
                "history_sha256": sha256(group["history"]),
                "checkpoint_sha256": sha256(group["checkpoint"]),
                "selected_epoch": histories[role]["selected_epoch"],
                "checkpoint_epoch_metadata": {
                    key: payloads[role].get(key)
                    for key in ("best_epoch", "ema_best_epoch", "epoch")
                    if key in payloads[role]
                },
            }
            for role, group in paths.items()
        },
        "groups": groups,
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "used_for_training_calibration_checkpoint_or_method_selection": False,
        "labels_used_for": "post-inference CE-error grouping and true-class rank summaries only",
        "promotion_gate_applied": False,
        "interpretation_limit": "single reused split; descriptive and non-causal; not novel-class/GCD evidence",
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
    output_path = resolve_path(args.output)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite report: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["groups"], indent=2, ensure_ascii=False))
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
