"""Read-only known-only audit of fixed 50/50 online/EMA teacher logit means."""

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
from scripts.audit_teacher_ce_rank_complementarity import extract, resolve_path  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402

TEACHER_RUNS = {
    2188: "runs/team_a_teacher_ema_20261201_s2188_retry1",
    2189: "runs/team_a_teacher_ema_20261201_s2189_confirmation",
    2195: "runs/team_a_teacher_ema_20261205_s2195",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_logits(online: np.ndarray, ema: np.ndarray) -> np.ndarray:
    online, ema = np.asarray(online), np.asarray(ema)
    if online.ndim != 2 or online.shape != ema.shape or online.shape[0] == 0:
        raise ValueError("online and EMA logits must be non-empty aligned [N,C] arrays")
    if not np.isfinite(online).all() or not np.isfinite(ema).all():
        raise ValueError("teacher logits must be finite")
    return 0.5 * online + 0.5 * ema


def classification_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if (logits.ndim != 2 or logits.shape[0] != labels.size or labels.size == 0
            or np.any(labels < 0) or np.any(labels >= logits.shape[1])
            or not np.isfinite(logits).all()):
        raise ValueError("logits and labels must be finite, non-empty, and aligned")
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_norm = np.log(np.exp(shifted).sum(axis=1))
    log_prob = shifted - log_norm[:, None]
    probs = np.exp(log_prob)
    top5 = np.argpartition(logits, -min(5, logits.shape[1]), axis=1)[:, -min(5, logits.shape[1]):]
    rows = np.arange(labels.size)
    return {
        "samples": int(labels.size),
        "accuracy": float((logits.argmax(axis=1) == labels).mean()),
        "top5_accuracy": float((top5 == labels[:, None]).any(axis=1).mean()),
        "nll": float(-log_prob[rows, labels].mean()),
        "mean_true_class_probability": float(probs[rows, labels].mean()),
    }


def compare_predictions(reference: np.ndarray, candidate: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    ref_ok, cand_ok = reference.argmax(axis=1) == labels, candidate.argmax(axis=1) == labels
    return {
        "prediction_disagreement_rate": float((reference.argmax(axis=1) != candidate.argmax(axis=1)).mean()),
        "error_to_correct_rate": float((~ref_ok & cand_ok).mean()),
        "correct_to_error_rate": float((ref_ok & ~cand_ok).mean()),
    }


def audit_seed(seed: int, device: torch.device, batch_size: int, num_workers: int) -> dict[str, Any]:
    run_dir = resolve_path(TEACHER_RUNS[seed])
    split_path = resolve_path(f"splits/semantic_hard/seed{seed}/cifar100_60_40_semantic_hard.json")
    config_path, history_path = run_dir / "train_teacher_config.json", run_dir / "train_history.json"
    online_path, ema_path = run_dir / "teacher.pt", run_dir / "teacher_ema.pt"
    required = [split_path, config_path, history_path, online_path, ema_path]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("required registered input missing: " + ", ".join(missing))
    split, config, history = read_json(split_path), read_json(config_path), read_json(history_path)
    known, novel = split.get("known_classes"), split.get("novel_classes")
    if (split.get("protocol") != "semantic_hard"
            or int(split.get("metadata", {}).get("seed", -1)) != seed
            or not isinstance(known, list) or len(known) != 60 or len(set(known)) != 60
            or not isinstance(novel, list) or len(novel) != 40 or len(set(novel)) != 40
            or set(known) & set(novel) or set(known) | set(novel) != set(range(100))):
        raise ValueError(f"seed {seed}: invalid semantic-hard 60/40 split")
    if (int(config.get("seed", -1)) != seed
            or resolve_path(config.get("split_path", "")) != split_path
            or config.get("dataset") != "cifar100" or int(config.get("num_known", -1)) != 60
            or config.get("backbone") != "resnet34" or int(config.get("epochs", -1)) != 15
            or config.get("transform_profile") != "cifar" or int(config.get("image_size", -1)) != 64
            or not config.get("known_only_teacher_data") or float(config.get("teacher_ema_decay", 0.0)) != 0.99
            or not isinstance(history, list) or len(history) != 15):
        raise ValueError(f"seed {seed}: teacher config/history differs from registered known-only recipe")

    _cfg_online, online_payload, online = load_teacher(config_path, online_path, device)
    _cfg_ema, ema_payload, ema = load_teacher(config_path, ema_path, device)
    for role, payload in (("online", online_payload), ("ema", ema_payload)):
        if (payload.get("known_classes") != known or payload.get("novel_classes") != novel
                or not isinstance(payload.get("model"), dict)):
            raise ValueError(f"seed {seed}: {role} checkpoint class mapping differs from split")
    online_best = max(history, key=lambda row: float(row["validation"]["known_acc"]))
    ema_best = max(history, key=lambda row: float(row["ema_validation"]["known_acc"]))
    if (int(config.get("best_epoch", -1)) != int(online_best["epoch"])
            or int(config.get("ema_best_epoch", -1)) != int(ema_best["epoch"])
            or not ema_payload.get("finalization_complete", False)
            or int(ema_payload.get("ema_best_epoch", -1)) != int(ema_best["epoch"])):
        raise ValueError(f"seed {seed}: teacher checkpoint selection/finalization mismatch")

    data_root = Path(config["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    dataset = OpenSetCIFAR100(
        str(data_root), known, train=True,
        transform=build_transforms(64, train=False, profile="cifar"),
        download=False, include_unknown=False,
    )
    train_indices, val_indices = split_known_indices(len(dataset), val_ratio=0.1, seed=seed)
    if (len(dataset), len(train_indices), len(val_indices)) != (30000, 27000, 3000):
        raise ValueError(f"seed {seed}: expected 30,000 known rows split 27,000/3,000")
    loader = DataLoader(Subset(dataset, val_indices), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    online_values, ema_values = extract(online, loader, device), extract(ema, loader, device)
    if (not np.array_equal(online_values["indices"], ema_values["indices"])
            or not np.array_equal(online_values["labels"], ema_values["labels"])
            or len(online_values["labels"]) != 3000):
        raise ValueError(f"seed {seed}: online/EMA validation rows do not align")
    labels = online_values["labels"].astype(np.int64)
    combined = mean_logits(online_values["logits"], ema_values["logits"])
    outputs = {"online": online_values["logits"], "ema": ema_values["logits"], "mean_logits_50_50": combined}
    metrics = {name: classification_metrics(logits, labels) for name, logits in outputs.items()}
    return {
        "seed": seed, "split_path": str(split_path), "split_sha256": sha256(split_path),
        "known_validation_samples": len(labels), "known_train_samples": len(train_indices),
        "selected_epochs": {"online": int(config["best_epoch"]), "ema": int(config["ema_best_epoch"])},
        "input_hashes": {
            "teacher_config": sha256(config_path), "teacher_history": sha256(history_path),
            "online_checkpoint": sha256(online_path), "ema_checkpoint": sha256(ema_path),
        },
        "metrics": metrics,
        "paired_changes": {
            "ensemble_vs_online": compare_predictions(outputs["online"], combined, labels),
            "ensemble_vs_ema": compare_predictions(outputs["ema"], combined, labels),
            "online_vs_ema_disagreement_rate": float((outputs["online"].argmax(1) != outputs["ema"].argmax(1)).mean()),
        },
        "ensemble_definition": "0.5 * online_pre_softmax_logits + 0.5 * ema_pre_softmax_logits; no calibration",
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "used_for_training_calibration_checkpoint_or_method_selection": False,
        "promotion_gate_applied": False,
        "interpretation_limit": "retrospective same-validation checkpoint audit; descriptive only; not a fresh-split confirmation or novel-class evidence",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", default=str(ROOT / "analysis"))
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch size must be positive and workers non-negative")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    output_dir = resolve_path(args.output_dir)
    outputs = {seed: output_dir / f"team_a_online_ema_logit_ensemble_20261205_s{seed}.json" for seed in TEACHER_RUNS}
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite reports: " + ", ".join(existing))
    reports = {seed: audit_seed(seed, device, args.batch_size, args.num_workers) for seed in TEACHER_RUNS}
    for seed, report in reports.items():
        outputs[seed].parent.mkdir(parents=True, exist_ok=True)
        outputs[seed].write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"seed": seed, "metrics": report["metrics"], "paired_changes": report["paired_changes"]}, indent=2))
        print(f"saved: {outputs[seed]}")


if __name__ == "__main__":
    main()
