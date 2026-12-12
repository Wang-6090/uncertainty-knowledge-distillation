"""Known-validation fine-class neighborhood audit for frozen teacher/CE pairs.

This is a descriptive representation diagnostic, not a training or discovery
evaluation. It constructs only CIFAR-100's known training partition and splits
that partition into its registered known-train bank and known-validation
queries. Unknown/test data and labels are never instantiated or read.
"""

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
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402
from scripts.audit_teacher_ce_rank_complementarity import read_json, resolve_path  # noqa: E402


def neighborhood_metrics(neighbor_labels: np.ndarray, query_labels: np.ndarray) -> dict[str, Any]:
    """Summarize true-label retrieval quality for an ordered neighbor matrix."""
    neighbors = np.asarray(neighbor_labels, dtype=np.int64)
    labels = np.asarray(query_labels, dtype=np.int64)
    if neighbors.ndim != 2 or labels.ndim != 1 or neighbors.shape[0] != labels.size:
        raise ValueError("neighbor labels must be [N,K] and align with query labels")
    if labels.size == 0 or neighbors.shape[1] == 0:
        raise ValueError("neighborhood metrics require non-empty queries and neighbors")
    if np.any(labels < 0) or np.any(neighbors < 0):
        raise ValueError("mapped known labels must be non-negative")

    same = neighbors == labels[:, None]
    result: dict[str, Any] = {"count": int(labels.size)}
    for k in (1, 5, 10):
        if neighbors.shape[1] < k:
            continue
        hits = same[:, :k]
        per_query_purity = hits.mean(axis=1)
        result[f"purity_at_{k}"] = float(per_query_purity.mean())
        result[f"hit_at_{k}"] = float(hits.any(axis=1).mean())
        per_class = [float(per_query_purity[labels == cls].mean()) for cls in np.unique(labels)]
        result[f"macro_purity_at_{k}"] = float(np.mean(per_class))
    first_hit_rank = np.full(labels.size, np.inf, dtype=np.float64)
    has_hit = same.any(axis=1)
    if has_hit.any():
        first_hit_rank[has_hit] = same[has_hit].argmax(axis=1) + 1
    result["reciprocal_rank_within_k"] = float(np.where(np.isfinite(first_hit_rank), 1.0 / first_hit_rank, 0.0).mean())
    result["hit_within_k"] = float(has_hit.mean())
    return result


@torch.inference_mode()
def extract(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    model.eval()
    for images, mapped_labels, _raw_labels, is_known, sample_indices in loader:
        if not bool(is_known.all()):
            raise ValueError("known-class neighborhood audit received a non-known row")
        output = model(images.to(device, non_blocking=True))
        features.append(F.normalize(output["features"].float(), dim=-1).cpu().numpy())
        labels.append(mapped_labels.cpu().numpy().astype(np.int64))
        indices.append(sample_indices.cpu().numpy().astype(np.int64))
    if not features:
        raise ValueError("cannot extract an empty known-only loader")
    return {"features": np.concatenate(features), "labels": np.concatenate(labels), "indices": np.concatenate(indices)}


def ordered_neighbor_labels(
    query: np.ndarray, bank: np.ndarray, bank_labels: np.ndarray, k: int, batch_size: int = 64
) -> np.ndarray:
    if query.ndim != 2 or bank.ndim != 2 or query.shape[1] != bank.shape[1]:
        raise ValueError("query and bank must be 2D arrays with matching feature dimensions")
    if bank_labels.shape != (bank.shape[0],) or not 1 <= k <= bank.shape[0]:
        raise ValueError("invalid bank labels or k")
    rows: list[np.ndarray] = []
    for start in range(0, len(query), batch_size):
        similarities = query[start : start + batch_size] @ bank.T
        candidates = np.argpartition(similarities, -k, axis=1)[:, -k:]
        values = np.take_along_axis(similarities, candidates, axis=1)
        order = np.argsort(-values, axis=1, kind="stable")
        rows.append(bank_labels[np.take_along_axis(candidates, order, axis=1)])
    return np.concatenate(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_seed(seed: int, device: torch.device, batch_size: int) -> dict[str, Any]:
    split_path = ROOT / "splits" / "semantic_hard" / f"seed{seed}" / "cifar100_60_40_semantic_hard.json"
    run_root = ROOT / "runs" / f"team_a_formal_ce_kd_20261122_s{seed}"
    teacher_config_path = run_root.with_name(run_root.name + "_teacher") / "train_teacher_config.json"
    teacher_checkpoint_path = teacher_config_path.parent / "teacher.pt"
    ce_config_path = run_root.with_name(run_root.name + "_ce_only") / "train_student_config.json"
    ce_checkpoint_path = ce_config_path.parent / "student.pt"
    for path in (split_path, teacher_config_path, teacher_checkpoint_path, ce_config_path, ce_checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    split = read_json(split_path)
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if split.get("protocol") != "semantic_hard" or int(split.get("metadata", {}).get("seed", -1)) != seed:
        raise ValueError(f"semantic-hard split metadata mismatch for seed {seed}")
    if len(known_classes) != 60 or len(set(known_classes)) != 60 or len(novel_classes) != 40 or set(known_classes) & set(novel_classes):
        raise ValueError(f"invalid 60/40 class lists for seed {seed}")

    teacher_config, teacher_payload, teacher = load_teacher(teacher_config_path, teacher_checkpoint_path, device)
    ce_config, ce_payload, ce_student = load_teacher(ce_config_path, ce_checkpoint_path, device)
    for role, config, payload in (("teacher", teacher_config, teacher_payload), ("ce_only", ce_config, ce_payload)):
        if int(config.get("seed", -1)) != seed or resolve_path(config["split_path"]) != split_path.resolve():
            raise ValueError(f"{role} provenance does not match seed {seed}")
        if config.get("dataset") != "cifar100" or config.get("transform_profile") != "cifar" or int(config.get("num_known", -1)) != 60:
            raise ValueError(f"{role} must use the CIFAR-100 semantic-hard 60-class protocol")
        if config.get("limit_train", 0) not in (0, None) or config.get("limit_val", 0) not in (0, None):
            raise ValueError(f"{role} checkpoint used a subsampled training/validation protocol")
        if payload.get("known_classes") != known_classes or payload.get("novel_classes") != novel_classes:
            raise ValueError(f"{role} checkpoint class lists differ from the registered split")
    if float(ce_config.get("alpha_kd", -1.0)) != 0.0:
        raise ValueError("student checkpoint is not the registered CE-only control")
    shared = ("dataset", "data_root", "seed", "image_size", "transform_profile", "limit_val", "known_split_mode")
    mismatches = {key: (teacher_config.get(key), ce_config.get(key)) for key in shared if teacher_config.get(key) != ce_config.get(key)}
    if mismatches:
        raise ValueError(f"teacher/CE preprocessing mismatch: {mismatches}")

    data_root = Path(teacher_config["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(teacher_config["image_size"]), train=False, profile="cifar"),
        download=False, include_unknown=False,
    )
    train_indices, validation_indices = split_known_indices(len(dataset), val_ratio=0.1, seed=seed)
    if (len(train_indices), len(validation_indices)) != (27000, 3000):
        raise ValueError(f"expected 27000/3000 known rows, got {len(train_indices)}/{len(validation_indices)}")
    loader_kwargs = {"batch_size": batch_size, "shuffle": False, "num_workers": 0, "pin_memory": device.type == "cuda"}
    bank_loader = DataLoader(Subset(dataset, train_indices), **loader_kwargs)
    query_loader = DataLoader(Subset(dataset, validation_indices), **loader_kwargs)
    teacher_bank, ce_bank = extract(teacher, bank_loader, device), extract(ce_student, bank_loader, device)
    teacher_query, ce_query = extract(teacher, query_loader, device), extract(ce_student, query_loader, device)
    for scope, left, right in (("train bank", teacher_bank, ce_bank), ("validation query", teacher_query, ce_query)):
        if not np.array_equal(left["indices"], right["indices"]) or not np.array_equal(left["labels"], right["labels"]):
            raise ValueError(f"teacher/CE {scope} row alignment mismatch")
    if np.intersect1d(teacher_bank["indices"], teacher_query["indices"]).size:
        raise ValueError("known-train bank overlaps known-validation query IDs")

    metrics = {}
    for name, bank, query in (("teacher", teacher_bank, teacher_query), ("ce_only", ce_bank, ce_query)):
        neighbor_labels = ordered_neighbor_labels(query["features"], bank["features"], bank["labels"], k=10)
        metrics[name] = neighborhood_metrics(neighbor_labels, query["labels"])
    delta = {
        key: metrics["teacher"][key] - metrics["ce_only"][key]
        for key in metrics["teacher"] if key != "count"
    }
    return {
        "seed": seed,
        "split_sha256": sha256(split_path),
        "teacher_checkpoint_sha256": sha256(teacher_checkpoint_path),
        "ce_checkpoint_sha256": sha256(ce_checkpoint_path),
        "known_train_bank_rows": len(train_indices),
        "known_validation_query_rows": len(validation_indices),
        "test_split_instantiated": False,
        "unknown_or_test_examples_iterated": False,
        "validation_labels_used_for": "post-inference fine-class neighborhood metrics only",
        "used_for_training_calibration_checkpoint_or_hyperparameter_selection": False,
        "metrics": metrics,
        "teacher_minus_ce": delta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 3407])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/team_a_known_class_neighborhood_quality_20261203.json")
    args = parser.parse_args()
    output = resolve_path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    seeds = list(dict.fromkeys(args.seeds))
    if set(seeds) != {42, 123, 3407}:
        raise ValueError("this descriptive audit is preregistered only for formal seeds 42, 123, and 3407")
    reports = [audit_seed(seed, device, args.batch_size) for seed in seeds]
    result = {
        "purpose": "descriptive known-validation fine-class neighborhood quality for frozen formal teacher/CE pairs",
        "interpretation": "overlapping class splits and validation rows previously used for checkpoint selection; not an independent performance estimate or novel-class transfer test",
        "protocol": {"seeds": seeds, "k_values": [1, 5, 10], "feature_distance": "cosine on L2-normalized classification features", "bank": "known-train CIFAR-100 train rows only", "queries": "registered known-validation rows from CIFAR-100 train partition only", "unknown_or_test_data_constructed": False},
        "seeds": reports,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
