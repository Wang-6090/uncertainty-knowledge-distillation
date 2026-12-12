"""Dry-run audit for the opt-in known-only train/selection/monitor partition."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import (  # noqa: E402
    OpenSetCIFAR100,
    dataset_source_keys,
    split_known_train_selection_monitor_indices,
)
def _ordered_key_digest(keys: list[tuple]) -> str:
    serialized = json.dumps(keys, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest().upper()


def audit_partition(split_path: Path, data_root: Path) -> dict[str, Any]:
    split_bytes = split_path.read_bytes()
    split = json.loads(split_bytes)
    known_classes = split.get("known_classes")
    if (split.get("protocol") != "semantic_hard"
            or not isinstance(known_classes, list)
            or len(known_classes) != 60
            or len(set(known_classes)) != 60):
        raise ValueError("expected a semantic-hard CIFAR-100 split with 60 unique known classes")

    dataset = OpenSetCIFAR100(
        str(data_root), known_classes, train=True, transform=None,
        download=False, include_unknown=False,
    )
    known_to_index = {int(label): index for index, label in enumerate(known_classes)}
    labels = [
        known_to_index[int(dataset.base.targets[source_index])]
        for source_index in dataset.allowed_indices
    ]
    train_indices, selection_indices, monitor_indices = (
        split_known_train_selection_monitor_indices(labels, int(split["metadata"]["seed"]))
    )
    roles = {
        "train": train_indices,
        "selection": selection_indices,
        "monitor": monitor_indices,
    }
    keys = {
        name: dataset_source_keys(Subset(dataset, indices))
        for name, indices in roles.items()
    }
    key_sets = {name: set(value) for name, value in keys.items()}
    if any(
        key_sets[left] & key_sets[right]
        for left, right in (("train", "selection"), ("train", "monitor"), ("selection", "monitor"))
    ):
        raise RuntimeError("source-key overlap detected across train/selection/monitor roles")
    if sum(len(role) for role in roles.values()) != len(dataset):
        raise RuntimeError("role sizes do not cover the known-only source dataset")

    role_report = {}
    for name, indices in roles.items():
        counts = [0] * len(known_classes)
        for index in indices:
            counts[labels[index]] += 1
        role_report[name] = {
            "samples": len(indices),
            "per_class_count_min": min(counts),
            "per_class_count_max": max(counts),
            "ordered_source_keys_sha256": _ordered_key_digest(keys[name]),
        }
    return {
        "purpose": "known-only data-role dry-run; no model inference or training",
        "split_path": str(split_path.resolve()),
        "split_sha256": hashlib.sha256(split_bytes).hexdigest().upper(),
        "known_source_samples": len(dataset),
        "roles": role_report,
        "source_key_pairwise_disjoint": True,
        "source_key_union_covers_known_data": True,
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "model_loaded_or_trained": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    split_path = Path(args.split_path)
    if not split_path.is_absolute():
        split_path = ROOT / split_path
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    print(json.dumps(audit_partition(split_path, data_root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
