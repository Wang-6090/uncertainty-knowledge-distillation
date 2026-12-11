"""Oracle novel-only clustering diagnostic for the frozen seed-2201 students.

This deliberately bypasses ``train.discover``: the latter reconstructs the
ordinary discovery bundle and performs validation threshold calibration,
neither of which is needed for a threshold-independent oracle representation
diagnostic. Test labels are used only to select the pre-defined novel subset
and to score the frozen clustering assignments after fitting.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import (  # noqa: E402
    OpenSetCIFAR100,
    build_transforms,
    dataset_source_keys,
    load_json,
)
from novel_discovery.metrics import clustering_report  # noqa: E402
from novel_discovery.models import build_model  # noqa: E402
from novel_discovery.pipeline import cluster_unknown_samples, prepare_cluster_features  # noqa: E402
from train import load_checkpoint  # noqa: E402


SEED = 2201
TAG = "team_a_born_again_student_teacher_20261206_s2201"
SPLIT_PATH = ROOT / "splits/semantic_hard/seed2201/cifar100_60_40_semantic_hard.json"
PROTOCOL_PATH = ROOT / "analysis" / f"{TAG}_protocol.json"
RESULT_PATH = ROOT / "analysis" / f"{TAG}_oracle_novel_cluster.json"
ARMS = {
    "g1_ce_only": ROOT / "runs" / f"{TAG}_g1_ce_only",
    "g1_born_again_kd": ROOT / "runs" / f"{TAG}_g1_born_again_kd",
}
EXPECTED_SPLIT_SHA256 = "89D6F5BCD2562B32D24624EADA86F50B298720AF608B70E0DBF66130CB4C0878"
EXPECTED_CHECKPOINT_SHA256 = {
    "g1_ce_only": "EF0FA383C5926D5EEF73A4FD1C1C4F083E5DCCEEFEBE8A482A8E233111079401",
    "g1_born_again_kd": "7AE2395387A2307AE903CB88C8EB8931F180C41AA2B0A9AD537AAB041F57BEC0",
}
EXPECTED_CONFIG_SHA256 = {
    "g1_ce_only": "506500DFC9BE4CEE513F4E2BFC72A87F85A646466CC37A0B7CF5C8A94881ED0A",
    "g1_born_again_kd": "606F188589BE1FE90ADD34727BB41F04D6AA4FAA1366183736F5A92747CC4466",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()


def ordered_key_hash(keys: list[tuple]) -> str:
    return sha256_json([list(key) for key in keys])


def oracle_novel_clustering(
    features: np.ndarray,
    is_known: np.ndarray,
    raw_labels: np.ndarray,
    *,
    num_novel: int = 40,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Cluster the oracle-selected novel rows; labels are scoring-only inputs."""
    features = np.asarray(features, dtype=np.float32)
    is_known = np.asarray(is_known, dtype=bool).reshape(-1)
    raw_labels = np.asarray(raw_labels).reshape(-1)
    if features.ndim != 2 or len(features) != len(is_known) or len(features) != len(raw_labels):
        raise ValueError("features, is_known, and raw_labels must align")
    novel_mask = ~is_known
    novel_features = features[novel_mask]
    novel_labels = raw_labels[novel_mask]
    if len(novel_labels) < 2 or len(np.unique(novel_labels)) != int(num_novel):
        raise ValueError("oracle novel subset must contain all requested classes and >=2 rows")
    prepared = prepare_cluster_features(
        novel_features, use_pca=True, pca_dim=32, whiten=True
    )
    predictions = cluster_unknown_samples(
        prepared, num_clusters=int(num_novel), method="kmeans", n_init=10, random_state=42
    )
    metrics = clustering_report(novel_labels, predictions)
    counts = np.bincount(predictions, minlength=int(num_novel))
    return metrics, {
        "sample_count": int(len(novel_labels)),
        "class_count": int(len(np.unique(novel_labels))),
        "class_samples_min": int(min(np.unique(novel_labels, return_counts=True)[1])),
        "class_samples_max": int(max(np.unique(novel_labels, return_counts=True)[1])),
        "cluster_size_min": int(counts.min()),
        "cluster_size_max": int(counts.max()),
        "cluster_size_mean": float(counts.mean()),
        "feature_dim_before_pca": int(features.shape[1]),
        "feature_dim_after_pca": int(prepared.shape[1]),
    }


def validate_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    if RESULT_PATH.exists():
        raise FileExistsError(f"result already exists; refusing overwrite: {RESULT_PATH}")
    for path in (SPLIT_PATH, PROTOCOL_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    split_sha = sha256_file(SPLIT_PATH)
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise RuntimeError(f"seed-2201 split hash mismatch: {split_sha}")
    split = load_json(SPLIT_PATH)
    known = list(map(int, split["known_classes"]))
    novel = list(map(int, split["novel_classes"]))
    if len(known) != 60 or len(novel) != 40 or set(known) & set(novel):
        raise RuntimeError("seed-2201 split must be a disjoint 60/40 CIFAR-100 partition")

    configs = {}
    ckpts = {}
    for name, run_dir in ARMS.items():
        config_path = run_dir / "train_student_config.json"
        checkpoint_path = run_dir / "student.pt"
        if not config_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError(f"missing frozen arm artifact under {run_dir}")
        config_sha = sha256_file(config_path)
        checkpoint_sha = sha256_file(checkpoint_path)
        if config_sha != EXPECTED_CONFIG_SHA256[name]:
            raise RuntimeError(f"{name} config hash mismatch: {config_sha}")
        if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256[name]:
            raise RuntimeError(f"{name} checkpoint hash mismatch: {checkpoint_sha}")
        config = load_json(config_path)
        required = {
            "dataset": "cifar100",
            "backbone": "resnet18",
            "image_size": 64,
            "transform_profile": "cifar",
            "proj_dim": 128,
            "dropout": 0.2,
            "cifar_stem": False,
            "known_monitor_split": True,
            "known_only_student_data": True,
        }
        for key, expected in required.items():
            if config.get(key) != expected:
                raise RuntimeError(f"{name} config mismatch for {key}: {config.get(key)!r}")
        configs[name] = config
        ckpts[name] = checkpoint_path
    paired_differences = {
        key: (configs["g1_ce_only"].get(key), configs["g1_born_again_kd"].get(key))
        for key in sorted(set(configs["g1_ce_only"]) | set(configs["g1_born_again_kd"]))
        if configs["g1_ce_only"].get(key) != configs["g1_born_again_kd"].get(key)
    }
    allowed_differences = {
        "alpha_kd",
        "teacher_ckpt",
        "work_dir",
        "student_ckpt",
        # These are post-training selection outcomes, not recipe settings.
        "best_checkpoint_selection_score",
        "best_epoch",
        "best_val_known_acc",
    }
    unexpected = {
        key: value for key, value in paired_differences.items()
        if key not in allowed_differences
    }
    if unexpected:
        raise RuntimeError(f"paired G1 configs differ beyond registered KD/path fields: {unexpected}")
    if configs["g1_ce_only"].get("alpha_kd") != 0.0 or configs["g1_born_again_kd"].get("alpha_kd") != 1.0:
        raise RuntimeError("paired G1 alpha_kd values do not match registered 0/1 comparison")
    return split, {
        "configs": configs,
        "checkpoints": ckpts,
        "split_sha256": split_sha,
        "paired_config_differences": paired_differences,
    }


def main() -> None:
    split, artifacts = validate_inputs()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was available for the registered training; refusing CPU substitution")
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    transform = build_transforms(64, train=False, profile="cifar", cifar_stats="cifar100")
    dataset = OpenSetCIFAR100(
        root=str(ROOT / "data"),
        known_classes=split["known_classes"],
        train=False,
        transform=transform,
        download=False,
        include_unknown=True,
    )
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    test_keys = dataset_source_keys(dataset)
    source_info = {
        "source": "CIFAR-100 official test split",
        "ordered_source_key_sha256": ordered_key_hash(test_keys),
        "sample_count": int(len(dataset)),
    }

    arms: dict[str, Any] = {}
    for name, run_dir in ARMS.items():
        config = artifacts["configs"][name]
        model = build_model(
            num_classes=len(split["known_classes"]),
            backbone="resnet18",
            proj_dim=int(config["proj_dim"]),
            dropout=float(config["dropout"]),
            pretrained=False,
            cifar_stem=bool(config["cifar_stem"]),
            rejection_feature_dim=int(config.get("rejection_feature_dim", 0)),
            independent_rejection_encoder=bool(config.get("independent_rejection_encoder", False)),
            independent_rejection_encoder_init=config.get("independent_rejection_encoder_init", "shared_backbone"),
            independent_rejection_input_norm=config.get("independent_rejection_input_norm", "none"),
            structure_feature_dim=int(config.get("structure_feature_dim", 0)),
        ).to(device)
        checkpoint = load_checkpoint(
            model,
            artifacts["checkpoints"][name],
            device,
            expected_known_classes=split["known_classes"],
            expected_novel_classes=split["novel_classes"],
        )
        model.eval()
        feature_parts, known_parts, raw_label_parts = [], [], []
        with torch.inference_mode():
            for images, _mapped_labels, raw_labels, is_known, _source_indices in loader:
                output = model(images.to(device, non_blocking=True))
                feature_parts.append(output["features"].float().cpu().numpy())
                known_parts.append(is_known.cpu().numpy().astype(bool))
                raw_label_parts.append(raw_labels.cpu().numpy())
        features = np.concatenate(feature_parts)
        is_known = np.concatenate(known_parts)
        raw_labels = np.concatenate(raw_label_parts)
        if int(is_known.sum()) != 6000 or int((~is_known).sum()) != 4000:
            raise RuntimeError("CIFAR-100 test-role class counts differ from expected 6000/4000")
        metrics, diagnostic = oracle_novel_clustering(
            features, is_known, raw_labels, num_novel=len(split["novel_classes"])
        )
        arms[name] = {
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256[name],
            "metrics": metrics,
            "diagnostics": diagnostic,
        }
        print(f"[{name}] {json.dumps(arms[name], sort_keys=True)}", flush=True)
        del model, checkpoint, features, is_known, raw_labels
        torch.cuda.empty_cache()

    metrics_ce = arms["g1_ce_only"]["metrics"]
    metrics_kd = arms["g1_born_again_kd"]["metrics"]
    result = {
        "purpose": "single-split, oracle novel-only representation clustering diagnostic for frozen seed-2201 G1 students",
        "seed": SEED,
        "split_sha256": artifacts["split_sha256"],
        "known_classes": list(map(int, split["known_classes"])),
        "novel_classes": list(map(int, split["novel_classes"])),
        "test_source": source_info,
        "data_flow": {
            "training_data_constructed": False,
            "selection_data_constructed": False,
            "sealed_monitor_constructed_or_read": False,
            "validation_or_threshold_calibration_performed": False,
            "test_images_used_for_checkpoint_selection_or_tuning": False,
            "test_labels_used_for_training_or_calibration": False,
            "oracle_novel_membership_uses_test_class_labels": True,
            "test_labels_used_for_clustering_fit": False,
            "test_labels_used_only_for_oracle_subset_and_final_metrics": True,
        },
        "frozen_conditions": {
            "feature": "classification backbone feature (output['features'])",
            "preprocessing": "per-row L2 normalization; PCA(32, whiten=True, random_state=42); post-PCA row L2 normalization",
            "clustering": "KMeans(n_clusters=40, n_init=10, random_state=42)",
            "oracle_k": 40,
            "oracle_k_is_deployment_eligible": False,
            "no_parameter_or_method_selection_from_test_metrics": True,
            "paired_config_differences": artifacts["paired_config_differences"],
        },
        "arms": arms,
        "delta_kd_minus_ce": {
            key: float(metrics_kd[key] - metrics_ce[key])
            for key in ("acc", "nmi", "ari")
        },
        "interpretation_limit": "This is an oracle upper-bound diagnostic on one CIFAR-100 split, not end-to-end GCD performance, not Auto-K, not a multi-seed confirmation, and not a method-selection result.",
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULT_PATH.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"saved report: {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
