"""Train the registered Born-Again seed-2202 split and run paired GCD discovery."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import (  # noqa: E402
    DataBundle,
    OpenSetCIFAR100,
    build_transforms,
    dataset_source_keys,
    split_known_train_selection_monitor_indices,
)
from scripts import run_born_again_ce_student_teacher as screen  # noqa: E402
from train import discover, parse_args  # noqa: E402


SEED = 2202
TAG = "team_a_born_again_fresh_split_gcd_20261206_s2202"
SCREEN_TAG = f"team_a_born_again_student_teacher_20261206_s{SEED}"
SPLIT_PATH = ROOT / f"splits/semantic_hard/seed{SEED}/cifar100_60_40_semantic_hard.json"
PROTOCOL_PATH = ROOT / "analysis" / f"{TAG}_protocol.json"
REPORT_PATH = ROOT / "analysis" / f"{TAG}.json"
SOURCE_DISCOVERY_CONFIG = ROOT / "runs/team_a_formal_ce_kd_20261122_s3407_ce_only_discover/discover_config.json"
SCREEN_ROOT = ROOT / "runs"
SCREEN_RUN_DIRS = {
    "g0_ce_teacher": SCREEN_ROOT / f"{SCREEN_TAG}_g0_ce_teacher",
    "g1_ce_only": SCREEN_ROOT / f"{SCREEN_TAG}_g1_ce_only",
    "g1_born_again_kd": SCREEN_ROOT / f"{SCREEN_TAG}_g1_born_again_kd",
}
DISCOVERY_DIRS = {
    "g1_ce_only": SCREEN_ROOT / f"{TAG}_g1_ce_only_discover",
    "g1_born_again_kd": SCREEN_ROOT / f"{TAG}_g1_born_again_kd_discover",
}

BASE_ARGS = screen._base_args
BASE_VALIDATE_RECIPE = screen._validate_recipe
screen.SEED = SEED
screen.TAG = SCREEN_TAG
screen.SPLIT_PATH = SPLIT_PATH
screen.PROTOCOL_PATH = ROOT / "analysis" / f"{SCREEN_TAG}_protocol.json"
screen.REPORT_PATH = ROOT / "analysis" / f"{SCREEN_TAG}.json"
screen.RUN_DIRS = SCREEN_RUN_DIRS


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def save_json_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, default=str)
        stream.write("\n")


def registered_base_args(command: str, role: str, alpha_kd: float = 0.0):
    args = BASE_ARGS(command, role, alpha_kd)
    args.encoder_lr_scale = 0.1
    args.fail_on_collapsed_known_features = True
    return args


def validate_registered_recipe(args, role: str, alpha_kd: float = 0.0) -> None:
    # Preserve and call the original validator. ``screen._validate_recipe`` is
    # replaced below so the seed-specific constraints are applied by
    # ``build_recipes`` too; calling that patched attribute here would recurse.
    BASE_VALIDATE_RECIPE(args, role, alpha_kd)
    if args.encoder_lr_scale != 0.1 or not args.fail_on_collapsed_known_features:
        raise ValueError("seed-2202 requires encoder LR scale 0.1 and the collapse guard")


screen._base_args = registered_base_args
screen._validate_recipe = validate_registered_recipe


def target_paths() -> list[Path]:
    return [
        SPLIT_PATH,
        PROTOCOL_PATH,
        REPORT_PATH,
        screen.PROTOCOL_PATH,
        screen.REPORT_PATH,
        *SCREEN_RUN_DIRS.values(),
        *DISCOVERY_DIRS.values(),
    ]


def role_manifest(split: dict[str, Any]) -> dict[str, Any]:
    transform = build_transforms(64, train=False, profile="cifar", cifar_stats="cifar100")
    source = OpenSetCIFAR100(
        str(ROOT / "data"), split["known_classes"], train=True,
        transform=transform, download=False, include_unknown=False,
    )
    known_to_idx = {int(raw): index for index, raw in enumerate(split["known_classes"])}
    labels = [known_to_idx[int(source.base.targets[index])] for index in source.allowed_indices]
    train_idx, selection_idx, calibration_idx = split_known_train_selection_monitor_indices(labels, SEED)
    indices = {"train": train_idx, "selection": selection_idx, "calibration": calibration_idx}
    if {key: len(value) for key, value in indices.items()} != {
        "train": 27000, "selection": 1500, "calibration": 1500
    }:
        raise ValueError("expected 27,000 train / 1,500 selection / 1,500 calibration rows")
    role_sets = {key: set(value) for key, value in indices.items()}
    if any(role_sets[a] & role_sets[b] for a, b in (("train", "selection"), ("train", "calibration"), ("selection", "calibration"))):
        raise ValueError("train/selection/calibration roles overlap")
    if set.union(*role_sets.values()) != set(range(len(source))):
        raise ValueError("registered roles do not cover the full known CIFAR training source")
    class_counts: dict[str, dict[int, int]] = {}
    role_hashes = {}
    for role, rows in indices.items():
        counts: dict[int, int] = {}
        for row in rows:
            mapped = labels[int(row)]
            counts[mapped] = counts.get(mapped, 0) + 1
        expected = 450 if role == "train" else 25
        if len(counts) != 60 or set(counts.values()) != {expected}:
            raise ValueError(f"{role} is not balanced at {expected} rows per known class")
        class_counts[role] = counts
        config_role = "val" if role == "selection" else "monitor" if role == "calibration" else role
        keys = dataset_source_keys(Subset(source, rows))
        payload = json.dumps(keys, ensure_ascii=False, separators=(",", ":"), default=str)
        role_hashes[config_role] = hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()
    return {
        "source": source,
        "indices": indices,
        "counts": {key: len(value) for key, value in indices.items()},
        "class_counts": class_counts,
        "config_role_hashes": role_hashes,
    }


def expected_discovery_settings() -> dict[str, Any]:
    return {
        "score_mode": "max_softmax",
        "threshold_policy": "known_coverage",
        "target_known_coverage": 0.95,
        "cluster_k": "auto",
        "cluster_method": "kmeans",
        "cluster_feature": "projection_pca",
        "cluster_selection": "silhouette",
        "max_auto_clusters": 50,
        "cluster_pca_dim": 32,
        "cluster_normalize": False,
        "cluster_n_init": 10,
        "cluster_candidate_mode": "detector",
        "candidate_purify": "none",
        "candidate_keep_ratio": 1.0,
    }


def load_discovery_args(arm: str, device: str):
    if not SOURCE_DISCOVERY_CONFIG.is_file():
        raise FileNotFoundError(SOURCE_DISCOVERY_CONFIG)
    source = json.loads(SOURCE_DISCOVERY_CONFIG.read_text(encoding="utf-8"))
    args = parse_args(["discover"])
    for key, value in source.items():
        if hasattr(args, key):
            setattr(args, key, value)
    args.dataset = "cifar100"
    args.data_root = str(ROOT / "data")
    args.split_path = str(SPLIT_PATH)
    args.seed = SEED
    args.model_seed = None
    args.num_known = 60
    args.num_novel = 40
    args.image_size = 64
    args.transform_profile = "cifar"
    args.pretrained = False  # full checkpoint load overwrites all model weights
    args.backbone = "resnet18"
    args.student_backbone = "resnet18"
    args.proj_dim = 128
    args.dropout = 0.2
    args.cifar_stem = False
    args.rejection_feature_dim = 0
    args.independent_rejection_encoder = False
    args.structure_feature_dim = 0
    args.student_ckpt = str(SCREEN_RUN_DIRS[arm] / "student.pt")
    args.work_dir = str(DISCOVERY_DIRS[arm])
    args.device = device
    args.batch_size = 128
    args.num_workers = 0
    args.open_val_ratio = 0.0
    args.calibration_ratio = 0.0
    args.score_mode = "max_softmax"
    args.auto_calibrate_score = False
    args.threshold_policy = "known_coverage"
    args.target_known_coverage = 0.95
    args.cluster_k = "auto"
    args.cluster_method = "kmeans"
    args.cluster_feature = "projection_pca"
    args.cluster_selection = "silhouette"
    args.max_auto_clusters = 50
    args.cluster_pca_dim = 32
    args.cluster_normalize = False
    args.cluster_no_whiten = False
    args.cluster_n_init = 10
    args.cluster_stability_repeats = 5
    args.skip_clustering = False
    args.cluster_candidate_mode = "detector"
    args.candidate_purify = "none"
    args.candidate_keep_ratio = 1.0
    args.temperature_calibration = False
    args.boundary_uncertainty_band_multiplier = 0.0
    args.boundary_uncertainty_alpha = 0.0
    args.save_candidate_pool = False
    args.save_calibration_scores = False
    for key, expected in expected_discovery_settings().items():
        if getattr(args, key) != expected:
            raise ValueError(f"registered discovery setting drift for {key}: {getattr(args, key)!r}")
    return args


def discovery_bundle_builder(args, role_state: dict[str, Any]):
    """Build exact post-training data roles; no generic role reconstruction."""
    split = role_state["split"]
    manifest = role_state["manifest"]
    indices = manifest["indices"]
    train_source = OpenSetCIFAR100(
        args.data_root,
        split["known_classes"],
        train=True,
        transform=build_transforms(args.image_size, train=True, profile="cifar", cifar_stats="cifar100"),
        download=False,
        include_unknown=False,
    )
    eval_source = OpenSetCIFAR100(
        args.data_root,
        split["known_classes"],
        train=True,
        transform=build_transforms(args.image_size, train=False, profile="cifar", cifar_stats="cifar100"),
        download=False,
        include_unknown=False,
    )
    test_source = OpenSetCIFAR100(
        args.data_root,
        split["known_classes"],
        train=False,
        transform=build_transforms(args.image_size, train=False, profile="cifar", cifar_stats="cifar100"),
        download=False,
        include_unknown=True,
    )
    observed_hashes = {}
    for config_role, role in (("train", "train"), ("val", "selection"), ("monitor", "calibration")):
        source = train_source if role == "train" else eval_source
        keys = dataset_source_keys(Subset(source, indices[role]))
        observed_hashes[config_role] = hashlib.sha256(
            json.dumps(keys, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest().upper()
    if observed_hashes != manifest["config_role_hashes"]:
        raise RuntimeError("discovery data roles differ from the pre-registered source hashes")
    return DataBundle(
        train=Subset(train_source, indices["train"]),
        val=Subset(eval_source, indices["selection"]),
        calibration=Subset(eval_source, indices["calibration"]),
        open_val=None,
        test=test_source,
        known_classes=split["known_classes"],
        novel_classes=split["novel_classes"],
        discovery_pool=None,
    )


def extract_discovery_summary(report: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "auroc", "aupr", "fpr95", "known_accept_rate", "unknown_reject_rate",
        "calibration_known_accept_rate", "cluster_candidate_count",
        "cluster_candidate_purity", "cluster_candidate_unknown_recall",
        "cluster_candidate_false_reject_count_before_purification",
        "cluster_unknown_only_acc", "cluster_unknown_only_nmi", "cluster_unknown_only_ari",
        "cluster_all_unknown_oracle_acc", "cluster_all_unknown_oracle_nmi",
        "cluster_all_unknown_oracle_ari", "cluster_k", "cluster_true_k",
        "cluster_k_abs_error", "cluster_feature", "cluster_selection",
    )
    return {key: report.get(key) for key in keys}


def run_preflight() -> dict[str, Any]:
    blocked = [path for path in target_paths() if path.exists()]
    if blocked:
        raise FileExistsError("refusing to overwrite existing targets: " + ", ".join(map(str, blocked)))
    if not (ROOT / "data/cifar-100-python/train").is_file() or not (ROOT / "data/cifar-100-python/meta").is_file():
        raise FileNotFoundError("cached CIFAR-100 train/meta files are required")
    candidate = screen._load_split_or_build(ROOT / "data", write=False)
    manifest = role_manifest(candidate)
    recipes = screen.build_recipes()
    for args, role, kd in ((recipes[0], "teacher", 0.0), (recipes[1], "student", 0.0), (recipes[2], "student", 1.0)):
        validate_registered_recipe(args, role, kd)
    model_check = screen._ensure_model_compatibility()
    discovery_args = {arm: load_discovery_args(arm, "cuda" if torch.cuda.is_available() else "cpu") for arm in DISCOVERY_DIRS}
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this registered replication")
    return {
        "preflight_pass": True,
        "training_started": False,
        "split_written": False,
        "seed": SEED,
        "known_class_count": len(candidate["known_classes"]),
        "novel_class_count": len(candidate["novel_classes"]),
        "split_unique": True,
        "role_counts": manifest["counts"],
        "role_hashes": manifest["config_role_hashes"],
        "model_compatibility": model_check,
        "device": "cuda",
        "historical_discovery_config": str(SOURCE_DISCOVERY_CONFIG),
        "historical_discovery_config_sha256": digest(SOURCE_DISCOVERY_CONFIG),
        "frozen_discovery_settings": expected_discovery_settings(),
        "arm_work_dirs": {key: str(value) for key, value in SCREEN_RUN_DIRS.items()},
        "discovery_arms": {key: {"output": str(DISCOVERY_DIRS[key]), "score": discovery_args[key].score_mode} for key in DISCOVERY_DIRS},
    }


def run_experiment() -> None:
    preflight = run_preflight()
    candidate = screen._load_split_or_build(ROOT / "data", write=False)
    manifest = role_manifest(candidate)
    protocol = {
        "protocol": "Born-Again fresh-split end-to-end GCD confirmation",
        "seed": SEED,
        "split_candidate": candidate,
        "role_counts": manifest["counts"],
        "role_source_key_sha256": manifest["config_role_hashes"],
        "preflight": preflight,
        "calibration_role": "the training runner's monitor role, opened only after checkpoints freeze for the predeclared known-only screen diagnostic, then reused for downstream known-coverage threshold calibration; not a sealed monitor",
        "sealed_monitor_exists": False,
        "official_test_constructed_before_all_checkpoints_frozen": False,
        "downstream_settings": expected_discovery_settings(),
        "test_labels_used_for_training_or_calibration": False,
        "test_labels_used_for_candidate_or_auto_k_selection": False,
        "test_labels_used_only_for_final_metrics_and_oracle_diagnostics": True,
        "no_seed2201_test_metric_used_for_method_selection": True,
    }
    save_json_exclusive(PROTOCOL_PATH, protocol)
    # The screen runner generates the split only after its own empty-path and
    # model/recipe guards. It must finish and freeze all checkpoints before any
    # CIFAR-100 test dataset is constructed by this continuation.
    previous_argv = sys.argv
    try:
        sys.argv = [str(Path(__file__))]
        screen.main()
    finally:
        sys.argv = previous_argv

    if not all((SCREEN_RUN_DIRS[name] / ("teacher.pt" if name == "g0_ce_teacher" else "student.pt")).is_file() for name in SCREEN_RUN_DIRS):
        raise RuntimeError("not all frozen checkpoints exist after screen training")
    frozen_ckpt = {
        name: digest(SCREEN_RUN_DIRS[name] / ("teacher.pt" if name == "g0_ce_teacher" else "student.pt"))
        for name in SCREEN_RUN_DIRS
    }
    frozen_cfg = {
        "g0_ce_teacher": digest(SCREEN_RUN_DIRS["g0_ce_teacher"] / "train_teacher_config.json"),
        "g1_ce_only": digest(SCREEN_RUN_DIRS["g1_ce_only"] / "train_student_config.json"),
        "g1_born_again_kd": digest(SCREEN_RUN_DIRS["g1_born_again_kd"] / "train_student_config.json"),
    }
    for name, run_dir in SCREEN_RUN_DIRS.items():
        config_name = "train_teacher_config.json" if name == "g0_ce_teacher" else "train_student_config.json"
        config = json.loads((run_dir / config_name).read_text(encoding="utf-8"))
        if config.get("known_monitor_role_source_key_sha256") != manifest["config_role_hashes"]:
            raise RuntimeError(f"{name} frozen config has incorrect role hashes")
    protocol["frozen_checkpoint_sha256"] = frozen_ckpt
    protocol["frozen_config_sha256"] = frozen_cfg
    protocol["all_checkpoints_frozen_before_test_construction"] = True
    protocol["training_screen_report"] = str(screen.REPORT_PATH)
    PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    import train as train_module

    role_state = {"split": candidate, "manifest": manifest}
    original_builder = train_module.build_bundle_from_args
    train_module.build_bundle_from_args = lambda args: discovery_bundle_builder(args, role_state)
    arm_results = {}
    try:
        for arm in DISCOVERY_DIRS:
            args = load_discovery_args(arm, "cuda")
            if DISCOVERY_DIRS[arm].exists():
                raise FileExistsError(f"refusing to overwrite discovery output: {DISCOVERY_DIRS[arm]}")
            discover(args)
            report_path = DISCOVERY_DIRS[arm] / "discovery_report.json"
            calibration_path = DISCOVERY_DIRS[arm] / "calibration_report.json"
            config_path = DISCOVERY_DIRS[arm] / "discover_config.json"
            if not report_path.is_file() or not calibration_path.is_file() or not config_path.is_file():
                raise RuntimeError(f"discover did not produce its report/calibration/config for {arm}")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
            config = json.loads(config_path.read_text(encoding="utf-8"))
            role_audit = calibration.get("validation_protocol", {}).get("sample_index_audit", {})
            if role_audit.get("disjoint") is not True or role_audit.get("overlap_count") != 0:
                raise RuntimeError(f"selection/calibration disjointness audit failed in {arm}")
            validation_protocol = calibration.get("validation_protocol", {})
            if (
                validation_protocol.get("checkpoint_selection_samples") != 1500
                or validation_protocol.get("threshold_calibration_samples") != 1500
                or validation_protocol.get("uses_disjoint_calibration_subset") is not True
            ):
                raise RuntimeError(f"selection/calibration role-size audit failed in {arm}")
            threshold_policy = calibration.get("threshold_policy", {})
            if (
                threshold_policy.get("type") != "known_val_known_coverage"
                or threshold_policy.get("target_known_coverage") != 0.95
            ):
                raise RuntimeError(f"known-only 95% threshold calibration audit failed in {arm}")
            if any((config.get(key) != value) for key, value in expected_discovery_settings().items()):
                raise RuntimeError(f"frozen discovery settings changed in {arm}")
            arm_results[arm] = {
                "checkpoint_sha256": frozen_ckpt[arm],
                "discover_config_sha256": digest(config_path),
                "discovery_report_sha256": digest(report_path),
                "calibration_report_sha256": digest(calibration_path),
                "summary": extract_discovery_summary(report),
                "calibration_role_audit": role_audit,
                "calibration_protocol": {
                    "selection_samples": validation_protocol["checkpoint_selection_samples"],
                    "calibration_samples": validation_protocol["threshold_calibration_samples"],
                    "threshold_policy": threshold_policy,
                    "test_labels_used_for_calibration": False,
                },
                "test_label_flow": {
                    "test_dataset_constructed_after_all_checkpoints_frozen": True,
                    "used_for_training_or_threshold_calibration": False,
                    "used_for_candidate_selection_or_auto_k": False,
                    "used_for_final_metrics_and_oracle_diagnostics": True,
                    "evidence": "the registered bundle is constructed after checkpoint freezing; threshold fitting consumes only the disjoint known calibration loader; detector candidates and silhouette Auto-K are determined from scores/features, while labels are read for final metrics and diagnostic purity/K-error/oracle reporting",
                },
                "output": str(DISCOVERY_DIRS[arm]),
            }
    finally:
        train_module.build_bundle_from_args = original_builder

    ce = arm_results["g1_ce_only"]["summary"]
    kd = arm_results["g1_born_again_kd"]["summary"]
    numeric = (
        "auroc", "unknown_reject_rate", "cluster_candidate_purity",
        "cluster_candidate_unknown_recall", "cluster_unknown_only_acc",
        "cluster_unknown_only_nmi", "cluster_unknown_only_ari",
        "cluster_k_abs_error", "cluster_all_unknown_oracle_nmi",
    )
    deltas = {
        key: (None if ce.get(key) is None or kd.get(key) is None else float(kd[key] - ce[key]))
        for key in numeric
    }
    result = {
        "purpose": protocol["protocol"],
        "seed": SEED,
        "split_sha256": digest(SPLIT_PATH),
        "known_classes": candidate["known_classes"],
        "novel_classes": candidate["novel_classes"],
        "role_counts": manifest["counts"],
        "role_source_key_sha256": manifest["config_role_hashes"],
        "frozen_checkpoint_sha256": frozen_ckpt,
        "data_flow": {
            "selection_and_calibration_disjoint": True,
            "threshold_calibration_source": "1,500 post-selection known calibration rows from CIFAR-100 train split",
            "calibration_known_coverage_target": 0.95,
            "test_labels_used_for_training_or_calibration": False,
            "test_labels_used_for_candidate_or_auto_k_selection": False,
            "test_labels_used_only_for_final_metrics_and_oracle_diagnostics": True,
            "seed2201_test_metrics_used_for_method_selection": False,
        },
        "arms": arm_results,
        "delta_g1_kd_minus_g1_ce": deltas,
        "interpretation_limit": "One fresh semantic-hard split, on the project's reused CIFAR-100 test corpus. Report as an internal paired screen; do not tune on these results or claim broad GCD improvement without a new pre-registered replication.",
    }
    save_json_exclusive(REPORT_PATH, result)
    print(json.dumps({"result": str(REPORT_PATH), "delta_g1_kd_minus_g1_ce": deltas}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true", help="Validate inputs and roles without writing or training")
    group.add_argument("--run", action="store_true", help="Run the registered training and downstream GCD screen")
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(run_preflight(), indent=2, ensure_ascii=False), flush=True)
    else:
        run_experiment()


if __name__ == "__main__":
    main()
