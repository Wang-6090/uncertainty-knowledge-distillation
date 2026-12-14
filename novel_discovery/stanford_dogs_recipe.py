"""Validation for a sealed, paired Stanford Dogs experiment recipe."""

from __future__ import annotations

from typing import Any
import hashlib
import json
from pathlib import Path

from .stanford_dogs import STANFORD_DOGS_INPUT_PROTOCOL
from .stanford_dogs_protocol import validate_training_manifest


def write_result_ledger(path: str | Path, record: dict[str, Any]) -> None:
    """Create a result ledger once; never silently overwrite a run record."""
    path = Path(path)
    if path.exists():
        raise FileExistsError("refusing to overwrite an existing result ledger")
    if record.get("final_evaluation_accessed") is not False:
        raise ValueError("pre-evaluation ledger records must keep final evaluation sealed")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sealed_ledger_record(run_identity: str, arm: str, recipe: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    if arm not in ARMS or not run_identity:
        raise ValueError("run identity and arm are required")
    if recipe.get("manifest_sha256") is None:
        raise ValueError("recipe manifest digest is required")
    if selection.get("checkpoint_selection") != "known_acc":
        raise ValueError("ledger selection must be known_acc")
    return {"run_identity": run_identity, "arm": arm, "manifest_sha256": recipe["manifest_sha256"], "recipe_sha256": hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(), "selection": selection, "final_evaluation_accessed": False}


ARMS = {
    "ce",
    "standard_kd",
    "head_uncertainty_kd",
    "mc_epistemic_kd",
}
DISCOVERY_EVALUATION_RECIPE = {
    "score": "max_softmax",
    "threshold": "known_coverage",
    "target_known_coverage": 0.95,
    "threshold_fit_role": "calibration",
    "threshold_rule": "split_conformal_order_statistic",
    "threshold_alpha": 0.05,
    "threshold_ties": "include_equal_and_report_empirical_coverage",
    "candidate_mode": "detector_rejections",
    "candidate_purification": "none",
    "cluster_feature": "projection_pca",
    "cluster_pca_dim": 32,
    "cluster_normalize": False,
    "cluster_whiten": True,
    "cluster_method": "kmeans",
    "cluster_n_init": 10,
    "cluster_random_state": 42,
    "cluster_k": "auto",
    "cluster_selection": "silhouette",
    "cluster_k_min": 2,
    "cluster_k_max": 50,
    "final_evaluation_access": "sealed_until_checkpoints_frozen",
}
SHARED_KEYS = {
    "manifest_sha256", "seed", "backbone", "image_size", "epochs",
    "batch_size", "student_init_seed", "teacher_checkpoint",
    "checkpoint_selection", "pretrained", "cluster_k", "evaluation_access",
    "input_protocol", "temperature", "uncertainty_weight_mode",
    "teacher_target_temperature",
    "kd_logits_source", "kd_mc_samples", "optimizer", "learning_rate",
    "weight_decay", "encoder_lr_scale", "freeze_bn_stats",
    "student_objective", "teacher_recipe", "dropout", "proj_dim",
    "num_workers", "lr_schedule",
    "discovery_evaluation",
}
TREATMENT_KEYS = {"alpha_kd", "kd_mode", "kd_uncertainty_source"}
ARM_KEYS = SHARED_KEYS | TREATMENT_KEYS


def paired_recipe_diff_summary(arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return a compact, deterministic proof of shared settings/treatments."""
    validate_paired_recipe(arms)
    canonical_shared = {
        key: arms["ce"][key]
        for key in sorted(SHARED_KEYS)
    }
    digest = hashlib.sha256(
        json.dumps(canonical_shared, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "shared_config_sha256": digest,
        "varying_fields": sorted(TREATMENT_KEYS),
        "treatments": {
            name: {key: recipe[key] for key in sorted(TREATMENT_KEYS)}
            for name, recipe in arms.items()
        },
    }


def validate_paired_recipe(arms: dict[str, dict[str, Any]], *, expected_teacher_epochs: int | None = None) -> None:
    """Reject recipes that could leak labels or confound a KD arm comparison."""
    if set(arms) != ARMS:
        raise ValueError(f"recipe arms must be exactly {sorted(ARMS)}")
    reference = arms["ce"]
    for name, recipe in arms.items():
        unexpected = set(recipe) - ARM_KEYS
        if unexpected:
            raise ValueError(f"{name}: recipe contains unsupported fields {sorted(unexpected)!r}")
        if recipe.get("pretrained") is not False:
            raise ValueError(f"{name}: Stanford Dogs external validation must be from scratch")
        if recipe.get("checkpoint_selection") != "known_acc":
            raise ValueError(f"{name}: checkpoint selection must use known_acc only")
        if recipe.get("cluster_k") != "auto":
            raise ValueError(f"{name}: external evaluation must use Auto-K")
        if recipe.get("evaluation_access") != "sealed":
            raise ValueError(f"{name}: final evaluation access must remain sealed")
        if not recipe.get("manifest_sha256"):
            raise ValueError(f"{name}: frozen manifest digest is required")
        if recipe.get("input_protocol") != STANFORD_DOGS_INPUT_PROTOCOL:
            raise ValueError(f"{name}: input protocol must use the frozen full-frame policy")
        for key in SHARED_KEYS:
            if recipe.get(key) != reference.get(key):
                raise ValueError(f"{name}: paired arm differs on shared key {key!r}")
    if float(arms["ce"].get("alpha_kd", 0.0)) != 0.0:
        raise ValueError("ce arm must disable KD")
    if float(arms["standard_kd"].get("alpha_kd", 0.0)) <= 0.0:
        raise ValueError("standard_kd arm requires positive alpha_kd")
    if arms["standard_kd"].get("kd_mode") != "standard":
        raise ValueError("standard_kd arm must use standard KD")
    kd_alpha = float(arms["standard_kd"]["alpha_kd"])
    for name in ("head_uncertainty_kd", "mc_epistemic_kd"):
        if float(arms[name].get("alpha_kd", 0.0)) != kd_alpha:
            raise ValueError(f"{name}: KD coefficient must match standard_kd")
        if arms[name].get("kd_mode") != "uncertainty":
            raise ValueError(f"{name}: arm must use uncertainty KD")
    if arms["head_uncertainty_kd"].get("kd_uncertainty_source") != "head":
        raise ValueError("head_uncertainty_kd must use the learned teacher head")
    if arms["mc_epistemic_kd"].get("kd_uncertainty_source") != "mc_epistemic":
        raise ValueError("mc_epistemic_kd must use MC epistemic uncertainty")
    if any(recipe.get("kd_logits_source") != "deterministic" for recipe in arms.values()):
        raise ValueError("all arms must use the same deterministic teacher logits")
    if any(
        recipe.get("uncertainty_weight_mode") != "mean_normalized"
        for recipe in arms.values()
    ):
        raise ValueError("all arms must use mean-normalized uncertainty weights")
    if any(float(recipe.get("temperature", 0.0)) != 2.0 for recipe in arms.values()):
        raise ValueError("all arms must use KD temperature 2.0")
    teacher_temperatures = [float(recipe.get("teacher_target_temperature", 0.0)) for recipe in arms.values()]
    if any(not (value > 0.0 and value < float("inf")) for value in teacher_temperatures):
        raise ValueError("all arms must use a finite positive teacher target temperature")
    if any(int(recipe.get("kd_mc_samples", 0)) != 4 for recipe in arms.values()):
        raise ValueError("all arms must freeze the MC pass budget at 4")
    teacher_recipe = reference["teacher_recipe"]
    teacher_epochs = int(teacher_recipe.get("epochs", 0))
    if expected_teacher_epochs is not None and teacher_epochs != int(expected_teacher_epochs):
        raise ValueError("teacher recipe epoch budget differs from requested protocol")
    expected_teacher_recipe = {
        "fit_role": "teacher_fit",
        "backbone": "resnet34",
        "pretrained": False,
        "image_size": 224,
        "batch_size": 32,
        "epochs": teacher_epochs,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "dropout": 0.2,
        "proj_dim": 128,
        "lr_schedule": "none",
        "objective_profile": "known_ce_plus_confidence_uncertainty",
        "alpha_unc": 0.1,
        "uncertainty_target_mode": "confidence",
        "checkpoint_selection": "known_acc",
        "input_protocol": dict(STANFORD_DOGS_INPUT_PROTOCOL),
        "other_auxiliaries": "disabled",
    }
    if teacher_recipe != expected_teacher_recipe:
        raise ValueError("teacher recipe differs from the pre-registered known-only recipe")
    expected_student_objective = {
        "profile": "strict_known_ce_kd",
        "supervised_role": "student_known_labeled",
        "unlabeled_role": "unlabeled_train_pool",
        "alpha_unc": 0.0,
        "alpha_supcon": 0.0,
        "alpha_proto": 0.0,
        "discovery_pool_training": True,
        "unlabeled_role_use": "student_known_labeled_plus_unlabeled_train_pool",
        "hidden_pool_use": "unlabeled_two_view_representation_learning",
        "alpha_discovery": 0.1,
        "discovery_loss": "nt_xent",
        "discovery_temperature": 0.2,
        "joint_objectives": "disabled",
        "other_auxiliaries": "disabled",
    }
    if any(recipe.get("student_objective") != expected_student_objective for recipe in arms.values()):
        raise ValueError("student objective must keep all non-KD auxiliaries disabled")
    if any(
        recipe.get("discovery_evaluation") != DISCOVERY_EVALUATION_RECIPE
        for recipe in arms.values()
    ):
        raise ValueError("all arms must share the frozen K-free discovery evaluation recipe")
    if any(
        recipe.get(key) != expected
        for recipe in arms.values()
        for key, expected in {
            "backbone": "resnet18",
            "image_size": 224,
            "epochs": 20,
            "batch_size": 32,
            "student_init_seed": recipe.get("seed"),
            "pretrained": False,
            "optimizer": "AdamW",
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "encoder_lr_scale": 1.0,
            "freeze_bn_stats": False,
            "dropout": 0.2,
            "proj_dim": 128,
            "num_workers": 0,
            "lr_schedule": "none",
        }.items()
    ):
        raise ValueError("student recipe differs from the pre-registered known-only recipe")


def build_paired_recipe_template(
    manifest_path: str | Path,
    *,
    seed: int,
    teacher_checkpoint: str,
    teacher_epochs: int = 12,
    teacher_target_temperature: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Create a matched candidate recipe from a frozen manifest; never trains."""
    manifest_path = Path(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not str(payload.get("status", "")).lower().startswith("frozen"):
        raise ValueError("cannot create a runnable recipe from a non-frozen manifest")
    pilot_c = payload.get("protocol_id") == "dogs-four-arm-v1-pilot-c-tempcal"
    if pilot_c:
        validate_training_manifest(payload, require_teacher_temperature_fit=True)
    shared = {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "seed": int(seed), "backbone": "resnet18", "image_size": 224,
        "epochs": 20, "batch_size": 32, "student_init_seed": int(seed),
        "teacher_checkpoint": str(teacher_checkpoint), "checkpoint_selection": "known_acc",
        "pretrained": False, "cluster_k": "auto", "evaluation_access": "sealed",
        "input_protocol": dict(STANFORD_DOGS_INPUT_PROTOCOL),
        "temperature": 2.0,
        "teacher_target_temperature": float(teacher_target_temperature),
        "uncertainty_weight_mode": "mean_normalized",
        "kd_logits_source": "deterministic",
        "kd_mc_samples": 4,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "encoder_lr_scale": 1.0,
        "freeze_bn_stats": False,
        "dropout": 0.2,
        "proj_dim": 128,
        "num_workers": 0,
        "lr_schedule": "none",
        "student_objective": {
            "profile": "strict_known_ce_kd",
            "supervised_role": "student_known_labeled",
            "unlabeled_role": "unlabeled_train_pool",
            "alpha_unc": 0.0,
            "alpha_supcon": 0.0,
            "alpha_proto": 0.0,
            "discovery_pool_training": True,
            "unlabeled_role_use": "student_known_labeled_plus_unlabeled_train_pool",
            "hidden_pool_use": "unlabeled_two_view_representation_learning",
            "alpha_discovery": 0.1,
            "discovery_loss": "nt_xent",
            "discovery_temperature": 0.2,
            "joint_objectives": "disabled",
            "other_auxiliaries": "disabled",
        },
        "discovery_evaluation": dict(DISCOVERY_EVALUATION_RECIPE),
        "teacher_recipe": {
            "fit_role": "teacher_fit",
            "backbone": "resnet34",
            "pretrained": False,
            "image_size": 224,
            "batch_size": 32,
            "epochs": int(teacher_epochs),
            "optimizer": "AdamW",
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "dropout": 0.2,
            "proj_dim": 128,
            "lr_schedule": "none",
            "objective_profile": "known_ce_plus_confidence_uncertainty",
            "alpha_unc": 0.1,
            "uncertainty_target_mode": "confidence",
            "checkpoint_selection": "known_acc",
            "input_protocol": dict(STANFORD_DOGS_INPUT_PROTOCOL),
            "other_auxiliaries": "disabled",
        },
    }
    arms = {
        "ce": {
            **shared, "alpha_kd": 0.0, "kd_mode": "off",
            "kd_uncertainty_source": "head",
        },
        "standard_kd": {
            **shared, "alpha_kd": 1.0, "kd_mode": "standard",
            "kd_uncertainty_source": "head",
        },
        "head_uncertainty_kd": {
            **shared, "alpha_kd": 1.0, "kd_mode": "uncertainty",
            "kd_uncertainty_source": "head",
        },
        "mc_epistemic_kd": {
            **shared, "alpha_kd": 1.0, "kd_mode": "uncertainty",
            "kd_uncertainty_source": "mc_epistemic",
        },
    }
    validate_paired_recipe(arms)
    return arms


def checkpoint_selection_record(epoch: int, known_selection_accuracy: float) -> dict[str, Any]:
    """Create a ledger row that intentionally cannot contain sealed test metrics."""
    if int(epoch) < 0 or not 0.0 <= float(known_selection_accuracy) <= 1.0:
        raise ValueError("epoch and known selection accuracy are invalid")
    return {
        "epoch": int(epoch),
        "checkpoint_selection": "known_acc",
        "known_selection_accuracy": float(known_selection_accuracy),
        "final_evaluation_accessed": False,
    }
