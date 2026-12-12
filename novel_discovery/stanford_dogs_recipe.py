"""Validation for a sealed, paired Stanford Dogs experiment recipe."""

from __future__ import annotations

from typing import Any
import hashlib
import json
from pathlib import Path

from .stanford_dogs import STANFORD_DOGS_INPUT_PROTOCOL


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


ARMS = {"ce", "standard_kd", "uncertainty_kd"}
SHARED_KEYS = {
    "manifest_sha256", "seed", "backbone", "image_size", "epochs",
    "batch_size", "student_init_seed", "teacher_checkpoint",
    "checkpoint_selection", "pretrained", "cluster_k", "evaluation_access",
    "input_protocol",
}
ARM_KEYS = SHARED_KEYS | {"alpha_kd", "kd_mode"}


def validate_paired_recipe(arms: dict[str, dict[str, Any]]) -> None:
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
    if float(arms["uncertainty_kd"].get("alpha_kd", 0.0)) <= 0.0:
        raise ValueError("uncertainty_kd arm requires positive alpha_kd")
    if arms["uncertainty_kd"].get("kd_mode") != "uncertainty":
        raise ValueError("uncertainty_kd arm must use uncertainty KD")


def build_paired_recipe_template(manifest_path: str | Path, *, seed: int, teacher_checkpoint: str) -> dict[str, dict[str, Any]]:
    """Create matched arm configs only from a frozen manifest; never starts work."""
    manifest_path = Path(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not str(payload.get("status", "")).lower().startswith("frozen"):
        raise ValueError("cannot create a runnable recipe from a non-frozen manifest")
    shared = {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "seed": int(seed), "backbone": "resnet18", "image_size": 224,
        "epochs": 20, "batch_size": 16, "student_init_seed": int(seed),
        "teacher_checkpoint": str(teacher_checkpoint), "checkpoint_selection": "known_acc",
        "pretrained": False, "cluster_k": "auto", "evaluation_access": "sealed",
        "input_protocol": dict(STANFORD_DOGS_INPUT_PROTOCOL),
    }
    arms = {
        "ce": {**shared, "alpha_kd": 0.0, "kd_mode": "off"},
        "standard_kd": {**shared, "alpha_kd": 1.0, "kd_mode": "standard"},
        "uncertainty_kd": {**shared, "alpha_kd": 1.0, "kd_mode": "uncertainty"},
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
