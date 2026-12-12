import copy
import json

import pytest

from novel_discovery.stanford_dogs_recipe import build_paired_recipe_template, checkpoint_selection_record, validate_paired_recipe
from novel_discovery.stanford_dogs import STANFORD_DOGS_INPUT_PROTOCOL


def _arms():
    shared = {
        "manifest_sha256": "frozen-digest", "seed": 7, "backbone": "resnet18",
        "image_size": 224, "epochs": 20, "batch_size": 16,
        "student_init_seed": 9, "teacher_checkpoint": "teacher.pt",
        "checkpoint_selection": "known_acc", "pretrained": False,
        "cluster_k": "auto", "evaluation_access": "sealed",
        "input_protocol": dict(STANFORD_DOGS_INPUT_PROTOCOL),
    }
    return {
        "ce": {**shared, "alpha_kd": 0.0, "kd_mode": "off"},
        "standard_kd": {**shared, "alpha_kd": 1.0, "kd_mode": "standard"},
        "uncertainty_kd": {**shared, "alpha_kd": 1.0, "kd_mode": "uncertainty"},
    }


def test_paired_recipe_accepts_only_matched_sealed_auto_k_arms():
    validate_paired_recipe(_arms())


def test_checkpoint_ledger_contains_known_selection_only():
    record = checkpoint_selection_record(3, 0.75)
    assert record == {
        "epoch": 3,
        "checkpoint_selection": "known_acc",
        "known_selection_accuracy": 0.75,
        "final_evaluation_accessed": False,
    }
    with pytest.raises(ValueError, match="invalid"):
        checkpoint_selection_record(0, 1.1)


def test_sealed_ledger_binds_run_arm_recipe_and_selection():
    from novel_discovery.stanford_dogs_recipe import sealed_ledger_record
    arms = _arms()
    row = sealed_ledger_record("dogs-x", "ce", arms["ce"], checkpoint_selection_record(1, 0.6))
    assert row["arm"] == "ce" and row["final_evaluation_accessed"] is False


def test_template_requires_frozen_manifest_and_builds_matched_arms(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"status": "draft"}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-frozen"):
        build_paired_recipe_template(manifest, seed=9, teacher_checkpoint="teacher.pt")
    manifest.write_text(json.dumps({"status": "frozen; approved"}), encoding="utf-8")
    arms = build_paired_recipe_template(manifest, seed=9, teacher_checkpoint="teacher.pt")
    validate_paired_recipe(arms)
    assert arms["ce"]["alpha_kd"] == 0.0
    assert arms["uncertainty_kd"]["kd_mode"] == "uncertainty"


@pytest.mark.parametrize(
    ("arm", "key", "value", "message"),
    [
        ("ce", "pretrained", True, "from scratch"),
        ("standard_kd", "checkpoint_selection", "open_auroc", "known_acc"),
        ("uncertainty_kd", "cluster_k", "oracle", "Auto-K"),
        ("ce", "evaluation_access", "open", "sealed"),
        ("standard_kd", "seed", 8, "shared key"),
    ],
)
def test_paired_recipe_rejects_protocol_breaks(arm, key, value, message):
    arms = copy.deepcopy(_arms())
    arms[arm][key] = value
    with pytest.raises(ValueError, match=message):
        validate_paired_recipe(arms)


def test_result_ledger_is_create_once_and_sealed(tmp_path):
    from novel_discovery.stanford_dogs_recipe import checkpoint_selection_record, write_result_ledger
    ledger = tmp_path / "ledger.json"
    write_result_ledger(ledger, checkpoint_selection_record(2, 0.5))
    assert json.loads(ledger.read_text(encoding="utf-8"))["final_evaluation_accessed"] is False
    with pytest.raises(FileExistsError, match="overwrite"):
        write_result_ledger(ledger, checkpoint_selection_record(3, 0.6))
