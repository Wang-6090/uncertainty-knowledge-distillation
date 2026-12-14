import copy
import json

import pytest

from novel_discovery.stanford_dogs_recipe import DISCOVERY_EVALUATION_RECIPE, build_paired_recipe_template, checkpoint_selection_record, validate_paired_recipe
from novel_discovery.stanford_dogs import STANFORD_DOGS_INPUT_PROTOCOL


def _arms():
    shared = {
        "manifest_sha256": "frozen-digest", "seed": 7, "backbone": "resnet18",
        "image_size": 224, "epochs": 20, "batch_size": 32,
        "student_init_seed": 7, "teacher_checkpoint": "teacher.pt",
        "checkpoint_selection": "known_acc", "pretrained": False,
        "cluster_k": "auto", "evaluation_access": "sealed",
        "input_protocol": dict(STANFORD_DOGS_INPUT_PROTOCOL),
        "temperature": 2.0, "uncertainty_weight_mode": "mean_normalized",
        "teacher_target_temperature": 1.0,
        "kd_logits_source": "deterministic", "kd_mc_samples": 4,
        "optimizer": "AdamW", "learning_rate": 1e-3, "weight_decay": 1e-4,
        "encoder_lr_scale": 1.0, "freeze_bn_stats": False,
        "dropout": 0.2, "proj_dim": 128, "num_workers": 0,
        "lr_schedule": "none",
        "discovery_evaluation": dict(DISCOVERY_EVALUATION_RECIPE),
        "student_objective": {
            "profile": "strict_known_ce_kd", "alpha_unc": 0.0,
            "supervised_role": "student_known_labeled",
            "unlabeled_role": "unlabeled_train_pool",
            "alpha_supcon": 0.0, "alpha_proto": 0.0,
            "discovery_pool_training": True,
            "unlabeled_role_use": "student_known_labeled_plus_unlabeled_train_pool",
            "hidden_pool_use": "unlabeled_two_view_representation_learning",
            "alpha_discovery": 0.1, "discovery_loss": "nt_xent",
            "discovery_temperature": 0.2, "joint_objectives": "disabled",
            "other_auxiliaries": "disabled",
        },
        "teacher_recipe": {
            "fit_role": "teacher_fit", "backbone": "resnet34",
            "pretrained": False, "image_size": 224,
            "batch_size": 32, "epochs": 12, "optimizer": "AdamW",
            "learning_rate": 1e-3, "weight_decay": 1e-4, "alpha_unc": 0.1,
            "dropout": 0.2, "proj_dim": 128, "lr_schedule": "none",
            "objective_profile": "known_ce_plus_confidence_uncertainty",
            "uncertainty_target_mode": "confidence",
            "checkpoint_selection": "known_acc",
            "input_protocol": dict(STANFORD_DOGS_INPUT_PROTOCOL),
            "other_auxiliaries": "disabled",
        },
    }
    return {
        "ce": {**shared, "alpha_kd": 0.0, "kd_mode": "off", "kd_uncertainty_source": "head"},
        "standard_kd": {**shared, "alpha_kd": 1.0, "kd_mode": "standard", "kd_uncertainty_source": "head"},
        "head_uncertainty_kd": {**shared, "alpha_kd": 1.0, "kd_mode": "uncertainty", "kd_uncertainty_source": "head"},
        "mc_epistemic_kd": {**shared, "alpha_kd": 1.0, "kd_mode": "uncertainty", "kd_uncertainty_source": "mc_epistemic"},
    }


def test_paired_recipe_accepts_only_matched_sealed_auto_k_arms():
    arms = _arms()
    validate_paired_recipe(arms)


def test_pilot_b_teacher_budget_is_explicitly_bound_to_all_arms():
    arms = _arms()
    for arm in arms.values():
        arm["teacher_recipe"]["epochs"] = 30
    validate_paired_recipe(arms, expected_teacher_epochs=30)
    assert {arm["teacher_recipe"]["epochs"] for arm in arms.values()} == {30}
    assert set(arms) == {
        "ce", "standard_kd", "head_uncertainty_kd", "mc_epistemic_kd"
    }
    assert all(arm["kd_logits_source"] == "deterministic" for arm in arms.values())
    assert arms["head_uncertainty_kd"]["kd_uncertainty_source"] == "head"
    assert arms["mc_epistemic_kd"]["kd_uncertainty_source"] == "mc_epistemic"


def test_uncertainty_recipe_only_changes_registered_treatments():
    arms = _arms()
    arms["mc_epistemic_kd"]["batch_size"] += 1
    with pytest.raises(ValueError, match="shared key"):
        validate_paired_recipe(arms)

    arms = _arms()
    arms["mc_epistemic_kd"]["alpha_kd"] = 0.5
    with pytest.raises(ValueError, match="coefficient"):
        validate_paired_recipe(arms)

    arms = _arms()
    arms["mc_epistemic_kd"]["kd_uncertainty_source"] = "mc_predictive_entropy"
    with pytest.raises(ValueError, match="MC epistemic"):
        validate_paired_recipe(arms)


def test_auto_k_evaluation_settings_are_frozen_and_shared():
    arms = _arms()
    arms["mc_epistemic_kd"]["discovery_evaluation"]["cluster_k_max"] = 48
    with pytest.raises(ValueError, match="frozen K-free"):
        validate_paired_recipe(arms)
    arms = _arms()
    arms["ce"]["discovery_evaluation"]["cluster_k"] = 48
    with pytest.raises(ValueError, match="frozen K-free"):
        validate_paired_recipe(arms)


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
    assert arms["head_uncertainty_kd"]["kd_mode"] == "uncertainty"
    assert arms["mc_epistemic_kd"]["kd_uncertainty_source"] == "mc_epistemic"


@pytest.mark.parametrize(
    ("arm", "key", "value", "message"),
    [
        ("ce", "pretrained", True, "from scratch"),
        ("standard_kd", "checkpoint_selection", "open_auroc", "known_acc"),
        ("mc_epistemic_kd", "cluster_k", "oracle", "Auto-K"),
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
