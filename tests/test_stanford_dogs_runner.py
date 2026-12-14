import json
from pathlib import Path
import pytest
import torch
from scipy.io import savemat
from scripts.run_stanford_dogs_sealed import dry_run
from scripts.train_stanford_dogs import (
    RepeatToLength,
    _known_metrics,
    _require_finite_scalars,
    _runtime_metadata,
    _validate_worker_count,
    teacher_quality_gate,
    validate_teacher_checkpoint,
)
from novel_discovery.stanford_dogs_recipe import (
    DISCOVERY_EVALUATION_RECIPE,
    build_paired_recipe_template,
    paired_recipe_diff_summary,
)
from novel_discovery.stanford_dogs import STANFORD_DOGS_INPUT_PROTOCOL


def _sealed_report():
    arms = {
        name: {
            "manifest_sha256": "a" * 64, "seed": 1, "backbone": "resnet18", "image_size": 224,
            "epochs": 20, "batch_size": 32, "student_init_seed": 1,
            "teacher_checkpoint": "teacher.pt", "checkpoint_selection": "known_acc",
            "pretrained": False, "cluster_k": "auto", "evaluation_access": "sealed",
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
            "alpha_kd": alpha, "kd_mode": mode,
            "kd_uncertainty_source": source,
        }
        for name, alpha, mode, source in (
            ("ce", 0.0, "off", "head"),
            ("standard_kd", 1.0, "standard", "head"),
            ("head_uncertainty_kd", 1.0, "uncertainty", "head"),
            ("mc_epistemic_kd", 1.0, "uncertainty", "mc_epistemic"),
        )
    }
    return {
        "mode": "dry_run", "training_started": False, "run_identity": "dogs-a-b",
        "arms": arms,
        "comparison": paired_recipe_diff_summary(arms),
        "readiness": {
            "manifest_sha256": "a" * 64, "known_classes": 1, "teacher_fit_rows": 2,
            "selection_rows": 1, "calibration_rows": 1, "student_labeled_rows": 1,
            "student_hidden_rows": 1, "hidden_view_has_targets": False,
            "hidden_view_has_labels": False, "read_only_preflight": True,
            "training_started": False,
        },
    }


def _make_frozen_runner_fixture(root: Path) -> Path:
    classes = [f"n0000000{index}-breed{index}" for index in range(120)]
    image_root = root / "images" / "Images"
    for name in classes:
        (image_root / name).mkdir(parents=True)
    rows = []
    for name, count in ((classes[0], 5), (classes[1], 1)):
        for index in range(1, count + 1):
            filename = f"{name.split('-', 1)[0]}_{index:04d}.jpg"
            (image_root / name / filename).write_bytes(b"fixture")
            rows.append(f"{name}/{filename}")
    list_root = root / "lists"
    list_root.mkdir()
    savemat(list_root / "train_list.mat", {"file_list": rows})
    savemat(list_root / "test_list.mat", {"file_list": rows})
    known = classes[0]
    payload = {
        "status": "frozen; synthetic runner test",
        "candidate_split": {"known_classes": [known]},
        "known_roles": {"records": {
            "train": [{"image": rows[0]}, {"image": rows[1]}, {"image": rows[2]}],
            "selection": [{"image": rows[3]}],
            "calibration": [{"image": rows[4]}],
        }},
        "student_known_labeled": {"records": [{"image": rows[0]}]},
        "unlabeled_train_pool": {"paths_only": True, "paths": [rows[1], rows[2]]},
    }
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest


def test_dry_run_requires_frozen_manifest(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"status": "draft"}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-frozen"):
        dry_run(tmp_path, manifest, tmp_path / "output", 1, "teacher.pt")


def test_dry_run_rejects_output_path_not_bound_to_recipe(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"status": "frozen; test", "candidate_split": {"known_classes": ["x"]}, "known_roles": {"records": {"train": [{"image": "x/a.jpg"}], "selection": [{"image": "x/b.jpg"}], "calibration": [{"image": "x/c.jpg"}]}}, "student_known_labeled": {"records": [{"image": "x/a.jpg"}]}, "unlabeled_train_pool": {"paths": ["x/d.jpg"]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="run identity"):
        dry_run(tmp_path, manifest, tmp_path / "wrong", 1, "teacher.pt")


def test_dry_run_report_refuses_training_marked_payload(tmp_path):
    from scripts.run_stanford_dogs_sealed import write_dry_run_report
    with pytest.raises(ValueError, match="dry-run"):
        write_dry_run_report({"mode": "train", "training_started": True}, tmp_path / "report")


def test_dry_run_report_rejects_unsealed_metadata_and_writes_valid_report(tmp_path):
    from scripts.run_stanford_dogs_sealed import write_dry_run_report
    report = _sealed_report()
    report["readiness"]["novel_classes"] = 48
    with pytest.raises(ValueError, match="unsupported fields"):
        write_dry_run_report(report, tmp_path / "rejected")
    path = write_dry_run_report(_sealed_report(), tmp_path / "accepted")
    assert json.loads(path.read_text(encoding="utf-8"))["run_identity"] == "dogs-a-b"


def test_dry_run_report_rejects_a_tampered_arm_difference_summary(tmp_path):
    from scripts.run_stanford_dogs_sealed import write_dry_run_report
    report = _sealed_report()
    report["comparison"]["varying_fields"] = ["kd_uncertainty_source"]
    with pytest.raises(ValueError, match="does not match"):
        write_dry_run_report(report, tmp_path / "tampered")


def test_repeat_to_length_exposes_full_two_view_epoch_with_stable_known_targets():
    source = [("a", 0), ("b", 1), ("c", 2)]
    repeated = RepeatToLength(source, 8)
    assert len(repeated) == 8
    assert [repeated[index] for index in range(8)] == [
        source[index % len(source)] for index in range(8)
    ]


def test_teacher_sanity_gate_checks_only_above_uniform_accuracy_and_nll():
    passing = {
        "known_acc": 0.25, "known_nll": 3.0,
        "selection_classes_covered": 12,
    }
    assert teacher_quality_gate(passing, 72)["passed"] is True
    assert teacher_quality_gate(
        {**passing, "known_acc": 0.01}, 72
    )["passed"] is False
    assert teacher_quality_gate(
        {**passing, "known_nll": 5.0}, 72
    )["passed"] is False
    # Class coverage is still reported as a diagnostic, but is not a hard gate
    # on a small selection set.
    assert teacher_quality_gate(
        {**passing, "selection_classes_covered": 0}, 72
    )["passed"] is True


def test_teacher_sanity_gate_has_no_arbitrary_twenty_percent_cutoff():
    metrics = {
        "known_acc": 0.02,
        "known_nll": 3.0,
        "selection_classes_covered": 0,
    }
    result = teacher_quality_gate(metrics, 72)
    assert result["selection_accuracy_above_uniform"] is True
    assert result["passed"] is True


def test_nonfinite_training_stats_and_selection_logits_fail_closed():
    with pytest.raises(FloatingPointError, match="non-finite"):
        _require_finite_scalars("train", {"loss": float("nan")})

    class NonfiniteModel(torch.nn.Module):
        def forward(self, images):
            return {"logits": images}

    logits = torch.tensor([[float("inf"), 0.0]])
    labels = torch.tensor([0])
    loader = [(logits, labels, labels, torch.ones_like(labels), torch.arange(1))]
    with pytest.raises(FloatingPointError, match="selection logits"):
        _known_metrics(NonfiniteModel(), loader, torch.device("cpu"), 2)


def test_runtime_record_captures_code_and_compute_provenance():
    metadata = _runtime_metadata(torch.device("cpu"))
    assert metadata["git_commit"]
    assert "git_worktree_dirty" in metadata
    assert metadata["torch_version"]
    assert metadata["device"] == "cpu"


def test_runtime_worker_override_cannot_drift_from_recipe():
    _validate_worker_count(0, {"num_workers": 0})
    with pytest.raises(ValueError, match="differs from frozen recipe"):
        _validate_worker_count(2, {"num_workers": 0})


def test_known_metrics_reports_selection_only_ece_and_class_coverage():
    class FixedModel(torch.nn.Module):
        def forward(self, images):
            return {"logits": images}

    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    labels = torch.tensor([0, 0])
    loader = [(logits, labels, labels, torch.ones_like(labels), torch.arange(2))]
    metrics = _known_metrics(FixedModel(), loader, torch.device("cpu"), 2)
    assert metrics["known_ece_15"] > 0.0
    assert metrics["selection_classes_covered"] == 1
    assert metrics["known_rows"] == 2


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("manifest_sha256", "bad", "manifest digest"),
        ("seed", 9, "seed"),
        ("teacher_gate", {"passed": False}, "quality gate"),
        ("known_classes", ["wrong"], "known classes"),
    ],
)
def test_student_rejects_mismatched_or_failed_teacher(field, value, message):
    checkpoint = {
        "manifest_sha256": "a" * 64,
        "seed": 7,
        "teacher_gate": {"passed": True},
        "known_classes": ["breed-a", "breed-b"],
    }
    checkpoint[field] = value
    with pytest.raises(ValueError, match=message):
        validate_teacher_checkpoint(
            checkpoint,
            manifest_sha256="a" * 64,
            seed=7,
            known_classes=["breed-a", "breed-b"],
        )


def test_pilot_c_student_requires_same_passed_gate_temperature_and_protocol():
    checkpoint = {
        "manifest_sha256": "a" * 64,
        "seed": 7,
        "teacher_gate": {"passed": True},
        "temperature_gate": {"gate_passed": True, "final_temperature_fit": {"temperature": 3.0}},
        "teacher_target_temperature": 3.0,
        "protocol_id": "dogs-four-arm-v1-pilot-c-tempcal",
        "known_classes": ["breed-a", "breed-b"],
    }
    validate_teacher_checkpoint(
        checkpoint,
        manifest_sha256="a" * 64,
        seed=7,
        known_classes=["breed-a", "breed-b"],
        protocol_id="dogs-four-arm-v1-pilot-c-tempcal",
    )
    checkpoint["teacher_target_temperature"] = 2.0
    with pytest.raises(ValueError, match="differs from its OOF gate"):
        validate_teacher_checkpoint(
            checkpoint,
            manifest_sha256="a" * 64,
            seed=7,
            known_classes=["breed-a", "breed-b"],
            protocol_id="dogs-four-arm-v1-pilot-c-tempcal",
        )


def test_successful_dry_run_exposes_only_training_side_metadata(tmp_path):
    manifest = _make_frozen_runner_fixture(tmp_path)
    arms = build_paired_recipe_template(manifest, seed=7, teacher_checkpoint="teacher.pt")
    recipe_digest = __import__("hashlib").sha256(
        json.dumps(arms, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    run_identity = f"dogs-{arms['ce']['manifest_sha256'][:12]}-{recipe_digest[:12]}"
    report = dry_run(tmp_path, manifest, tmp_path / run_identity, 7, "teacher.pt")
    assert report["training_started"] is False
    assert set(report["readiness"]) == {
        "manifest_sha256", "known_classes", "teacher_fit_rows", "selection_rows",
        "calibration_rows", "teacher_temperature_fit_rows", "student_labeled_rows", "student_hidden_rows",
        "hidden_view_has_targets", "hidden_view_has_labels", "read_only_preflight",
        "training_started",
    }
    assert "novel_classes" not in report
    assert "final_evaluation" not in report
    assert report["comparison"]["varying_fields"] == [
        "alpha_kd", "kd_mode", "kd_uncertainty_source"
    ]
    assert set(report["comparison"]["treatments"]) == {
        "ce", "standard_kd", "head_uncertainty_kd", "mc_epistemic_kd"
    }
