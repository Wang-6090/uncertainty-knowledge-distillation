import json
import pytest
from scripts.run_stanford_dogs_sealed import dry_run


def _sealed_report():
    arms = {
        name: {
            "manifest_sha256": "a" * 64, "seed": 1, "backbone": "resnet18", "image_size": 224,
            "epochs": 20, "batch_size": 16, "student_init_seed": 1,
            "teacher_checkpoint": "teacher.pt", "checkpoint_selection": "known_acc",
            "pretrained": False, "cluster_k": "auto", "evaluation_access": "sealed",
            "alpha_kd": alpha, "kd_mode": mode,
        }
        for name, alpha, mode in (("ce", 0.0, "off"), ("standard_kd", 1.0, "standard"), ("uncertainty_kd", 1.0, "uncertainty"))
    }
    return {
        "mode": "dry_run", "training_started": False, "run_identity": "dogs-a-b",
        "arms": arms,
        "readiness": {
            "manifest_sha256": "a" * 64, "known_classes": 1, "teacher_fit_rows": 2,
            "selection_rows": 1, "calibration_rows": 1, "student_labeled_rows": 1,
            "student_hidden_rows": 1, "hidden_view_has_targets": False,
            "hidden_view_has_labels": False, "read_only_preflight": True,
            "training_started": False,
        },
    }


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
