import json
import pytest
from scripts.run_stanford_dogs_sealed import dry_run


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
