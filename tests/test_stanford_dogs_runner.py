import json
from pathlib import Path
import pytest
from scipy.io import savemat
from scripts.run_stanford_dogs_sealed import dry_run
from novel_discovery.stanford_dogs_recipe import build_paired_recipe_template
from novel_discovery.stanford_dogs import STANFORD_DOGS_INPUT_PROTOCOL


def _sealed_report():
    arms = {
        name: {
            "manifest_sha256": "a" * 64, "seed": 1, "backbone": "resnet18", "image_size": 224,
            "epochs": 20, "batch_size": 16, "student_init_seed": 1,
            "teacher_checkpoint": "teacher.pt", "checkpoint_selection": "known_acc",
            "pretrained": False, "cluster_k": "auto", "evaluation_access": "sealed",
            "input_protocol": dict(STANFORD_DOGS_INPUT_PROTOCOL),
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
        "calibration_rows", "student_labeled_rows", "student_hidden_rows",
        "hidden_view_has_targets", "hidden_view_has_labels", "read_only_preflight",
        "training_started",
    }
    assert "novel_classes" not in report
    assert "final_evaluation" not in report
