import json
from pathlib import Path

import pytest

from novel_discovery.stanford_dogs_protocol import validate_training_manifest
from scripts.augment_stanford_dogs_temperature_role import augment_manifest
from scripts.freeze_stanford_dogs_manifest import _validate_pilot_c_augmentation
from novel_discovery.stanford_dogs_recipe import build_paired_recipe_template


def _small_draft(path: Path) -> Path:
    known = ["n00000001-a", "n00000002-b"]
    novel = [f"n{index:08d}-novel{index}" for index in range(3, 6)]
    rows = {name: [f"{name}/{name.split('-')[0]}_{i:04d}.jpg" for i in range(1, 9)]
            for name in known}
    train = [
        {"image": image, "known_target": target}
        for target, name in enumerate(known) for image in rows[name]
    ]
    selection = [{"image": f"{name}/{name.split('-')[0]}_s.jpg", "known_target": i}
                 for i, name in enumerate(known)]
    calibration = [{"image": f"{name}/{name.split('-')[0]}_c.jpg", "known_target": i}
                   for i, name in enumerate(known)]
    payload = {
        "status": "draft; no training authorized",
        "audit_seed": 91,
        "source_hashes": {"audit": "audit-digest"},
        "candidate_split": {
            "seed": 91, "known_count": len(known), "novel_count": len(novel),
            "known_classes": known, "novel_classes": novel,
            "class_partition_sha256": "split-digest",
        },
        "known_roles": {"records": {
            "train": train, "selection": selection, "calibration": calibration,
        }},
        "student_known_labeled": {"records": train[:8]},
        "unlabeled_train_pool": {"paths_only": True, "paths": [
            row["image"] for row in train[8:]
        ] + [f"{name}/{name.split('-')[0]}_0001.jpg" for name in novel]},
        "exact_content_safe_partition": {"safe_train_test_content_disjoint": True},
        "final_evaluation": {"paths_only": True, "paths": [
            f"{name}/{name.split('-')[0]}_test.jpg" for name in known + novel
        ]},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_augmentation_is_deterministic_disjoint_and_not_authorized(tmp_path):
    source = _small_draft(tmp_path / "source.json")
    out1, out2 = tmp_path / "aug1.json", tmp_path / "aug2.json"
    kwargs = {"rows_per_class": 2, "expected_known_classes": 2, "expected_novel_classes": 3}
    first = augment_manifest(source, out1, **kwargs)
    second = augment_manifest(source, out2, **kwargs)
    assert first["manifest_sha256"] == second["manifest_sha256"]
    assert first["teacher_temperature_fit_rows"] == 4
    assert first["teacher_fit_rows"] == 12
    assert first["student_calibration_rows"] == 2
    assert first["frozen"] is False
    assert first["training_authorized"] is False
    payload = json.loads(out1.read_text(encoding="utf-8"))
    validate_training_manifest(payload, require_teacher_temperature_fit=True)
    source_payload = json.loads(source.read_text(encoding="utf-8"))
    audit = {
        "source_hashes": source_payload["source_hashes"],
        "candidate_split": source_payload["candidate_split"],
        "known_role_records": source_payload["known_roles"]["records"],
        "safe_train_paths": source_payload["unlabeled_train_pool"]["paths"] + [
            row["image"] for row in source_payload["known_roles"]["records"]["train"]
        ],
        "safe_test_paths": source_payload["final_evaluation"]["paths"],
    }
    _validate_pilot_c_augmentation(payload, audit)
    assert payload["known_roles"]["records"]["calibration"] == json.loads(
        source.read_text(encoding="utf-8")
    )["known_roles"]["records"]["calibration"]


def test_freeze_audit_binding_rejects_role_tampering(tmp_path):
    source = _small_draft(tmp_path / "source.json")
    output = tmp_path / "augmented.json"
    augment_manifest(source, output, rows_per_class=2,
                     expected_known_classes=2, expected_novel_classes=3)
    payload = json.loads(output.read_text(encoding="utf-8"))
    source_payload = json.loads(source.read_text(encoding="utf-8"))
    audit = {
        "source_hashes": source_payload["source_hashes"],
        "candidate_split": source_payload["candidate_split"],
        "known_role_records": source_payload["known_roles"]["records"],
        "safe_train_paths": source_payload["unlabeled_train_pool"]["paths"] + [
            row["image"] for row in source_payload["known_roles"]["records"]["train"]
        ],
        "safe_test_paths": source_payload["final_evaluation"]["paths"],
    }
    payload["student_known_labeled"]["records"][0]["known_target"] = 999
    with pytest.raises(ValueError, match="student-labeled role"):
        _validate_pilot_c_augmentation(payload, audit)


def test_augmentation_refuses_frozen_or_overwrite(tmp_path):
    source = _small_draft(tmp_path / "source.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["status"] = "frozen"
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unfrozen draft"):
        augment_manifest(source, tmp_path / "out.json", rows_per_class=2,
                         expected_known_classes=2, expected_novel_classes=3)

    source = _small_draft(tmp_path / "source2.json")
    output = tmp_path / "existing.json"
    output.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        augment_manifest(source, output, rows_per_class=2,
                         expected_known_classes=2, expected_novel_classes=3)


def test_pilot_c_recipe_requires_temperature_role_and_freezes_shared_temperature(tmp_path):
    source = _small_draft(tmp_path / "source.json")
    augmented = tmp_path / "augmented.json"
    augment_manifest(source, augmented, rows_per_class=2,
                     expected_known_classes=2, expected_novel_classes=3)
    payload = json.loads(augmented.read_text(encoding="utf-8"))
    payload["status"] = "frozen; synthetic test only"
    augmented.write_text(json.dumps(payload), encoding="utf-8")
    arms = build_paired_recipe_template(
        augmented, seed=91, teacher_checkpoint="teacher.pt",
        teacher_target_temperature=3.25,
    )
    assert {arm["teacher_target_temperature"] for arm in arms.values()} == {3.25}

    payload["known_roles"]["records"].pop("teacher_temperature_fit")
    augmented.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="missing teacher_temperature_fit"):
        build_paired_recipe_template(augmented, seed=91, teacher_checkpoint="teacher.pt")


def test_augmentation_rejects_wrong_known_targets(tmp_path):
    source = _small_draft(tmp_path / "source.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["known_roles"]["records"]["train"][0]["known_target"] = 99
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="known-class map"):
        augment_manifest(source, tmp_path / "out.json", rows_per_class=2,
                         expected_known_classes=2, expected_novel_classes=3)
