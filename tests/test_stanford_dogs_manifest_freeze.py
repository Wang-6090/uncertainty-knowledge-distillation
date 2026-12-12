import json

import pytest

from scripts.freeze_stanford_dogs_manifest import (
    freeze_manifest,
    sha256_file,
)
from novel_discovery.stanford_dogs_fingerprint import (
    dataset_fingerprint,
    verify_dataset_fingerprint,
)


def _draft():
    return {
        "status": "draft; no training authorized",
        "candidate_split": {"status": "draft", "known_classes": ["a"], "novel_classes": ["b"]},
        "exact_content_safe_partition": {"safe_train_test_content_disjoint": True},
        "source_hashes": {
            "train_list_mat_sha256": "1" * 64,
            "test_list_mat_sha256": "2" * 64,
            "audit_script_sha256": "3" * 64,
            "image_content_inventory_sha256": "7" * 64,
        },
        "known_roles": {"records": {
            "train": [{"image": "a/1.jpg"}],
            "selection": [{"image": "a/2.jpg"}],
            "calibration": [{"image": "a/3.jpg"}],
        }},
        "student_known_labeled": {"records": [{"image": "a/1.jpg"}]},
        "unlabeled_train_pool": {"paths_only": True, "paths": ["a/4.jpg", "b/1.jpg"]},
        "final_evaluation": {"paths_only": True, "paths": ["a/test.jpg", "b/test.jpg"]},
    }


def _audit():
    return {
        "official_train_test_disjoint_and_cover_all": True,
        "image_files_present_and_readable": True,
        "annotation_files_present": True,
        "role_validation": {"roles_disjoint": True, "pool_complete": True},
        "source_hashes": {
            "train_list_mat_sha256": "1" * 64,
            "test_list_mat_sha256": "2" * 64,
            "audit_script_sha256": "3" * 64,
            "image_content_inventory_sha256": "7" * 64,
        },
        "safe_path_hashes": {"train": "4" * 64, "test": "5" * 64},
        "image_count": 8,
        "official_train_count": 6,
        "official_test_count": 2,
        "candidate_split": {
            "seed": 17, "known_count": 1, "novel_count": 1,
            "known_classes": ["a"], "novel_classes": ["b"],
            "class_partition_sha256": "6" * 64,
        },
        "known_role_records": {
            "train": [{"image": "a/1.jpg"}],
            "selection": [{"image": "a/2.jpg"}],
            "calibration": [{"image": "a/3.jpg"}],
        },
        "student_known_labeled_records": [{"image": "a/1.jpg"}],
        "hidden_unlabeled_train_paths": ["a/4.jpg", "b/1.jpg"],
        "safe_test_paths": ["a/test.jpg", "b/test.jpg"],
    }


def _write_json(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _valid_draft():
    draft = _draft()
    draft["candidate_split"].update({
        "seed": 17, "known_count": 1, "novel_count": 1,
        "class_partition_sha256": "6" * 64,
    })
    return draft


def _approval(audit_path, draft_path):
    return {
        "approved_by": "responsible-person",
        "approval_date": "2026-12-12",
        "data_use_basis": "human-confirmed project use basis",
        "data_use_confirmed": True,
        "protocol_id": "dogs-four-arm-v1",
        "protocol_approved": True,
        "teacher_gate_policy_approved": True,
        "draft_manifest_sha256": sha256_file(draft_path),
        "source_data_sha256": dataset_fingerprint(_audit()),
        "source_audit_sha256": sha256_file(audit_path),
    }


def test_freeze_requires_explicit_human_approvals_and_preserves_draft(tmp_path):
    draft = _draft()
    draft["candidate_split"].update({"seed": 17, "known_count": 1, "novel_count": 1,
                                    "class_partition_sha256": "6" * 64})
    draft_path = _write_json(tmp_path / "draft.json", draft)
    audit_path = _write_json(tmp_path / "audit.json", _audit())
    approval_path = _write_json(tmp_path / "approval.json", _approval(audit_path, draft_path))
    output_path = tmp_path / "frozen.json"

    result = freeze_manifest(draft_path, audit_path, approval_path, output_path)
    frozen = json.loads(output_path.read_text(encoding="utf-8"))
    assert frozen["status"].startswith("frozen")
    assert frozen["candidate_split"]["status"].startswith("frozen")
    assert frozen["freeze_record"]["approval"]["approved_by"] == "responsible-person"
    assert result["training_started"] is False
    assert json.loads(draft_path.read_text(encoding="utf-8"))["status"].startswith("draft")
    with pytest.raises(FileExistsError):
        freeze_manifest(draft_path, audit_path, approval_path, output_path)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("approval", "data_use_confirmed", False, "data_use_confirmed"),
        ("approval", "protocol_approved", False, "protocol_approved"),
        ("approval", "teacher_gate_policy_approved", False, "teacher_gate_policy_approved"),
        ("audit", "image_files_present_and_readable", False, "image/annotation integrity"),
    ],
)
def test_freeze_rejects_missing_approval_or_failed_audit(tmp_path, section, key, value, message):
    draft_path = _write_json(tmp_path / "draft.json", _valid_draft())
    audit = _audit()
    audit_path = _write_json(tmp_path / "audit.json", audit)
    approval = _approval(audit_path, draft_path)
    if section == "approval":
        approval[key] = value
    else:
        audit[key] = value
        audit_path = _write_json(tmp_path / "audit.json", audit)
        approval = _approval(audit_path, draft_path)
    approval_path = _write_json(tmp_path / "approval.json", approval)
    with pytest.raises(ValueError, match=message):
        freeze_manifest(draft_path, audit_path, approval_path, tmp_path / "frozen.json")


def test_freeze_rejects_audit_or_dataset_fingerprint_mismatch(tmp_path):
    draft_path = _write_json(tmp_path / "draft.json", _valid_draft())
    audit = _audit()
    audit_path = _write_json(tmp_path / "audit.json", audit)
    approval = _approval(audit_path, draft_path)
    approval["source_data_sha256"] = "0" * 64
    approval_path = _write_json(tmp_path / "approval.json", approval)
    with pytest.raises(ValueError, match="data fingerprint"):
        freeze_manifest(draft_path, audit_path, approval_path, tmp_path / "frozen.json")

    approval["source_data_sha256"] = dataset_fingerprint(audit)
    approval["source_audit_sha256"] = "0" * 64
    _write_json(approval_path, approval)
    with pytest.raises(ValueError, match="audit digest"):
        freeze_manifest(draft_path, audit_path, approval_path, tmp_path / "frozen-2.json")


def test_freeze_approval_is_bound_to_the_exact_draft_manifest(tmp_path):
    draft = _valid_draft()
    draft_path = _write_json(tmp_path / "draft.json", draft)
    audit_path = _write_json(tmp_path / "audit.json", _audit())
    approval_path = _write_json(tmp_path / "approval.json", _approval(audit_path, draft_path))
    draft["candidate_split"]["known_classes"] = ["other"]
    _write_json(draft_path, draft)
    with pytest.raises(ValueError, match="draft class split"):
        freeze_manifest(draft_path, audit_path, approval_path, tmp_path / "frozen.json")


def test_dataset_identity_is_cross_machine_stable_and_content_sensitive(tmp_path):
    draft = _valid_draft()
    draft_path = _write_json(tmp_path / "draft.json", draft)
    audit = _audit()
    audit_path = _write_json(tmp_path / "audit.json", audit)
    approval_path = _write_json(tmp_path / "approval.json", _approval(audit_path, draft_path))
    frozen_path = tmp_path / "frozen.json"
    freeze_manifest(draft_path, audit_path, approval_path, frozen_path)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))

    other_machine_audit = {**audit, "data_root": "different machine path"}
    assert verify_dataset_fingerprint(frozen, other_machine_audit) == dataset_fingerprint(audit)
    changed_data = json.loads(json.dumps(audit))
    changed_data["source_hashes"]["image_content_inventory_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="does not match"):
        verify_dataset_fingerprint(frozen, changed_data)
