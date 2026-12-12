"""Freeze an audited Stanford Dogs draft manifest with explicit approvals.

This command does not establish data rights or approve an experiment. It only
records human-provided approvals and seals an unchanged draft manifest after
structural and audit-digest checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.stanford_dogs_protocol import validate_training_manifest


REQUIRED_APPROVAL_FIELDS = {
    "approved_by",
    "approval_date",
    "data_use_basis",
    "data_use_confirmed",
    "protocol_id",
    "protocol_approved",
    "teacher_gate_policy_approved",
    "draft_manifest_sha256",
    "source_data_sha256",
    "source_audit_sha256",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def dataset_fingerprint(audit: dict) -> str:
    payload = {
        "source_hashes": audit.get("source_hashes", {}),
        "safe_path_hashes": audit.get("safe_path_hashes", {}),
        "image_count": audit.get("image_count"),
        "official_train_count": audit.get("official_train_count"),
        "official_test_count": audit.get("official_test_count"),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(serialized).hexdigest().upper()


def freeze_manifest(draft_path: Path, audit_path: Path, approval_path: Path,
                    output_path: Path) -> dict:
    """Write a new frozen artifact; never edits or overwrites the draft."""
    draft_path, audit_path, approval_path, output_path = map(
        Path, (draft_path, audit_path, approval_path, output_path)
    )
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite frozen manifest {output_path}")
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if not str(draft.get("status", "")).lower().startswith("draft"):
        raise ValueError("input manifest must be explicitly marked draft")
    if not audit.get("official_train_test_disjoint_and_cover_all"):
        raise ValueError("dataset audit did not verify official split coverage")
    if not audit.get("image_files_present_and_readable") or not audit.get("annotation_files_present"):
        raise ValueError("dataset audit did not pass image/annotation integrity")
    role_checks = audit.get("role_validation", {})
    if not role_checks or not all(value is True for value in role_checks.values()):
        raise ValueError("dataset audit role-isolation checks did not all pass")
    required_hashes = draft.get("source_hashes", {})
    for key in ("train_list_mat_sha256", "test_list_mat_sha256", "audit_script_sha256"):
        if not required_hashes.get(key):
            raise ValueError(f"draft manifest is missing source hash {key}")
        if required_hashes[key] != audit.get("source_hashes", {}).get(key):
            raise ValueError(f"draft and audit report disagree on {key}")
    expected_split = audit.get("candidate_split", {})
    draft_split = draft.get("candidate_split", {})
    if any(draft_split.get(key) != expected_split.get(key)
           for key in ("seed", "known_count", "novel_count", "known_classes", "novel_classes", "class_partition_sha256")):
        raise ValueError("draft class split does not match the supplied audit report")
    if draft.get("known_roles", {}).get("records") != audit.get("known_role_records"):
        raise ValueError("draft known roles do not match the supplied audit report")
    if draft.get("student_known_labeled", {}).get("records") != audit.get("student_known_labeled_records"):
        raise ValueError("draft labeled-known role does not match the supplied audit report")
    if draft.get("unlabeled_train_pool", {}).get("paths") != audit.get("hidden_unlabeled_train_paths"):
        raise ValueError("draft hidden role does not match the supplied audit report")
    if draft.get("final_evaluation", {}).get("paths") != audit.get("safe_test_paths"):
        raise ValueError("draft final paths do not match the supplied audit report")
    if set(approval) != REQUIRED_APPROVAL_FIELDS:
        missing = sorted(REQUIRED_APPROVAL_FIELDS - set(approval))
        extra = sorted(set(approval) - REQUIRED_APPROVAL_FIELDS)
        raise ValueError(f"approval record fields mismatch; missing={missing}, extra={extra}")
    for key in ("approved_by", "data_use_basis", "protocol_id"):
        if not isinstance(approval[key], str) or not approval[key].strip():
            raise ValueError(f"approval record requires non-empty {key}")
    try:
        date.fromisoformat(approval["approval_date"])
    except (TypeError, ValueError) as error:
        raise ValueError("approval_date must use YYYY-MM-DD") from error
    for key in ("data_use_confirmed", "protocol_approved", "teacher_gate_policy_approved"):
        if approval[key] is not True:
            raise ValueError(f"approval record does not confirm {key}")
    if approval["draft_manifest_sha256"] != sha256_file(draft_path):
        raise ValueError("approval draft manifest digest does not match the supplied draft")
    if approval["source_data_sha256"] != dataset_fingerprint(audit):
        raise ValueError("approval data fingerprint does not match the supplied audit report")
    if approval["source_audit_sha256"] != sha256_file(audit_path):
        raise ValueError("approval audit digest does not match the supplied audit report")
    validate_training_manifest(draft)
    safe = draft.get("exact_content_safe_partition", {})
    if safe.get("safe_train_test_content_disjoint") is not True:
        raise ValueError("draft does not certify exact-content-safe train/test separation")

    frozen = dict(draft)
    frozen["status"] = "frozen; approvals and source digests recorded"
    split = dict(draft.get("candidate_split", {}))
    split["status"] = "frozen; approved protocol split"
    frozen["candidate_split"] = split
    frozen["freeze_record"] = {
        "approval": approval,
        "draft_manifest_sha256": sha256_file(draft_path),
        "audit_report_sha256": sha256_file(audit_path),
        "dataset_fingerprint": dataset_fingerprint(audit),
    }
    validate_training_manifest(frozen)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(frozen, indent=2, ensure_ascii=False) + "\n")
    return {
        "output": str(output_path),
        "frozen_manifest_sha256": sha256_file(output_path),
        "draft_manifest_sha256": frozen["freeze_record"]["draft_manifest_sha256"],
        "audit_report_sha256": frozen["freeze_record"]["audit_report_sha256"],
        "approved_by": approval["approved_by"],
        "approval_date": approval["approval_date"],
        "training_started": False,
        "final_evaluation_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--approval-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze_manifest(args.draft, args.audit_report,
                                     args.approval_record, args.output),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
