"""Cross-machine Stanford Dogs dataset identity checks."""
from __future__ import annotations

import hashlib
import json


def dataset_fingerprint(audit: dict) -> str:
    """Hash source files, full image-content inventory, safe roles and counts.

    Machine-specific fields such as ``data_root`` are deliberately excluded.
    """
    payload = {
        "source_hashes": audit.get("source_hashes", {}),
        "safe_path_hashes": audit.get("safe_path_hashes", {}),
        "image_count": audit.get("image_count"),
        "official_train_count": audit.get("official_train_count"),
        "official_test_count": audit.get("official_test_count"),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(serialized).hexdigest().upper()


def verify_dataset_fingerprint(manifest: dict, audit: dict) -> str:
    """Require a passing local audit to match the frozen dataset identity."""
    if not str(manifest.get("status", "")).lower().startswith("frozen"):
        raise ValueError("dataset identity check requires a frozen manifest")
    expected = manifest.get("freeze_record", {}).get("dataset_fingerprint")
    if not expected:
        raise ValueError("frozen manifest is missing its dataset fingerprint")
    checks = audit.get("role_validation", {})
    if not checks or not all(value is True for value in checks.values()):
        raise ValueError("local dataset audit has failed role-isolation checks")
    actual = dataset_fingerprint(audit)
    if actual != expected:
        raise ValueError("local dataset audit does not match the frozen dataset fingerprint")
    return actual
