"""Read-only preflight for a frozen Stanford Dogs training manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.stanford_dogs_protocol import load_stanford_dogs_training_views


def summarize_training_protocol(data_root: Path, manifest_path: Path, *, allow_draft_audit: bool = False) -> dict:
    """Construct training-side views and return non-label-bearing readiness facts."""
    views = load_stanford_dogs_training_views(
        data_root, manifest_path, require_frozen=not allow_draft_audit
    )
    return {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "known_classes": len(views.known_classes),
        "teacher_fit_rows": len(views.teacher_fit),
        "selection_rows": len(views.selection),
        "calibration_rows": len(views.calibration),
        "student_labeled_rows": len(views.student_labeled),
        "student_hidden_rows": len(views.student_hidden),
        "hidden_view_has_targets": hasattr(views.student_hidden, "targets"),
        "hidden_view_has_labels": hasattr(views.student_hidden, "labels"),
        "read_only_preflight": True,
        "training_started": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--allow-draft-audit",
        action="store_true",
        help="Permit a draft manifest only for this read-only preflight; never starts training.",
    )
    args = parser.parse_args()
    print(json.dumps(
        summarize_training_protocol(
            args.data_root, args.manifest, allow_draft_audit=args.allow_draft_audit
        ),
        indent=2,
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
