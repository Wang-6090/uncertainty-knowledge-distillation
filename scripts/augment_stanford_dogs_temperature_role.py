"""Create a deterministic Pilot-C draft from an audited three-role Dogs draft.

This script changes only training-role allocation. It never freezes a manifest,
reads image contents, reads final labels, or authorizes training.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.stanford_dogs_protocol import validate_training_manifest


def _sha256_paths(paths: list[str]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest().upper()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def augment_manifest(
    source_path: Path,
    output_path: Path,
    *,
    rows_per_class: int = 10,
    temperature_seed_offset: int = 200_000,
    student_seed_offset: int = 100_000,
    expected_known_classes: int = 72,
    expected_novel_classes: int = 48,
) -> dict:
    source_path = Path(source_path)
    output_path = Path(output_path)
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    if not str(source.get("status", "")).lower().startswith("draft"):
        raise ValueError("input must be an unfrozen draft manifest")
    known = tuple(source.get("candidate_split", {}).get("known_classes", ()))
    novel = tuple(source.get("candidate_split", {}).get("novel_classes", ()))
    if (
        len(known) != expected_known_classes
        or len(novel) != expected_novel_classes
        or set(known) & set(novel)
    ):
        raise ValueError("Pilot-C augmentation requires the frozen 72/48 class partition")
    records = source.get("known_roles", {}).get("records", {})
    if set(records) != {"train", "selection", "calibration"}:
        raise ValueError("input must contain exactly the original train/selection/calibration roles")
    if not isinstance(rows_per_class, int) or rows_per_class < 1:
        raise ValueError("rows_per_class must be a positive integer")

    known_map = {name: index for index, name in enumerate(known)}
    original_fit = records["train"]
    if not isinstance(original_fit, list) or not original_fit:
        raise ValueError("source teacher-fit role is empty or malformed")
    grouped: dict[str, list[dict]] = {name: [] for name in known}
    for record in original_fit:
        if not isinstance(record, dict):
            raise ValueError("known train rows must be image/known_target records")
        path = record.get("image")
        breed = PurePosixPath(str(path).replace("\\", "/")).parts[0]
        if breed not in known_map or record.get("known_target") != known_map[breed]:
            raise ValueError("source train row disagrees with frozen known-class map")
        grouped[breed].append({"image": PurePosixPath(path.replace("\\", "/")).as_posix(),
                               "known_target": known_map[breed]})

    seed = int(source.get("audit_seed", -1))
    if seed < 0:
        raise ValueError("source manifest is missing a valid audit_seed")
    teacher_fit: list[dict] = []
    temperature_fit: list[dict] = []
    student_labeled: list[dict] = []
    known_unlabeled: list[str] = []
    temperature_counts = []
    fit_counts = []
    labeled_counts = []
    for class_index, breed in enumerate(known):
        paths = sorted(grouped[breed], key=lambda row: row["image"])
        random.Random(seed + temperature_seed_offset + class_index).shuffle(paths)
        if len(paths) <= rows_per_class + 2:
            raise ValueError(f"class {breed} has too few fit rows after temperature reservation")
        temperature_rows = paths[:rows_per_class]
        fit_rows = sorted(paths[rows_per_class:], key=lambda row: row["image"])
        random.Random(seed + student_seed_offset + class_index).shuffle(fit_rows)
        labeled_count = max(1, len(fit_rows) // 2)
        labeled_rows = fit_rows[:labeled_count]
        unlabeled_rows = fit_rows[labeled_count:]
        temperature_fit.extend(temperature_rows)
        teacher_fit.extend(fit_rows)
        student_labeled.extend(labeled_rows)
        known_unlabeled.extend(row["image"] for row in unlabeled_rows)
        temperature_counts.append(len(temperature_rows))
        fit_counts.append(len(fit_rows))
        labeled_counts.append(len(labeled_rows))

    novel_set = set(novel)
    base_pool = source.get("unlabeled_train_pool", {})
    if base_pool.get("paths_only") is not True:
        raise ValueError("source hidden pool must be paths_only")
    old_hidden = base_pool.get("paths", [])
    novel_paths = sorted(
        path for path in old_hidden
        if PurePosixPath(path.replace("\\", "/")).parts[0] in novel_set
    )
    if not novel_paths:
        raise ValueError("source draft contains no novel-class paths in hidden pool")
    hidden_paths = sorted(known_unlabeled + novel_paths)
    student_labeled.sort(key=lambda row: row["image"])
    teacher_fit.sort(key=lambda row: row["image"])
    temperature_fit.sort(key=lambda row: row["image"])

    output = copy.deepcopy(source)
    output["known_roles"]["policy"] = (
        "per-class known roles: teacher_fit after reserving rows for teacher_temperature_fit; "
        "selection and student calibration remain disjoint; temperature_fit is known-only "
        "and excluded from student pool; calibration is reserved for final student conformal threshold"
    )
    output["known_roles"]["temperature_fit_fraction_of_original_fit"] = (
        rows_per_class, len(known)
    )
    output["known_roles"]["records"] = {
        "train": teacher_fit,
        "selection": records["selection"],
        "calibration": records["calibration"],
        "teacher_temperature_fit": temperature_fit,
    }
    output["known_roles"]["role_summary"] = {
        name: {
            "rows": len(role_rows),
            "per_class_min": min(Counter(
                PurePosixPath(row["image"]).parts[0] for row in role_rows
            ).values()),
            "per_class_max": max(Counter(
                PurePosixPath(row["image"]).parts[0] for row in role_rows
            ).values()),
            "paths_sha256": _sha256_paths([row["image"] for row in role_rows]),
        }
        for name, role_rows in output["known_roles"]["records"].items()
    }
    output["student_known_labeled"] = {
        "rows": len(student_labeled),
        "summary": {
            "rows": len(student_labeled),
            "per_class_min": min(labeled_counts),
            "per_class_max": max(labeled_counts),
            "paths_sha256": _sha256_paths([row["image"] for row in student_labeled]),
        },
        "records": student_labeled,
    }
    output["unlabeled_train_pool"] = {
        "paths_only": True,
        "rows": len(hidden_paths),
        "summary": {
            "rows": len(hidden_paths),
            "known_unlabeled_rows": len(known_unlabeled),
            "novel_unlabeled_rows": len(novel_paths),
            "paths_sha256": _sha256_paths(hidden_paths),
        },
        "paths": hidden_paths,
    }
    output["role_validation"] = {
        "known_roles_pairwise_disjoint": True,
        "known_roles_cover_all_safe_known_train": True,
        "temperature_fit_excluded_from_teacher_fit_student_training_and_student_calibration": True,
        "student_calibration_excluded_from_all_training_and_temperature_fit": True,
        "student_labeled_unlabeled_disjoint": True,
        "selection_calibration_excluded_from_student_training_pool": True,
        "student_training_pool_complete": True,
        "novel_classes_in_hidden_unlabeled_pool": True,
        "safe_train_test_paths_disjoint": True,
    }
    output["status"] = "draft; no training authorized by this manifest"
    output["protocol_id"] = "dogs-four-arm-v1-pilot-c-tempcal"
    output["pilot_c_role_augmentation"] = {
        "source_manifest_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "augmentation_script_sha256": _sha256_file(Path(__file__).resolve()),
        "algorithm": "per_class_seeded_reservation_then_half_labeled_split",
        "temperature_seed_offset": temperature_seed_offset,
        "student_seed_offset": student_seed_offset,
        "temperature_rows_per_class": rows_per_class,
        "training_authorized": False,
    }
    validate_training_manifest(output, require_teacher_temperature_fit=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "output": str(output_path),
        "manifest_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "known_classes": len(known),
        "teacher_fit_rows": len(teacher_fit),
        "teacher_temperature_fit_rows": len(temperature_fit),
        "selection_rows": len(records["selection"]),
        "student_calibration_rows": len(records["calibration"]),
        "student_labeled_rows": len(student_labeled),
        "hidden_rows": len(hidden_paths),
        "novel_hidden_rows": len(novel_paths),
        "frozen": False,
        "training_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-draft", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rows-per-class", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(augment_manifest(
        args.source_draft, args.output, rows_per_class=args.rows_per_class,
    ), indent=2))


if __name__ == "__main__":
    main()
