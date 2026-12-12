"""Read-only Stanford Dogs integrity and label-isolation dry-run."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
import random
from typing import Any, Iterable

from PIL import Image
from scipy.io import loadmat


def _mat_string_column(value: Any) -> list[str]:
    result: list[str] = []
    for cell in value.reshape(-1):
        item = cell
        while hasattr(item, "shape") and getattr(item, "dtype", None) == object:
            item = item.reshape(-1)[0]
        if hasattr(item, "item"):
            item = item.item()
        result.append(str(item).replace("\\", "/").strip())
    return result


def load_official_list(path: Path) -> tuple[list[str], list[int]]:
    data = loadmat(path)
    if "file_list" not in data or "labels" not in data:
        raise ValueError(f"{path} must contain file_list and labels")
    files = _mat_string_column(data["file_list"])
    labels = [int(value) for value in data["labels"].reshape(-1)]
    if len(files) != len(labels) or not files:
        raise ValueError(f"unaligned or empty file/label arrays in {path}")
    return files, labels


def split_classes(
    class_names: Iterable[str], known_count: int, seed: int
) -> tuple[list[str], list[str]]:
    classes = sorted(class_names)
    if len(classes) != len(set(classes)):
        raise ValueError("class names must be unique")
    if not 0 < known_count < len(classes):
        raise ValueError("known_count must be between zero and the number of classes")
    shuffled = classes.copy()
    random.Random(seed).shuffle(shuffled)
    known = sorted(shuffled[:known_count])
    novel = sorted(shuffled[known_count:])
    return known, novel


def split_known_roles(
    safe_train_files: Iterable[str],
    known_classes: Iterable[str],
    *,
    seed: int,
    selection_fraction: float = 0.1,
    calibration_fraction: float = 0.1,
) -> dict[str, list[str]]:
    """Deterministically split each known class into disjoint train/selection/calibration roles."""
    if selection_fraction <= 0 or calibration_fraction <= 0:
        raise ValueError("selection and calibration fractions must be positive")
    if selection_fraction + calibration_fraction >= 1:
        raise ValueError("selection and calibration fractions must sum to less than one")
    known = sorted(known_classes)
    grouped: dict[str, list[str]] = {name: [] for name in known}
    for relative_path in safe_train_files:
        breed = PurePosixPath(relative_path).parts[0]
        if breed in grouped:
            grouped[breed].append(relative_path)

    roles = {name: [] for name in ("train", "selection", "calibration")}
    for class_index, breed in enumerate(known):
        paths = sorted(grouped[breed])
        if len(paths) < 3:
            raise ValueError(f"known class {breed} has fewer than 3 safe training rows")
        random.Random(seed + class_index).shuffle(paths)
        selection_count = max(1, round(len(paths) * selection_fraction))
        calibration_count = max(1, round(len(paths) * calibration_fraction))
        if selection_count + calibration_count >= len(paths):
            raise ValueError(f"role fractions leave no fit rows for class {breed}")
        roles["selection"].extend(paths[:selection_count])
        roles["calibration"].extend(paths[selection_count:selection_count + calibration_count])
        roles["train"].extend(paths[selection_count + calibration_count:])

    for role_paths in roles.values():
        role_paths.sort()
    role_sets = {name: set(paths) for name, paths in roles.items()}
    if any(role_sets[left] & role_sets[right] for left, right in (("train", "selection"), ("train", "calibration"), ("selection", "calibration"))):
        raise RuntimeError("known roles overlap")
    if set.union(*role_sets.values()) != {path for paths in grouped.values() for path in paths}:
        raise RuntimeError("known roles do not cover all safe known training rows")
    return roles


def validate_role_manifest(
    safe_train_files: Iterable[str],
    safe_test_files: Iterable[str],
    known_classes: Iterable[str],
    novel_classes: Iterable[str],
    known_roles: dict[str, list[str]],
    student_known_labeled: Iterable[str],
    hidden_unlabeled: Iterable[str],
) -> dict[str, bool]:
    safe_train = set(safe_train_files)
    safe_test = set(safe_test_files)
    known = set(known_classes)
    novel = set(novel_classes)
    role_sets = {name: set(paths) for name, paths in known_roles.items()}
    if set(role_sets) != {"train", "selection", "calibration"}:
        raise ValueError("known roles must be train, selection, and calibration")
    if any(role_sets[a] & role_sets[b] for a, b in (("train", "selection"), ("train", "calibration"), ("selection", "calibration"))):
        raise ValueError("known role paths overlap")
    known_safe_train = {path for path in safe_train if PurePosixPath(path).parts[0] in known}
    if set.union(*role_sets.values()) != known_safe_train:
        raise ValueError("known roles do not cover exactly all safe known train rows")
    if safe_train & safe_test:
        raise ValueError("safe train/test path overlap")
    labeled = set(student_known_labeled)
    hidden = set(hidden_unlabeled)
    if labeled & hidden:
        raise ValueError("student labeled and hidden unlabeled paths overlap")
    if labeled - role_sets["train"]:
        raise ValueError("student labeled rows must come from known fit/train role")
    if (role_sets["selection"] | role_sets["calibration"]) & (labeled | hidden):
        raise ValueError("selection/calibration rows leaked into student training pool")
    expected_pool = safe_train - role_sets["selection"] - role_sets["calibration"]
    if labeled | hidden != expected_pool:
        raise ValueError("student labeled/unlabeled views do not cover the allowed train pool")
    hidden_classes = {PurePosixPath(path).parts[0] for path in hidden}
    if not hidden_classes.issubset(known | novel) or not novel.issubset(hidden_classes):
        raise ValueError("hidden unlabeled pool has invalid class coverage")
    return {
        "known_roles_pairwise_disjoint": True,
        "known_roles_cover_all_safe_known_train": True,
        "student_labeled_unlabeled_disjoint": True,
        "selection_calibration_excluded_from_student_training": True,
        "student_training_pool_complete": True,
        "novel_classes_in_hidden_unlabeled_pool": True,
        "safe_train_test_paths_disjoint": True,
    }


def mask_training_labels(
    rows: Iterable[tuple[str, int]], known_classes: Iterable[str]
) -> list[dict[str, Any]]:
    """Return known-only contiguous targets; mixed-pool novel targets are None."""
    known = sorted(known_classes)
    label_map = {name: index for index, name in enumerate(known)}
    result = []
    for relative_path, _source_label in rows:
        normalized = PurePosixPath(relative_path.replace("\\", "/"))
        if normalized.is_absolute() or ".." in normalized.parts or len(normalized.parts) < 2:
            raise ValueError(f"unsafe or malformed dataset-relative path: {relative_path}")
        breed = normalized.parts[0]
        result.append(
            {
                "image": normalized.as_posix(),
                "known_target": label_map.get(breed),
                "is_novel_hidden": breed not in label_map,
            }
        )
    return result


def _sha256_strings(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest().upper()


def _image_content_inventory_sha256(image_hashes: dict[str, str]) -> str:
    serialized = json.dumps(
        sorted(image_hashes.items()), separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest().upper()


def summarize_exact_duplicates(
    train_files: Iterable[str],
    test_files: Iterable[str],
    image_hashes: dict[str, str],
) -> dict[str, Any]:
    train_files = list(train_files)
    test_files = list(test_files)
    train_by_hash: dict[str, list[str]] = {}
    test_by_hash: dict[str, list[str]] = {}
    for path in train_files:
        train_by_hash.setdefault(image_hashes[path], []).append(path)
    for path in test_files:
        test_by_hash.setdefault(image_hashes[path], []).append(path)
    train_counts = Counter({key: len(value) for key, value in train_by_hash.items()})
    test_counts = Counter({key: len(value) for key, value in test_by_hash.items()})
    shared = train_counts.keys() & test_counts.keys()
    train_cross_class_groups = sum(
        len({PurePosixPath(path).parts[0] for path in paths}) > 1
        for paths in train_by_hash.values()
    )
    test_cross_class_groups = sum(
        len({PurePosixPath(path).parts[0] for path in paths}) > 1
        for paths in test_by_hash.values()
    )
    same_class_groups = 0
    cross_class_groups = 0
    cross_groups = []
    for digest in shared:
        train_classes = {PurePosixPath(path).parts[0] for path in train_by_hash[digest]}
        test_classes = {PurePosixPath(path).parts[0] for path in test_by_hash[digest]}
        if train_classes & test_classes:
            same_class_groups += 1
        if train_classes - test_classes or test_classes - train_classes:
            cross_class_groups += 1
        cross_groups.append(
            {
                "sha256": digest.upper(),
                "train_paths": sorted(train_by_hash[digest]),
                "test_paths": sorted(test_by_hash[digest]),
                "train_classes": sorted(train_classes),
                "test_classes": sorted(test_classes),
            }
        )
    return {
        "duplicate_files_within_train": sum(count - 1 for count in train_counts.values()),
        "duplicate_files_within_test": sum(count - 1 for count in test_counts.values()),
        "within_train_hash_groups_with_cross_class_paths": train_cross_class_groups,
        "within_test_hash_groups_with_cross_class_paths": test_cross_class_groups,
        "shared_exact_content_groups_across_train_test": len(shared),
        "cross_split_exact_duplicate_pairs": sum(train_counts[key] * test_counts[key] for key in shared),
        "cross_split_groups_with_same_class_path": same_class_groups,
        "cross_split_groups_with_cross_class_path": cross_class_groups,
        "cross_split_groups": sorted(cross_groups, key=lambda group: group["sha256"]),
    }


def exact_content_safe_partition(
    train_files: Iterable[str],
    test_files: Iterable[str],
    image_hashes: dict[str, str],
) -> tuple[list[str], list[str], dict[str, int]]:
    """Remove exact-content label conflicts and train-to-test content leakage.

    For each duplicate content group, one deterministic row may remain only if all
    rows in that split belong to one class. Test rows sharing any content hash
    with official training rows are always excluded. This is intentionally more
    conservative than the dataset's filename-level official partition.
    """
    train_groups: dict[str, list[str]] = {}
    test_groups: dict[str, list[str]] = {}
    for path in train_files:
        train_groups.setdefault(image_hashes[path], []).append(path)
    for path in test_files:
        test_groups.setdefault(image_hashes[path], []).append(path)

    def class_count(paths: Iterable[str]) -> int:
        return len({PurePosixPath(path).parts[0] for path in paths})

    safe_train: list[str] = []
    dropped_train_cross_class = 0
    dropped_train_same_class_copies = 0
    for digest, paths in train_groups.items():
        paths = sorted(paths)
        all_group_paths = paths + test_groups.get(digest, [])
        if class_count(all_group_paths) > 1:
            dropped_train_cross_class += len(paths)
        else:
            safe_train.append(paths[0])
            dropped_train_same_class_copies += len(paths) - 1

    safe_test: list[str] = []
    dropped_test_train_overlap = 0
    dropped_test_cross_class = 0
    dropped_test_same_class_copies = 0
    for digest, paths in test_groups.items():
        paths = sorted(paths)
        if digest in train_groups:
            dropped_test_train_overlap += len(paths)
        elif class_count(paths) > 1:
            dropped_test_cross_class += len(paths)
        else:
            safe_test.append(paths[0])
            dropped_test_same_class_copies += len(paths) - 1

    if set(safe_train) & set(safe_test):
        raise RuntimeError("safe path partition unexpectedly overlaps")
    safe_train_hashes = {image_hashes[path] for path in safe_train}
    safe_test_hashes = {image_hashes[path] for path in safe_test}
    if safe_train_hashes & safe_test_hashes:
        raise RuntimeError("safe partition still has exact-content train/test overlap")
    return sorted(safe_train), sorted(safe_test), {
        "safe_train_rows": len(safe_train),
        "safe_test_rows": len(safe_test),
        "dropped_train_cross_class_conflict_rows": dropped_train_cross_class,
        "dropped_train_same_class_duplicate_rows": dropped_train_same_class_copies,
        "dropped_test_train_content_overlap_rows": dropped_test_train_overlap,
        "dropped_test_cross_class_conflict_rows": dropped_test_cross_class,
        "dropped_test_same_class_duplicate_rows": dropped_test_same_class_copies,
    }


def audit_dataset(data_root: Path, seed: int = 20261207) -> dict[str, Any]:
    images_root = data_root / "images" / "Images"
    annotations_root = data_root / "annotation" / "Annotation"
    lists_root = data_root / "lists"
    for required in (images_root, annotations_root, lists_root):
        if not required.is_dir():
            raise FileNotFoundError(f"required Stanford Dogs directory missing: {required}")

    class_names = sorted(path.name for path in images_root.iterdir() if path.is_dir())
    annotation_classes = sorted(path.name for path in annotations_root.iterdir() if path.is_dir())
    if len(class_names) != 120 or class_names != annotation_classes:
        raise ValueError("expected 120 matching image and annotation class directories")

    all_files, all_labels = load_official_list(lists_root / "file_list.mat")
    train_files, train_labels = load_official_list(lists_root / "train_list.mat")
    test_files, test_labels = load_official_list(lists_root / "test_list.mat")
    if len(all_files) != 20_580 or len(train_files) != 12_000 or len(test_files) != 8_580:
        raise ValueError("official list sizes differ from the expected Stanford Dogs release")
    if len(set(all_files)) != len(all_files) or len(set(train_files)) != len(train_files) or len(set(test_files)) != len(test_files):
        raise ValueError("duplicate image path found in an official list")
    if set(train_files) & set(test_files):
        raise ValueError("official train/test lists overlap")
    if set(train_files) | set(test_files) != set(all_files):
        raise ValueError("official train/test lists do not exactly cover file_list.mat")

    class_to_source_label = {name: index + 1 for index, name in enumerate(class_names)}
    per_class = {name: {"all": 0, "train": 0, "test": 0} for name in class_names}
    missing_images: list[str] = []
    missing_annotations: list[str] = []
    unreadable_images: list[str] = []
    image_hashes: dict[str, str] = {}

    def check_rows(
        files: list[str], labels: list[int], role: str, *, check_files: bool = False
    ) -> None:
        for relative_path, source_label in zip(files, labels):
            normalized = PurePosixPath(relative_path)
            if normalized.is_absolute() or ".." in normalized.parts or len(normalized.parts) != 2:
                raise ValueError(f"unsafe or malformed official path: {relative_path}")
            breed, filename = normalized.parts
            if breed not in per_class or source_label != class_to_source_label[breed]:
                raise ValueError(f"MAT class label disagrees with path: {relative_path}")
            per_class[breed][role] += 1
            image_path = images_root / breed / filename
            annotation_path = annotations_root / breed / Path(filename).with_suffix("")
            if check_files and not image_path.is_file():
                missing_images.append(relative_path)
            if check_files and not annotation_path.is_file():
                missing_annotations.append(relative_path)
            if check_files and image_path.is_file():
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                    with image_path.open("rb") as image_file:
                        image_hashes[relative_path] = hashlib.file_digest(image_file, "sha256").hexdigest()
                except Exception:
                    unreadable_images.append(relative_path)

    check_rows(all_files, all_labels, "all", check_files=True)
    check_rows(train_files, train_labels, "train")
    check_rows(test_files, test_labels, "test")

    if missing_images or missing_annotations or unreadable_images:
        raise ValueError(
            "data integrity failure: "
            f"missing_images={len(missing_images)}, "
            f"missing_annotations={len(missing_annotations)}, "
            f"unreadable_images={len(unreadable_images)}"
        )

    known, novel = split_classes(class_names, known_count=72, seed=seed)
    exact_duplicates = summarize_exact_duplicates(train_files, test_files, image_hashes)
    known_set = set(known)
    novel_set = set(novel)
    exact_duplicates["cross_split_groups_crossing_candidate_known_novel"] = sum(
        bool((set(group["train_classes"]) & known_set) and (set(group["test_classes"]) & novel_set)
             or (set(group["train_classes"]) & novel_set) and (set(group["test_classes"]) & known_set))
        for group in exact_duplicates["cross_split_groups"]
    )
    safe_train, safe_test, exact_content_safe_summary = exact_content_safe_partition(
        train_files, test_files, image_hashes
    )
    safe_train_counts = Counter(PurePosixPath(path).parts[0] for path in safe_train)
    safe_test_counts = Counter(PurePosixPath(path).parts[0] for path in safe_test)
    exact_content_safe_summary.update({
        "safe_train_per_class_min_max": [min(safe_train_counts.values()), max(safe_train_counts.values())],
        "safe_test_per_class_min_max": [min(safe_test_counts.values()), max(safe_test_counts.values())],
        "safe_train_test_content_disjoint": True,
        "status": "draft protocol artifact; not a formal experiment split",
    })
    known_roles = split_known_roles(safe_train, known, seed=seed)
    known_label_map = {name: index for index, name in enumerate(known)}
    known_role_records = {
        role: [
            {"image": path, "known_target": known_label_map[PurePosixPath(path).parts[0]]}
            for path in paths
        ]
        for role, paths in known_roles.items()
    }
    student_known_labeled: list[str] = []
    known_unlabeled: list[str] = []
    for class_index, breed in enumerate(known):
        fit_paths = list(known_roles["train"])
        class_paths = [path for path in fit_paths if PurePosixPath(path).parts[0] == breed]
        random.Random(seed + 100_000 + class_index).shuffle(class_paths)
        labeled_count = max(1, len(class_paths) // 2)
        student_known_labeled.extend(class_paths[:labeled_count])
        known_unlabeled.extend(class_paths[labeled_count:])
    student_known_labeled.sort()
    known_unlabeled.sort()
    novel_unlabeled = sorted(
        path for path in safe_train if PurePosixPath(path).parts[0] in set(novel)
    )
    unlabeled_train = sorted(known_unlabeled + novel_unlabeled)
    all_student_training_paths = set(student_known_labeled) | set(unlabeled_train)
    if all_student_training_paths != set(safe_train) - {
        record["image"]
        for role in ("selection", "calibration")
        for record in known_role_records[role]
    }:
        raise RuntimeError("student labeled/unlabeled roles do not match the allowed train pool")
    if {PurePosixPath(path).parts[0] for path in known_unlabeled} - set(known):
        raise RuntimeError("novel class found in the known unlabeled pool")
    if {PurePosixPath(path).parts[0] for path in novel_unlabeled} - set(novel):
        raise RuntimeError("known class found in the novel unlabeled pool")
    role_validation = validate_role_manifest(
        safe_train,
        safe_test,
        known,
        novel,
        known_roles,
        student_known_labeled,
        unlabeled_train,
    )
    role_counts = {
        role: {
            "rows": len(paths),
            "per_class_min": min(Counter(PurePosixPath(path).parts[0] for path in paths).values()),
            "per_class_max": max(Counter(PurePosixPath(path).parts[0] for path in paths).values()),
            "paths_sha256": _sha256_strings(sorted(paths)),
        }
        for role, paths in known_roles.items()
    }
    labeled_counts = Counter(PurePosixPath(path).parts[0] for path in student_known_labeled)
    hidden_known_count = sum(PurePosixPath(path).parts[0] in set(known) for path in unlabeled_train)
    hidden_novel_count = len(unlabeled_train) - hidden_known_count
    student_known_labeled_summary = {
        "rows": len(student_known_labeled),
        "per_class_min": min(labeled_counts.values()),
        "per_class_max": max(labeled_counts.values()),
        "paths_sha256": _sha256_strings(student_known_labeled),
    }
    hidden_unlabeled_summary = {
        "rows": len(unlabeled_train),
        "known_unlabeled_rows": hidden_known_count,
        "novel_unlabeled_rows": hidden_novel_count,
        "paths_sha256": _sha256_strings(unlabeled_train),
    }
    safe_path_hashes = {
        "train_paths_sha256": _sha256_strings(safe_train),
        "test_paths_sha256": _sha256_strings(safe_test),
    }
    source_hashes = {
        "train_list_mat_sha256": hashlib.sha256((lists_root / "train_list.mat").read_bytes()).hexdigest().upper(),
        "test_list_mat_sha256": hashlib.sha256((lists_root / "test_list.mat").read_bytes()).hexdigest().upper(),
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest().upper(),
        "image_view_adapter_sha256": hashlib.sha256((Path(__file__).resolve().parents[1] / "novel_discovery" / "stanford_dogs.py").read_bytes()).hexdigest().upper(),
        "image_content_inventory_sha256": _image_content_inventory_sha256(image_hashes),
    }
    train_rows = list(zip(train_files, train_labels))
    masked_train_rows = mask_training_labels(train_rows, known)
    known_row_count = sum(row["known_target"] is not None for row in masked_train_rows)
    novel_row_count = len(masked_train_rows) - known_row_count
    if known_row_count + novel_row_count != len(train_files):
        raise RuntimeError("masked training view lost or duplicated rows")
    if any(row["known_target"] is not None and row["is_novel_hidden"] for row in masked_train_rows):
        raise RuntimeError("novel target leaked into the known-only label view")
    if any(row["known_target"] is None and not row["is_novel_hidden"] for row in masked_train_rows):
        raise RuntimeError("known class was unexpectedly masked as novel")

    train_counts = [row["train"] for row in per_class.values()]
    test_counts = [row["test"] for row in per_class.values()]
    return {
        "purpose": "read-only dataset integrity and label-isolation dry-run; no training",
        "data_root": str(data_root.resolve()),
        "class_count": len(class_names),
        "image_count": len(all_files),
        "official_train_count": len(train_files),
        "official_test_count": len(test_files),
        "official_train_test_disjoint_and_cover_all": True,
        "image_files_present_and_readable": True,
        "annotation_files_present": True,
        "exact_duplicate_audit": exact_duplicates,
        "exact_content_safe_partition": exact_content_safe_summary,
        "safe_train_paths": safe_train,
        "safe_test_paths": safe_test,
        "known_role_records": known_role_records,
        "known_role_counts": role_counts,
        "student_known_labeled_summary": student_known_labeled_summary,
        "hidden_unlabeled_summary": hidden_unlabeled_summary,
        "safe_path_hashes": safe_path_hashes,
        "role_validation": role_validation,
        "source_hashes": source_hashes,
        "student_known_labeled_records": [
            {"image": path, "known_target": known_label_map[PurePosixPath(path).parts[0]]}
            for path in student_known_labeled
        ],
        "hidden_unlabeled_train_paths": unlabeled_train,
        "per_class_train_count_min_max": [min(train_counts), max(train_counts)],
        "per_class_test_count_min_max": [min(test_counts), max(test_counts)],
        "candidate_split": {
            "status": "draft; mirrors project 60/40 known/novel ratio",
            "seed": seed,
            "known_count": len(known),
            "novel_count": len(novel),
            "known_classes": known,
            "novel_classes": novel,
            "class_partition_sha256": _sha256_strings(known + ["--NOVEL--"] + novel),
        },
        "train_view": {
            "rows": len(masked_train_rows),
            "known_labeled_rows": known_row_count,
            "novel_unlabeled_rows": novel_row_count,
            "novel_label_values_exposed": False,
            "test_rows_constructed": False,
        },
        "model_loaded_or_trained": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    report = audit_dataset(args.data_root, seed=args.seed)
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    if args.manifest_output:
        safe = report["exact_content_safe_partition"]
        if not safe["safe_train_test_content_disjoint"]:
            raise RuntimeError("refusing to write a manifest with train/test content overlap")
        manifest = {
            "status": "draft; no training authorized by this manifest",
            "dataset": "Stanford Dogs",
            "audit_seed": args.seed,
            "source_hashes": report["source_hashes"],
            "candidate_split": report["candidate_split"],
            "exact_content_safe_partition": safe,
            "known_roles": {
                "policy": "per-class 80/10/10 fit/selection/calibration; half of fit known rows become student labeled rows, the rest join all novel rows in a label-hidden pool",
                "selection_fraction": 0.1,
                "calibration_fraction": 0.1,
                "role_summary": report["known_role_counts"],
                "records": report["known_role_records"],
            },
            "student_known_labeled": {
                "rows": len(report["student_known_labeled_records"]),
                "summary": report["student_known_labeled_summary"],
                "records": report["student_known_labeled_records"],
            },
            "unlabeled_train_pool": {
                "paths_only": True,
                "rows": len(report["hidden_unlabeled_train_paths"]),
                "summary": report["hidden_unlabeled_summary"],
                "paths": report["hidden_unlabeled_train_paths"],
            },
            "final_evaluation": {
                "paths_only": True,
                "role": "safe_test_paths_only; labels must be joined only after protocol/checkpoint freeze",
                "paths_sha256": report["safe_path_hashes"]["test_paths_sha256"],
                "paths": report["safe_test_paths"],
            },
            "safe_train_paths_sha256": report["safe_path_hashes"]["train_paths_sha256"],
            "role_validation": report["role_validation"],
        }
        args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_output.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(serialized)


if __name__ == "__main__":
    main()
