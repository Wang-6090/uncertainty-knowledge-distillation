import pytest

from scripts.audit_stanford_dogs_dataset import (
    _image_content_inventory_sha256,
    exact_content_safe_partition,
    mask_training_labels,
    split_classes,
    split_known_roles,
    summarize_exact_duplicates,
    validate_role_manifest,
)


def test_class_split_is_deterministic_disjoint_and_complete():
    classes = [f"breed-{index:03d}" for index in range(120)]
    known, novel = split_classes(classes, known_count=72, seed=20261207)
    assert (known, novel) == split_classes(classes, known_count=72, seed=20261207)
    assert len(known) == 72
    assert len(novel) == 48
    assert not (set(known) & set(novel))
    assert set(known) | set(novel) == set(classes)


def test_image_content_inventory_digest_is_order_independent_and_byte_sensitive():
    first = {"breed/a.jpg": "a" * 64, "breed/b.jpg": "b" * 64}
    assert _image_content_inventory_sha256(first) == _image_content_inventory_sha256(dict(reversed(list(first.items()))))
    changed = {**first, "breed/b.jpg": "c" * 64}
    assert _image_content_inventory_sha256(first) != _image_content_inventory_sha256(changed)


@pytest.mark.parametrize("known_count", [0, 120, -1, 121])
def test_class_split_rejects_invalid_known_count(known_count):
    with pytest.raises(ValueError, match="known_count"):
        split_classes(["a", "b", "c"], known_count=known_count, seed=1)


def test_known_roles_are_deterministic_disjoint_complete_and_per_class_balanced():
    rows = [f"breed-{class_id:02d}/image-{sample_id:03d}.jpg"
            for class_id in range(4) for sample_id in range(100)]
    first = split_known_roles(rows, [f"breed-{index:02d}" for index in range(4)], seed=77)
    second = split_known_roles(rows, [f"breed-{index:02d}" for index in range(4)], seed=77)
    assert first == second
    role_sets = {name: set(paths) for name, paths in first.items()}
    assert not (role_sets["train"] & role_sets["selection"])
    assert not (role_sets["train"] & role_sets["calibration"])
    assert not (role_sets["selection"] & role_sets["calibration"])
    assert set.union(*role_sets.values()) == set(rows)
    for role, expected in (("train", 80), ("selection", 10), ("calibration", 10)):
        counts = {
            breed: sum(path.startswith(breed + "/") for path in first[role])
            for breed in [f"breed-{index:02d}" for index in range(4)]
        }
        assert set(counts.values()) == {expected}


def test_role_manifest_rejects_leaked_selection_rows():
    roles = {
        "train": ["known/a.jpg", "known/b.jpg"],
        "selection": ["known/c.jpg"],
        "calibration": ["known/d.jpg"],
    }
    with pytest.raises(ValueError, match="selection/calibration"):
        validate_role_manifest(
            ["known/a.jpg", "known/b.jpg", "known/c.jpg", "known/d.jpg", "novel/e.jpg"],
            ["known/test.jpg", "novel/test.jpg"],
            ["known"],
            ["novel"],
            roles,
            ["known/a.jpg"],
            ["known/b.jpg", "known/c.jpg", "novel/e.jpg"],
        )


def test_mixed_train_view_exposes_only_contiguous_known_targets():
    rows = [
        ("known-b/image2.jpg", 3),
        ("novel-x/image1.jpg", 9),
        ("known-a/image3.jpg", 1),
    ]
    masked = mask_training_labels(rows, known_classes=["known-b", "known-a"])
    assert [row["known_target"] for row in masked] == [1, None, 0]
    assert [row["is_novel_hidden"] for row in masked] == [False, True, False]
    assert "9" not in repr(masked)


def test_exact_duplicate_summary_counts_within_and_cross_split_matches():
    summary = summarize_exact_duplicates(
        ["breed-a/train1.jpg", "breed-a/train2.jpg", "breed-c/train3.jpg"],
        ["breed-a/test1.jpg", "breed-e/test2.jpg"],
        {
            "breed-a/train1.jpg": "same-a",
            "breed-a/train2.jpg": "same-a",
            "breed-c/train3.jpg": "same-c",
            "breed-a/test1.jpg": "same-a",
            "breed-e/test2.jpg": "same-e",
        },
    )
    assert summary["duplicate_files_within_train"] == 1
    assert summary["duplicate_files_within_test"] == 0
    assert summary["shared_exact_content_groups_across_train_test"] == 1
    assert summary["cross_split_exact_duplicate_pairs"] == 2
    assert summary["cross_split_groups_with_same_class_path"] == 1
    assert summary["cross_split_groups_with_cross_class_path"] == 0


def test_exact_content_safe_partition_removes_conflicts_and_train_test_leakage():
    train, test, summary = exact_content_safe_partition(
        ["breed-a/a.jpg", "breed-a/a-copy.jpg", "breed-b/conflict.jpg"],
        ["breed-a/test-leak.jpg", "breed-c/good.jpg", "breed-d/conflict.jpg"],
        {
            "breed-a/a.jpg": "same-a",
            "breed-a/a-copy.jpg": "same-a",
            "breed-b/conflict.jpg": "conflict",
            "breed-a/test-leak.jpg": "same-a",
            "breed-c/good.jpg": "good",
            "breed-d/conflict.jpg": "conflict",
        },
    )
    assert train == ["breed-a/a-copy.jpg"]
    assert test == ["breed-c/good.jpg"]
    assert summary == {
        "safe_train_rows": 1,
        "safe_test_rows": 1,
        "dropped_train_cross_class_conflict_rows": 1,
        "dropped_train_same_class_duplicate_rows": 1,
        "dropped_test_train_content_overlap_rows": 2,
        "dropped_test_cross_class_conflict_rows": 0,
        "dropped_test_same_class_duplicate_rows": 0,
    }


@pytest.mark.parametrize("path", ["../escape.jpg", "/absolute/image.jpg", "single.jpg"])
def test_masking_rejects_unsafe_or_malformed_relative_paths(path):
    with pytest.raises(ValueError, match="unsafe or malformed"):
        mask_training_labels([(path, 1)], known_classes=["known"])
