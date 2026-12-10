import numpy as np
import pytest

from novel_discovery.frozen_candidate_pool import (
    build_frozen_candidate_pool_arrays,
    frozen_candidate_pool_report_summary,
    load_frozen_candidate_pool,
    validate_candidate_pool_arrays,
    write_frozen_candidate_pool,
)


def make_arrays():
    return {
        "source_index": np.array([10, 20, 30], dtype=np.int64),
        "classification_feature": np.arange(12, dtype=np.float32).reshape(3, 4),
        "projection_feature": np.arange(6, dtype=np.float32).reshape(3, 2),
        "risk_score": np.array([0.1, 0.5, 0.9], dtype=np.float32),
        "candidate": np.array([0, 1, 1], dtype=np.uint8),
        "candidate_weight": np.array([1.0, 0.5, 1.0], dtype=np.float32),
    }


def make_provenance():
    return {
        "dataset": "synthetic-fixture",
        "split": "fixture-v1",
        "seed": 17,
        "checkpoint_sha256": "a" * 64,
        "selection_config": {"rule": "fixed-fixture"},
        "feature_config": {"classification": "fixture", "projection": "fixture"},
    }


def test_schema_rejects_labels_and_extra_arrays():
    arrays = make_arrays()
    arrays["raw_labels"] = np.array([1, 2, 3])
    with pytest.raises(ValueError, match="contains labels"):
        validate_candidate_pool_arrays(arrays)
    arrays = make_arrays()
    arrays["debug_value"] = np.ones(3)
    with pytest.raises(ValueError, match="schema mismatch"):
        validate_candidate_pool_arrays(arrays)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda a: a.update(source_index=np.array([1, 1, 3])), "uniquely identify"),
        (lambda a: a.update(candidate_weight=np.array([1.0, np.nan, 1.0])), "non-finite"),
        (lambda a: a.update(classification_feature=np.ones((2, 3))), "not row-aligned"),
    ],
)
def test_schema_rejects_misalignment_duplicates_and_nonfinite(mutate, message):
    arrays = make_arrays()
    mutate(arrays)
    with pytest.raises(ValueError, match=message):
        validate_candidate_pool_arrays(arrays)


def test_write_and_load_roundtrip_checks_hashes(tmp_path):
    path = tmp_path / "candidate_pool.npz"
    metadata = write_frozen_candidate_pool(path, make_arrays(), make_provenance())
    assert metadata["labels_exported"] is False
    arrays, loaded_metadata = load_frozen_candidate_pool(path)
    assert loaded_metadata["artifact_sha256"] == metadata["artifact_sha256"]
    np.testing.assert_array_equal(arrays["source_index"], [10, 20, 30])

    arrays["risk_score"][0] = 0.7
    with pytest.raises(ValueError, match="digest mismatch"):
        # Tamper with the persisted artifact, preserving the old metadata.
        tampered = dict(make_arrays())
        tampered["risk_score"][0] = 0.7
        np.savez_compressed(path, **tampered)
        load_frozen_candidate_pool(path)


def test_report_summary_exposes_exported_candidate_count_without_labels():
    arrays = make_arrays()
    metadata = {
        "sample_count": 3,
        "artifact_sha256": "b" * 64,
        "source_index_sha256": "c" * 64,
    }
    summary = frozen_candidate_pool_report_summary(arrays, metadata)
    assert summary["sample_count"] == 3
    assert summary["candidate_count"] == 2
    assert summary["labels_exported"] is False
    assert "labels" not in summary
    with pytest.raises(ValueError, match="sample_count does not match"):
        frozen_candidate_pool_report_summary(arrays, {**metadata, "sample_count": 99})


def test_candidate_adapter_uses_selector_features_not_truth_fields():
    outputs = {
        "features": np.arange(12, dtype=np.float32).reshape(3, 4),
        "projections": np.arange(6, dtype=np.float32).reshape(3, 2),
        "head_uncertainty": np.array([0.2, 0.5, 0.9], dtype=np.float32),
        # Deliberately contradictory truth values: these must not affect output.
        "labels": np.array([99, 99, 99]),
        "raw_labels": np.array([88, 88, 88]),
        "is_known": np.array([1, 1, 1]),
    }
    kwargs = {
        "source_index": np.array([101, 102, 103]),
        "risk_score": np.array([0.2, 0.5, 0.9]),
        "detector_candidate_mask": np.array([False, True, True]),
        "cluster_candidate_mode": "detector",
        "candidate_purify": "none",
        "candidate_keep_ratio": 1.0,
    }
    first = build_frozen_candidate_pool_arrays(outputs, **kwargs)
    outputs["labels"] = np.array([-1, -1, -1])
    outputs["raw_labels"] = np.array([-1, -1, -1])
    outputs["is_known"] = np.array([0, 0, 0])
    second = build_frozen_candidate_pool_arrays(outputs, **kwargs)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    np.testing.assert_array_equal(first["candidate"], [0, 1, 1])


def test_candidate_adapter_feature_rejector_rank_preserves_candidate_count():
    outputs = {
        "features": np.eye(4, dtype=np.float32),
        "projections": np.eye(4, dtype=np.float32),
        "feature_rejector_score": np.array([0.1, 0.9, 0.2, 0.8]),
    }
    arrays = build_frozen_candidate_pool_arrays(
        outputs,
        source_index=np.arange(4),
        risk_score=np.array([0.1, 0.9, 0.2, 0.8]),
        detector_candidate_mask=np.array([True, False, True, False]),
        cluster_candidate_mode="feature_rejector_rank",
        candidate_purify="none",
        candidate_keep_ratio=1.0,
    )
    np.testing.assert_array_equal(arrays["candidate"], [0, 1, 0, 1])
    assert int(arrays["candidate"].sum()) == 2


def test_head_uncertainty_weighting_does_not_change_candidate_mask():
    outputs = {
        "features": np.eye(3, dtype=np.float32),
        "projections": np.eye(3, dtype=np.float32),
        "head_uncertainty": np.array([0.1, 0.5, 0.9], dtype=np.float32),
    }
    arrays = build_frozen_candidate_pool_arrays(
        outputs,
        source_index=np.arange(3),
        risk_score=np.array([0.1, 0.5, 0.9]),
        detector_candidate_mask=np.array([False, True, True]),
        cluster_candidate_mode="detector",
        candidate_purify="head_uncertainty_weighted",
        candidate_keep_ratio=0.5,
    )
    np.testing.assert_array_equal(arrays["candidate"], [0, 1, 1])
    assert arrays["candidate_weight"][0] == 1.0
    assert arrays["candidate_weight"][2] > arrays["candidate_weight"][1]
