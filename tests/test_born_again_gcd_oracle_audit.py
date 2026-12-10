import numpy as np
from sklearn.datasets import make_blobs

from scripts.run_born_again_oracle_novel_cluster_audit import oracle_novel_clustering


def test_oracle_clustering_is_invariant_to_known_rows():
    novel, labels = make_blobs(
        n_samples=120,
        centers=4,
        n_features=8,
        cluster_std=0.35,
        random_state=17,
    )
    known_a = np.full((25, 8), 1.0e5, dtype=np.float32)
    known_b = np.full((25, 8), -1.0e5, dtype=np.float32)
    known_mask = np.r_[np.zeros(len(novel), dtype=bool), np.ones(25, dtype=bool)]
    raw_labels = np.r_[labels, np.arange(25) + 100]
    metrics_a, details_a = oracle_novel_clustering(
        np.vstack([novel, known_a]), known_mask, raw_labels, num_novel=4
    )
    metrics_b, details_b = oracle_novel_clustering(
        np.vstack([novel, known_b]), known_mask, raw_labels, num_novel=4
    )
    assert metrics_a == metrics_b
    assert details_a == details_b
    assert details_a["sample_count"] == 120
    assert details_a["class_samples_min"] == details_a["class_samples_max"] == 30


def test_oracle_clustering_uses_raw_labels_only_for_metric_scoring():
    novel, labels = make_blobs(
        n_samples=120,
        centers=4,
        n_features=8,
        cluster_std=0.35,
        random_state=23,
    )
    known_mask = np.zeros(len(novel), dtype=bool)
    labels_permuted = np.random.default_rng(1).permutation(labels)
    metrics_a, details_a = oracle_novel_clustering(
        novel, known_mask, labels, num_novel=4
    )
    metrics_b, details_b = oracle_novel_clustering(
        novel, known_mask, labels_permuted, num_novel=4
    )
    assert details_a == details_b
    assert metrics_a != metrics_b


def test_oracle_clustering_rejects_misaligned_or_incomplete_inputs():
    features = np.zeros((12, 4), dtype=np.float32)
    known_mask = np.zeros(12, dtype=bool)
    labels = np.repeat([0, 1, 2], 4)
    try:
        oracle_novel_clustering(features, known_mask[:-1], labels, num_novel=3)
    except ValueError as exc:
        assert "must align" in str(exc)
    else:
        raise AssertionError("misaligned inputs must fail closed")
    try:
        oracle_novel_clustering(features, known_mask, labels, num_novel=4)
    except ValueError as exc:
        assert "all requested classes" in str(exc)
    else:
        raise AssertionError("incomplete oracle class coverage must fail closed")
