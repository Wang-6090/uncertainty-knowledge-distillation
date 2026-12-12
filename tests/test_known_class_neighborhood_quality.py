import numpy as np
import pytest

from scripts.audit_known_class_neighborhood_quality import neighborhood_metrics, ordered_neighbor_labels


def test_neighborhood_metrics_reports_purity_and_class_balanced_recall():
    neighbor_labels = np.array([
        [0, 0, 1, 1, 0, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ])
    labels = np.array([0, 0, 1, 1])
    result = neighborhood_metrics(neighbor_labels, labels)
    assert result["count"] == 4
    assert result["purity_at_1"] == 0.5
    assert result["purity_at_5"] == pytest.approx(0.55)
    assert result["hit_at_5"] == 0.75
    assert result["macro_purity_at_5"] == pytest.approx(0.55)
    assert result["reciprocal_rank_within_k"] == pytest.approx(0.625)


def test_ordered_neighbor_labels_uses_cosine_similarity_order():
    query = np.array([[1.0, 0.0], [0.0, 1.0]])
    bank = np.array([[0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]])
    labels = np.array([4, 5, 6])
    actual = ordered_neighbor_labels(query, bank, labels, k=2, batch_size=1)
    np.testing.assert_array_equal(actual, np.array([[4, 5], [5, 4]]))


@pytest.mark.parametrize(
    "neighbors,labels",
    [
        (np.empty((0, 1), dtype=int), np.empty((0,), dtype=int)),
        (np.empty((1, 0), dtype=int), np.array([0])),
        (np.array([[0]]), np.array([-1])),
    ],
)
def test_neighborhood_metrics_rejects_invalid_inputs(neighbors, labels):
    with pytest.raises(ValueError):
        neighborhood_metrics(neighbors, labels)
