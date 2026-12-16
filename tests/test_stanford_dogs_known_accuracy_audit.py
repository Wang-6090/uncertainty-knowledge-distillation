import numpy as np
import pytest

from scripts.audit_stanford_dogs_known_accuracy import classification_counts


def test_noncontiguous_global_ids_require_mapping_and_exclude_unknowns():
    logits = np.array([[5., 0.], [0., 5.], [5., 0.]])
    counts = classification_counts(logits, np.array([2, 5, 9]), [2, 5])
    assert counts == {"n_rows": 2, "n_correct": 2, "legacy_n_correct": 0}


def test_contiguous_ids_preserve_original_counts():
    counts = classification_counts(np.array([[5., 0.], [0., 5.]]),
                                   np.array([0, 1]), [0, 1])
    assert counts == {"n_rows": 2, "n_correct": 2, "legacy_n_correct": 2}


def test_frozen_class_order_is_used_without_resorting_columns():
    counts = classification_counts(np.array([[5., 0.], [0., 5.]]),
                                   np.array([5, 2]), [5, 2])
    assert counts["n_correct"] == 2


@pytest.mark.parametrize("mapping", [[2], [2, 2]])
def test_invalid_class_mapping_fails(mapping):
    with pytest.raises(ValueError):
        classification_counts(np.array([[5., 0.]]), np.array([2]), mapping)
