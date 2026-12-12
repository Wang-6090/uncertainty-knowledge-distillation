import pytest
import numpy as np

from novel_discovery.data import split_known_train_selection_monitor_indices
from scripts.run_teacher_ema_student_transfer import monitor_probability_metrics


def test_known_monitor_split_is_deterministic_disjoint_and_balanced():
    labels = [class_id for class_id in range(60) for _ in range(500)]
    first = split_known_train_selection_monitor_indices(labels, seed=2197)
    second = split_known_train_selection_monitor_indices(labels, seed=2197)
    assert first == second

    train, selection, monitor = first
    assert (len(train), len(selection), len(monitor)) == (27_000, 1_500, 1_500)
    assert not (set(train) & set(selection))
    assert not (set(train) & set(monitor))
    assert not (set(selection) & set(monitor))
    assert set(train) | set(selection) | set(monitor) == set(range(len(labels)))
    for indices, expected in ((train, 450), (selection, 25), (monitor, 25)):
        counts = {class_id: 0 for class_id in range(60)}
        for index in indices:
            counts[labels[index]] += 1
        assert set(counts.values()) == {expected}


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.1])
def test_known_monitor_split_rejects_invalid_selection_fraction(fraction):
    with pytest.raises(ValueError, match="selection_fraction_of_holdout"):
        split_known_train_selection_monitor_indices([0, 0, 1, 1], 7, fraction)


def test_known_monitor_split_rejects_empty_labels():
    with pytest.raises(ValueError, match="labels must be non-empty"):
        split_known_train_selection_monitor_indices([], 7)


def test_monitor_probability_metrics_are_finite_and_fixed_bin():
    logits = np.asarray([[8.0, 0.0], [0.0, 8.0]], dtype=np.float32)
    metrics = monitor_probability_metrics(logits, np.asarray([0, 1]))
    assert metrics["samples"] == 2
    assert metrics["accuracy"] == 1.0
    assert metrics["nll"] < 0.001
    assert metrics["brier"] < 0.001
    assert metrics["ece_fixed_15_bins"] < 0.001


def test_monitor_probability_metrics_reject_misaligned_or_nonfinite_inputs():
    with pytest.raises(ValueError, match="nonempty and aligned"):
        monitor_probability_metrics(np.ones((2, 3)), np.asarray([0]))
    with pytest.raises(ValueError, match="must be finite"):
        monitor_probability_metrics(np.asarray([[np.inf, 0.0]]), np.asarray([0]))
