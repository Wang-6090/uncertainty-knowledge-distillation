import pytest
import random

import numpy as np
import torch

from scripts.run_dinov1_frozen_teacher_screen import (
    SEED,
    SPLIT,
    candidate_gates,
    capture_rng_state,
    restore_rng_state,
    validate_known_dataset_metadata,
    validate_protocol_record,
    validate_split_record,
)


def test_rng_checkpoint_restores_python_numpy_torch_and_loader_streams():
    original_generator = torch.Generator()
    original_state = capture_rng_state(original_generator)
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    loader_generator = torch.Generator().manual_seed(9876)
    state = capture_rng_state(loader_generator)

    expected = (random.random(), float(np.random.random()), torch.rand(3), torch.rand(3, generator=loader_generator))
    restore_rng_state(state, loader_generator)
    actual = (random.random(), float(np.random.random()), torch.rand(3), torch.rand(3, generator=loader_generator))

    assert actual[:2] == expected[:2]
    assert torch.equal(actual[2], expected[2])
    assert torch.equal(actual[3], expected[3])
    restore_rng_state(original_state, original_generator)


def _metrics(*, accuracy=0.70, nll=1.0, within=0.20, scatter=0.40, purity=0.60, hit=0.90):
    return {
        "accuracy": accuracy,
        "nll": nll,
        "geometry": {
            "normalized_within_cosine_distance_mean": within,
            "normalized_between_total_scatter_ratio": scatter,
        },
        "neighbors": {"macro_purity_at_5": purity, "hit_at_5": hit},
    }


def _valid_split():
    known = list(range(60))
    novel = list(range(60, 100))
    return {
        "protocol": "semantic_hard",
        "metadata": {"seed": SEED},
        "known_classes": known,
        "novel_classes": novel,
    }


def test_candidate_gates_accept_registered_inclusive_boundaries():
    control = _metrics()
    candidate = _metrics(
        accuracy=0.71, nll=1.02, within=0.22, scatter=0.38, purity=0.58, hit=0.88
    )
    assert all(candidate_gates(candidate, control).values())


@pytest.mark.parametrize(
    "candidate,failed_gate",
    [
        (_metrics(accuracy=0.7099), "accuracy_improves_at_least_1pp"),
        (_metrics(accuracy=0.71, nll=1.0201), "nll_delta_at_most_0_02"),
        (_metrics(accuracy=0.71, within=0.2201), "within_regression_at_most_0_02"),
        (_metrics(accuracy=0.71, scatter=0.3799), "scatter_drop_at_most_0_02"),
        (_metrics(accuracy=0.71, purity=0.5799), "macro_purity_at_5_regression_at_most_0_02"),
        (_metrics(accuracy=0.71, hit=0.8799), "hit_at_5_regression_at_most_0_02"),
    ],
)
def test_each_candidate_gate_can_veto_promotion(candidate, failed_gate):
    gates = candidate_gates(candidate, _metrics())
    assert not gates[failed_gate]
    assert not all(gates.values())


def test_split_validator_requires_exact_seeded_partition():
    known, novel = validate_split_record(_valid_split())
    assert len(known) == 60 and len(novel) == 40

    malformed = _valid_split()
    malformed["novel_classes"][-1] = malformed["known_classes"][0]
    with pytest.raises(ValueError, match="seed 2193"):
        validate_split_record(malformed)


def test_known_only_label_mapping_and_500_per_class_are_checked():
    targets = [label for label in range(100) for _ in range(500)]
    known = list(range(60))
    allowed = [index for index, label in enumerate(targets) if label in set(known)]
    mapping = {label: index for index, label in enumerate(known)}
    validate_known_dataset_metadata(targets, allowed, known, mapping)

    with pytest.raises(ValueError, match="mapping"):
        validate_known_dataset_metadata(targets, allowed, known, {**mapping, 0: 59})
    with pytest.raises(ValueError, match="known-only"):
        validate_known_dataset_metadata(targets, allowed + [30000], known, mapping)


def test_protocol_validator_requires_current_candidate_provenance():
    provenance = {"dino_source_commit": "pinned"}
    record = {
        "status": "registered_before_split_generation",
        "purpose": "known-only DINO-v1 frozen-feature teacher package screen",
        "seed": SEED,
        "split_path": str(SPLIT),
        "known_train_samples": 27000,
        "known_validation_samples": 3000,
        "unknown_test_dataset_constructed": False,
        "unknown_test_metrics_used_for_selection": False,
        "provenance": provenance,
        "candidate": {
            "backbone": "DINO-v1 ViT-S/16",
            "frozen_backbone": True,
            "trainable_head": "Linear(384, 60)",
        },
        "control": {"backbone": "resnet34"},
        "gate": {"accuracy_delta_min": 0.01},
    }
    validate_protocol_record(record, provenance)
    record["seed"] = 2192
    with pytest.raises(ValueError, match="registration"):
        validate_protocol_record(record, provenance)
