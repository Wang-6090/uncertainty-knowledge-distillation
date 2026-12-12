from __future__ import annotations

import torch
import numpy as np
import pytest
import train as train_module

from novel_discovery.pipeline import run_discovery, unpack_discovery_training_batch
from novel_discovery.data import TwoViewDataset
from train import (
    discover,
    parse_args,
    student_checkpoint_training_provenance,
    validate_auto_k_checkpoint_provenance,
)


def make_batch():
    first = torch.zeros(2, 3, 8, 8)
    second = torch.ones(2, 3, 8, 8)
    labels = torch.tensor([0, 0])
    raw_labels = torch.tensor([4, 17])
    is_known = torch.tensor([1, 0])
    return first, second, labels, raw_labels, is_known


def test_discovery_training_batch_hides_labels_by_default():
    batch = make_batch()
    first, second, _, raw_labels, is_known = batch

    parsed = unpack_discovery_training_batch(batch)

    assert parsed[0] is first
    assert parsed[1] is second
    assert parsed[2] is None
    assert parsed[3] is None
    assert raw_labels is not None and is_known is not None


def test_discovery_training_batch_exposes_labels_only_when_explicitly_enabled():
    batch = make_batch()
    first, second, _, raw_labels, is_known = batch

    parsed = unpack_discovery_training_batch(
        batch, allow_label_diagnostics=True
    )

    assert parsed[0] is first
    assert parsed[1] is second
    assert parsed[2] is raw_labels
    assert parsed[3] is is_known


def test_two_view_discovery_batch_needs_no_label_metadata():
    first, second, *_ = make_batch()

    parsed = unpack_discovery_training_batch((first, second))

    assert parsed[0] is first
    assert parsed[1] is second
    assert parsed[2] is None
    assert parsed[3] is None


def test_two_view_dataset_drops_metadata_by_default():
    class OneSample:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return torch.zeros(3, 8, 8), 0, 17, 0, index

    unlabeled_views = TwoViewDataset(OneSample())
    diagnostic_views = TwoViewDataset(OneSample(), include_metadata=True)

    assert len(unlabeled_views[0]) == 2
    assert len(diagnostic_views[0]) == 5


def test_student_cli_disables_discovery_label_diagnostics_by_default():
    args = parse_args(["train_student"])
    assert args.allow_discovery_label_diagnostics is False


def test_student_cli_requires_explicit_opt_in_for_label_diagnostics():
    args = parse_args(["train_student", "--allow-discovery-label-diagnostics"])
    assert args.allow_discovery_label_diagnostics is True


def test_auto_k_does_not_depend_on_true_novel_count():
    outputs = {
        "entropy": [0.1, 0.2, 2.0, 2.2],
        "epistemic": [0.0] * 4,
        "aleatoric": [0.0] * 4,
        "probs": [[0.9, 0.1], [0.8, 0.2], [0.5, 0.5], [0.4, 0.6]],
        "logits": [[2.0, 0.0], [1.5, 0.0], [0.1, 0.2], [0.2, 0.1]],
        "features": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]],
        "projections": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]],
        "labels": [0, 1, -1, -1],
        "raw_labels": [0, 1, 10, 11],
        "is_known": [1, 1, 0, 0],
    }
    outputs = {key: np.asarray(value) for key, value in outputs.items()}

    auto_without_count, _, _, detail_without_count = run_discovery(
        outputs,
        threshold=1.0,
        score_mode="entropy_only",
        cluster_k="auto",
    )
    auto_with_count, _, _, detail_with_count = run_discovery(
        outputs,
        threshold=1.0,
        num_novel=2,
        score_mode="entropy_only",
        cluster_k="auto",
    )

    assert auto_without_count["cluster_k"] is not None
    assert auto_without_count["cluster_k"] == auto_with_count["cluster_k"]
    assert detail_without_count["pred_cluster"] is not None
    assert detail_with_count["pred_cluster"] is not None
    assert detail_without_count["pred_cluster"].tolist() == detail_with_count[
        "pred_cluster"
    ].tolist()


def test_auto_k_decision_does_not_depend_on_true_novel_label_identity():
    outputs = {
        "entropy": np.asarray([0.1, 0.2, 2.0, 2.2]),
        "epistemic": np.zeros(4),
        "aleatoric": np.zeros(4),
        "probs": np.asarray(
            [[0.9, 0.1], [0.8, 0.2], [0.5, 0.5], [0.4, 0.6]]
        ),
        "logits": np.asarray(
            [[2.0, 0.0], [1.5, 0.0], [0.1, 0.2], [0.2, 0.1]]
        ),
        "features": np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]]
        ),
        "projections": np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]]
        ),
        "labels": np.asarray([0, 1, -1, -1]),
        "raw_labels": np.asarray([0, 1, 10, 11]),
        "is_known": np.asarray([1, 1, 0, 0]),
    }
    relabeled_outputs = {key: value.copy() for key, value in outputs.items()}
    relabeled_outputs["raw_labels"][2:] = [97, -13]

    result, _, _, detail = run_discovery(
        outputs,
        threshold=1.0,
        score_mode="entropy_only",
        cluster_k="auto",
    )
    relabeled_result, _, _, relabeled_detail = run_discovery(
        relabeled_outputs,
        threshold=1.0,
        score_mode="entropy_only",
        cluster_k="auto",
    )

    assert result["cluster_k"] == relabeled_result["cluster_k"]
    assert detail["pred_cluster"].tolist() == relabeled_detail[
        "pred_cluster"
    ].tolist()


@pytest.mark.parametrize("cluster_feature", ["novel", "unified_pca"])
def test_auto_k_rejects_features_from_preset_novel_head(cluster_feature):
    outputs = {
        "entropy": np.asarray([0.1, 0.2, 2.0, 2.2]),
        "epistemic": np.zeros(4),
        "aleatoric": np.zeros(4),
        "probs": np.asarray([[0.9, 0.1], [0.8, 0.2], [0.5, 0.5], [0.4, 0.6]]),
        "logits": np.asarray([[2.0, 0.0], [1.5, 0.0], [0.1, 0.2], [0.2, 0.1]]),
        "features": np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]]),
        "projections": np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]]),
        "novel_probs": np.ones((4, 3), dtype=np.float32) / 3,
        "unified_probs": np.ones((4, 5), dtype=np.float32) / 5,
        "labels": np.asarray([0, 1, -1, -1]),
        "raw_labels": np.asarray([0, 1, 10, 11]),
        "is_known": np.asarray([1, 1, 0, 0]),
    }

    with pytest.raises(ValueError, match="K-free Auto-K"):
        run_discovery(
            outputs,
            threshold=1.0,
            cluster_k="auto",
            cluster_feature=cluster_feature,
        )


@pytest.mark.parametrize(
    "score_mode",
    [
        "novel_msp",
        "novel_entropy",
        "unified_novel_mass",
        "classwise_unified_novel_mass",
        "normalized_unified_novel_mass_entropy",
    ],
)
def test_auto_k_rejects_novel_head_derived_detection_scores(score_mode):
    with pytest.raises(ValueError, match="novel-head-derived score modes"):
        run_discovery(
            {},
            threshold=1.0,
            score_mode=score_mode,
            cluster_k="auto",
        )


def test_discover_cli_rejects_auto_k_with_novel_head_before_data_loading():
    args = parse_args(
        ["discover", "--cluster-k", "auto", "--cluster-feature", "novel"]
    )

    with pytest.raises(ValueError, match="K-free Auto-K"):
        discover(args)


def test_discover_cli_rejects_auto_score_selection_with_external_novel_head():
    args = parse_args(
        [
            "discover",
            "--cluster-k",
            "auto",
            "--score-mode",
            "auto",
            "--novel-head-ckpt",
            "external-novel-head.pt",
        ]
    )

    with pytest.raises(ValueError, match="automatically select a discovery score"):
        discover(args)


def test_discover_cli_rejects_auto_calibration_with_external_novel_head():
    args = parse_args(
        [
            "discover",
            "--cluster-k",
            "auto",
            "--auto-calibrate-score",
            "--novel-head-ckpt",
            "external-novel-head.pt",
        ]
    )

    with pytest.raises(ValueError, match="automatically select a discovery score"):
        discover(args)


def test_auto_k_rejects_joint_novel_head_checkpoint_but_oracle_allows_diagnostic():
    checkpoint = {"joint_novel_head": {"prototypes": torch.zeros(3, 5)}}

    with pytest.raises(ValueError, match="jointly trained"):
        validate_auto_k_checkpoint_provenance("auto", checkpoint)
    oracle = validate_auto_k_checkpoint_provenance("oracle", checkpoint)
    assert oracle["reason"] == "explicit_oracle_k_diagnostic"
    validate_auto_k_checkpoint_provenance(
        "auto", {"joint_novel_head": None}, {"joint_discovery": False}
    )


def test_auto_k_requires_explicit_negative_joint_discovery_provenance():
    with pytest.raises(ValueError, match="Cannot verify K-free"):
        validate_auto_k_checkpoint_provenance(
            "auto", {"joint_novel_head": None}
        )
    with pytest.raises(ValueError, match="Cannot verify K-free"):
        validate_auto_k_checkpoint_provenance(
            "auto", {"joint_novel_head": None}, {"command": "train_student"}
        )
    provenance_result = validate_auto_k_checkpoint_provenance(
        "auto", {"joint_novel_head": None}, {"joint_discovery": False}
    )
    assert provenance_result["eligible"] is True
    oracle_result = validate_auto_k_checkpoint_provenance(
        "oracle", {"joint_novel_head": None}
    )
    assert oracle_result["reason"] == "explicit_oracle_k_diagnostic"


def test_discover_auto_k_fails_closed_before_dataset_construction(
    tmp_path, monkeypatch
):
    checkpoint_path = tmp_path / "student.pt"
    checkpoint_path.write_bytes(b"synthetic checkpoint placeholder")
    args = parse_args(
        [
            "discover",
            "--dataset",
            "toy",
            "--student-ckpt",
            str(checkpoint_path),
            "--work-dir",
            str(tmp_path),
            "--cluster-k",
            "auto",
            "--cluster-feature",
            "projection_pca",
        ]
    )
    dataset_build_called = False

    def should_not_build_dataset(_args):
        nonlocal dataset_build_called
        dataset_build_called = True
        raise AssertionError("dataset construction must follow provenance validation")

    monkeypatch.setattr(train_module.torch, "load", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        train_module, "build_bundle_from_args", should_not_build_dataset
    )

    with pytest.raises(ValueError, match="Cannot verify K-free"):
        discover(args)
    assert dataset_build_called is False


def test_student_checkpoint_provenance_records_k_free_training_path():
    args = parse_args(["train_student"])
    provenance = student_checkpoint_training_provenance(args, known_class_count=60)

    assert provenance == {
        "joint_discovery": False,
        "joint_num_novel": None,
        "known_class_count": 60,
        "novel_k_free_representation_claim": True,
    }
    result = validate_auto_k_checkpoint_provenance(
        "auto", {"training_provenance": provenance, "joint_novel_head": None}
    )
    assert result["eligible"] is True


def test_auto_k_rejects_joint_training_provenance_even_without_head_payload():
    checkpoint = {
        "training_provenance": {"joint_discovery": True},
        "joint_novel_head": None,
    }

    with pytest.raises(ValueError, match="jointly trained"):
        validate_auto_k_checkpoint_provenance("auto", checkpoint)
