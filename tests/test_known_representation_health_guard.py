import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from novel_discovery.pipeline import evaluate_representation_geometry
from train import enforce_known_representation_health, parse_args


class FixedFeatureModel(torch.nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer("fixed_features", torch.as_tensor(features, dtype=torch.float32))

    def forward(self, images):
        return {"features": self.fixed_features[: len(images)]}


def _loader():
    images = torch.zeros(4, 1)
    labels = torch.tensor([0, 0, 1, 1])
    return DataLoader(TensorDataset(images, labels), batch_size=4)


def test_geometry_reports_healthy_nonconstant_finite_features():
    model = FixedFeatureModel([[1, 0], [0.8, 0.2], [0, 1], [0.2, 0.8]])
    result = evaluate_representation_geometry(model, _loader(), "cpu", num_classes=2)

    assert result["feature_finite"] is True
    assert result["feature_is_collapsed"] is False
    assert result["feature_raw_norm_max"] > 0.0
    assert result["feature_across_sample_std_mean"] > 0.0


@pytest.mark.parametrize(
    "features",
    [
        [[0, 0], [0, 0], [0, 0], [0, 0]],
        [[1, 2], [1, 2], [1, 2], [1, 2]],
        [[float("nan"), 0], [1, 0], [0, 1], [1, 1]],
    ],
)
def test_geometry_flags_zero_constant_or_nonfinite_features_as_collapsed(features):
    result = evaluate_representation_geometry(
        FixedFeatureModel(features), _loader(), "cpu", num_classes=2
    )

    assert result["feature_is_collapsed"] is True


@pytest.mark.parametrize("command", ["train_teacher", "train_student"])
def test_training_cli_exposes_opt_in_representation_guard(command):
    defaults = parse_args([command])
    guarded = parse_args([command, "--fail-on-collapsed-known-features"])

    assert defaults.fail_on_collapsed_known_features is False
    assert guarded.fail_on_collapsed_known_features is True


def test_representation_guard_saves_failure_record_and_stops(tmp_path):
    args = SimpleNamespace(
        fail_on_collapsed_known_features=True,
        work_dir=str(tmp_path),
        command="train_student",
        lr=1e-3,
    )
    geometry = {
        "geometry_samples": 60,
        "feature_finite": True,
        "feature_is_collapsed": True,
        "feature_raw_norm_mean": 0.0,
        "feature_raw_norm_max": 0.0,
        "feature_across_sample_std_mean": 0.0,
    }
    history = [{"epoch": 1, "validation_geometry": geometry}]

    with pytest.raises(RuntimeError, match="health check failed at epoch 1"):
        enforce_known_representation_health(args, 1, geometry, history, {
            "ce_encoder_gradient_norm_first_batch": 1.0,
        })

    report = json.loads(
        (tmp_path / "known_representation_guard_failure.json").read_text(encoding="utf-8")
    )
    assert report["status"] == "aborted_known_representation_collapse"
    assert report["failed_epoch"] == 1
    assert report["failure_reason"] == "collapsed_or_nonfinite_selection_features"
    assert report["monitor_accessed"] is False
    assert report["completed_epoch_history"] == history


def test_representation_guard_does_not_overwrite_failure_record(tmp_path):
    args = SimpleNamespace(
        fail_on_collapsed_known_features=True,
        work_dir=str(tmp_path),
        command="train_teacher",
    )
    path = tmp_path / "known_representation_guard_failure.json"
    path.write_text("preserve", encoding="utf-8")
    geometry = {
        "geometry_samples": 2,
        "feature_finite": False,
        "feature_is_collapsed": True,
    }

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        enforce_known_representation_health(args, 1, geometry, [], {
            "ce_encoder_gradient_norm_first_batch": 1.0,
        })

    assert path.read_text(encoding="utf-8") == "preserve"


@pytest.mark.parametrize("gradient_norm", [None, 0.0, float("nan")])
def test_representation_guard_stops_if_ce_gradient_is_zero_or_nonfinite(tmp_path, gradient_norm):
    args = SimpleNamespace(
        fail_on_collapsed_known_features=True,
        work_dir=str(tmp_path),
        command="train_student",
    )
    healthy_geometry = {
        "geometry_samples": 2,
        "feature_finite": True,
        "feature_is_collapsed": False,
    }

    with pytest.raises(RuntimeError, match="health check failed at epoch 1"):
        enforce_known_representation_health(
            args, 1, healthy_geometry, [],
            {"ce_encoder_gradient_norm_first_batch": gradient_norm},
        )

    report = json.loads(
        (tmp_path / "known_representation_guard_failure.json").read_text(encoding="utf-8")
    )
    assert report["failure_reason"] == "zero_or_nonfinite_first_batch_ce_encoder_gradient"
