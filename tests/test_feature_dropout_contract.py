"""Data-free checks for opt-in training/MC feature-dropout consistency."""

import pytest
import torch
from torch import nn

from novel_discovery import models
from novel_discovery.pipeline import teacher_kd_uncertainty
from train import load_checkpoint, parse_args, save_checkpoint


class FeatureEncoder(nn.Module):
    out_dim = 8

    def forward(self, values):
        return values


@pytest.fixture
def make_model(monkeypatch):
    monkeypatch.setattr(models, "ResNetBackbone", lambda *a, **kw: FeatureEncoder())

    def make(enabled=False, probability=0.5, rejection_dim=0):
        torch.manual_seed(42)
        return models.build_model(
            3, proj_dim=4, dropout=probability,
            training_feature_dropout=enabled, rejection_feature_dim=rejection_dim,
        )
    return make


def test_historical_default_keeps_ordinary_training_deterministic(make_model):
    model = make_model().train()
    values = torch.ones(32, 8)
    state = torch.random.get_rng_state().clone()
    assert torch.equal(model(values)["features"], values)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("rejection_dim", [0, 4])
def test_opt_in_training_dropout_is_active_and_eval_stays_deterministic(make_model, rejection_dim):
    model = make_model(True, rejection_dim=rejection_dim).train()
    values = torch.ones(32, 8)
    first = model(values)
    second = model(values)
    assert not torch.equal(first["features"], second["features"])
    assert set(first["features"].unique().tolist()) == {0., 2.}
    model.eval()
    assert torch.equal(model(values)["features"], values)
    assert torch.equal(model(values)["logits"], model(values)["logits"])


def test_explicit_false_can_force_a_deterministic_train_forward(make_model):
    model = make_model(True).train()
    values = torch.ones(32, 8)
    assert torch.equal(model(values, stochastic=False)["features"], values)


@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_mc_works_in_eval_mode_for_both_recipes(make_model, enabled):
    model = make_model(enabled).eval()
    values = torch.ones(32, 8)
    first = model(values, stochastic=True)["features"]
    second = model(values, stochastic=True)["features"]
    assert not torch.equal(first, second)
    stats = model.mc_predict(values, mc_samples=4)
    assert torch.isfinite(stats["epistemic"]).all()
    assert (stats["epistemic"] >= 0).all()
    assert not model.training


def test_training_dropout_retains_classifier_and_encoder_gradients(make_model):
    model = make_model(True).train()
    values = torch.randn(32, 8, requires_grad=True)
    nn.functional.cross_entropy(model(values)["logits"], torch.zeros(32, dtype=torch.long)).backward()
    assert torch.isfinite(values.grad).all() and values.grad.abs().sum() > 0
    assert model.classifier.weight.grad.abs().sum() > 0


def test_teacher_mc_preserves_rng_and_deterministic_logits(make_model):
    model = make_model(True).eval()
    values = torch.randn(32, 8)
    expected = model(values)["logits"].detach()
    state = torch.random.get_rng_state().clone()
    _, logits, uncertainty = teacher_kd_uncertainty(
        model, values, source="mc_epistemic", mc_samples=4, logits_source="deterministic",
    )
    assert torch.equal(logits, expected)
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.isfinite(uncertainty).all()


def test_checkpoint_restores_teacher_training_mode_independently_of_student_cli(make_model, tmp_path):
    original = make_model(True)
    path = tmp_path / "teacher.pt"
    save_checkpoint(original, path)
    target = make_model(False)
    load_checkpoint(target, path, "cpu")
    assert target.training_feature_dropout is True
    original.eval()
    target.eval()
    values = torch.randn(32, 8)
    assert torch.equal(original(values)["logits"], target(values)["logits"])


def test_legacy_checkpoint_remains_mc_only_even_with_opt_in_constructor(make_model, tmp_path):
    original = make_model(False)
    path = tmp_path / "legacy.pt"
    torch.save({"model": original.state_dict()}, path)
    target = make_model(True)
    load_checkpoint(target, path, "cpu")
    assert target.training_feature_dropout is False
    assert set(original.state_dict()) == set(target.state_dict())


def test_checkpoint_rejects_different_dropout_probability(make_model, tmp_path):
    path = tmp_path / "teacher.pt"
    save_checkpoint(make_model(True), path)
    with pytest.raises(ValueError, match="probability"):
        load_checkpoint(make_model(False, probability=0.2), path, "cpu")


def test_checkpoint_rejects_non_boolean_dropout_mode(make_model, tmp_path):
    path = tmp_path / "invalid.pt"
    model = make_model()
    torch.save({"model": model.state_dict(),
                "feature_dropout": {"training_enabled": "false", "p": 0.5}}, path)
    with pytest.raises(ValueError, match="metadata"):
        load_checkpoint(model, path, "cpu")


@pytest.mark.parametrize("command", ["train_teacher", "train_student", "discover"])
def test_cli_mode_is_explicit_and_legacy_by_default(command):
    assert parse_args([command]).training_feature_dropout is False
    assert parse_args([command, "--training-feature-dropout"]).training_feature_dropout is True


def test_opt_in_with_real_resnet_backpropagates_and_mc_does_not_update_batchnorm():
    """Identity-encoder contract checks alone do not test the actual backbone."""
    original_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng():
            torch.manual_seed(20261216)
            model = models.build_model(3, pretrained=False, training_feature_dropout=True)
            model.train()
            images = torch.randn(4, 3, 64, 64)
            loss = nn.functional.cross_entropy(model(images)["logits"], torch.tensor([0, 1, 2, 0]))
            loss.backward()
            gradient = next(model.encoder.parameters()).grad
            assert gradient is not None and torch.isfinite(gradient).all()
            assert gradient.abs().sum() > 0
            model.eval()
            bn_before = {
                name: value.clone() for name, value in model.named_buffers()
                if "running_" in name or "num_batches_tracked" in name
            }
            with torch.no_grad():
                first = model(images)["logits"]
                second = model(images)["logits"]
                stats = model.mc_predict(images, mc_samples=4)
            assert torch.equal(first, second)
            assert torch.isfinite(stats["epistemic"]).all()
            assert all(torch.equal(value, dict(model.named_buffers())[name])
                       for name, value in bn_before.items())
    finally:
        torch.set_num_threads(original_threads)


def test_switch_does_not_change_initialization_or_zero_dropout_updates(make_model):
    baseline = make_model(False, probability=0.0).train()
    treatment = make_model(True, probability=0.0).train()
    assert all(torch.equal(value, treatment.state_dict()[key])
               for key, value in baseline.state_dict().items())
    values = torch.arange(256, dtype=torch.float32).reshape(32, 8) / 256
    targets = torch.arange(32) % 3
    for model in (baseline, treatment):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss = nn.functional.cross_entropy(model(values)["logits"], targets)
        loss.backward()
        optimizer.step()
    assert all(torch.equal(value, treatment.state_dict()[key])
               for key, value in baseline.state_dict().items())
