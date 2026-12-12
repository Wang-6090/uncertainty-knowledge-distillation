import pytest

from train import (
    build_model,
    build_teacher_optimizer_groups,
    parse_args,
)


def test_teacher_encoder_lr_scale_defaults_to_historical_uniform_lr():
    for command in ("train_teacher", "train_student"):
        args = parse_args([command])
        assert args.encoder_lr_scale == 1.0


@pytest.mark.parametrize("command", ["train_teacher", "train_student"])
def test_encoder_lr_scale_is_shared_and_configurable_for_teacher_and_student(command):
    args = parse_args([command, "--encoder-lr-scale", "0.1"])
    assert args.encoder_lr_scale == pytest.approx(0.1)


def test_teacher_optimizer_groups_scale_encoder_but_not_heads():
    model = build_model(
        3,
        backbone="resnet18",
        proj_dim=4,
        dropout=0.0,
        pretrained=False,
        cifar_stem=False,
        rejection_feature_dim=0,
        structure_feature_dim=0,
    )
    base_lr = 1e-3
    scale = 0.1
    groups = build_teacher_optimizer_groups(
        model, base_lr=base_lr, encoder_lr_scale=scale
    )

    encoder_ids = {id(parameter) for parameter in model.encoder.parameters()}
    group_for_parameter = {
        id(parameter): group["lr"]
        for group in groups
        for parameter in group["params"]
    }
    trainable_ids = {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }

    assert set(group_for_parameter) == trainable_ids
    assert len(group_for_parameter) == sum(
        len(group["params"]) for group in groups
    )
    assert all(group_for_parameter[key] == base_lr * scale for key in encoder_ids)
    assert all(
        group_for_parameter[key] == base_lr
        for key in trainable_ids - encoder_ids
    )


@pytest.mark.parametrize("scale", [-0.1, float("inf"), float("nan")])
def test_teacher_optimizer_rejects_invalid_encoder_lr_scale(scale):
    model = build_model(
        3,
        backbone="resnet18",
        proj_dim=4,
        dropout=0.0,
        pretrained=False,
        cifar_stem=False,
        rejection_feature_dim=0,
        structure_feature_dim=0,
    )
    with pytest.raises(ValueError, match="encoder_lr_scale"):
        build_teacher_optimizer_groups(model, base_lr=1e-3, encoder_lr_scale=scale)
