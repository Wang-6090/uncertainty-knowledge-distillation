from pathlib import Path
import sys

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from novel_discovery.compositional_primitive_field import CompositionalPrimitiveField


def make_module(**kwargs):
    return CompositionalPrimitiveField(
        dim=48,
        num_primitives=4,
        num_heads=4,
        **kwargs,
    )


def test_output_shape_finite_and_residual_preserves_patch_layout():
    module = make_module()
    tokens = torch.randn(2, 16, 48)

    output = module(tokens)

    assert output.shape == tokens.shape
    assert torch.isfinite(output).all()
    assert torch.isfinite(output - tokens).all()


def test_assignments_are_normalized_on_their_documented_axes():
    module = make_module(return_aux=True)
    tokens = torch.randn(2, 16, 48)

    output, aux = module(tokens)

    assert output.shape == tokens.shape
    assert torch.allclose(aux["prior_assignment"].sum(dim=1), torch.ones(2, 4), atol=1e-6)
    assert torch.allclose(aux["data_assignment"].sum(dim=1), torch.ones(2, 4), atol=1e-6)
    assert torch.allclose(aux["assignment"].sum(dim=-1), torch.ones(2, 16), atol=1e-6)


def test_forward_backward_has_finite_input_and_parameter_gradients():
    module = make_module()
    tokens = torch.randn(2, 12, 48, requires_grad=True)

    module(tokens).square().mean().backward()

    assert tokens.grad is not None
    assert torch.isfinite(tokens.grad).all()
    assert tokens.grad.abs().sum() > 0
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    for name in ("prior_logit_scale", "data_logit_scale", "cross_residual_scale"):
        assert getattr(module, name).grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("tokens", "message"),
    [
        (torch.randn(2, 48), "shape"),
        (torch.randn(2, 0, 48), "at least one patch"),
        (torch.randn(2, 8, 32), "token dim"),
        (torch.ones(2, 8, 48, dtype=torch.int64), "floating-point"),
    ],
)
def test_rejects_invalid_token_inputs(tokens, message):
    with pytest.raises((TypeError, ValueError), match=message):
        make_module()(tokens)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 0},
        {"dim": 48, "num_primitives": 0},
        {"dim": 48, "num_heads": 0},
        {"dim": 48, "num_heads": 5},
        {"dim": 48, "mlp_ratio": 0},
        {"dim": 48, "eps": 0},
    ],
)
def test_rejects_invalid_module_configuration(kwargs):
    with pytest.raises(ValueError):
        CompositionalPrimitiveField(**kwargs)


def test_state_dict_round_trip_preserves_synthetic_output():
    module = make_module().eval()
    restored = make_module().eval()
    restored.load_state_dict(module.state_dict())
    tokens = torch.randn(1, 9, 48)

    with torch.no_grad():
        expected = module(tokens)
        actual = restored(tokens)

    assert torch.equal(actual, expected)
