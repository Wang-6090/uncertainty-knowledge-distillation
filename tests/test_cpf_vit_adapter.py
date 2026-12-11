from pathlib import Path
import sys

import pytest
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from novel_discovery.cpf_vit_adapter import DinoCpfFeatureAdapter


class SyntheticTokenBackbone(nn.Module):
    def __init__(self, dim=24, blocks=3, patches=5):
        super().__init__()
        self.dim = dim
        self.patches = patches
        self.blocks = nn.ModuleList([nn.Linear(dim, dim) for _ in range(blocks)])
        self.input_projection = nn.Linear(3, dim)

    def get_intermediate_layers(self, images, n=1):
        batch = images.shape[0]
        pooled = images.mean(dim=(2, 3))
        value = self.input_projection(pooled).unsqueeze(1)
        tokens = value.expand(batch, self.patches + 1, self.dim)
        for block in self.blocks:
            tokens = block(tokens)
        return [tokens]


def make_adapter(use_cpf=True, **kwargs):
    return DinoCpfFeatureAdapter(
        SyntheticTokenBackbone(),
        dim=24,
        use_cpf=use_cpf,
        num_primitives=4,
        num_heads=4,
        **kwargs,
    )


def test_no_cpf_arm_uses_same_cls_plus_patch_mean_readout():
    adapter = make_adapter(use_cpf=False).eval()
    images = torch.randn(2, 3, 16, 16)

    with torch.no_grad():
        tokens = adapter.extract_tokens(images)
        features = adapter(images)

    assert tokens.shape == (2, 6, 24)
    assert torch.equal(features, tokens[:, 0] + tokens[:, 1:].mean(dim=1))


def test_cpf_and_control_feature_interfaces_have_matching_shapes():
    images = torch.randn(2, 3, 16, 16)
    cpf_features = make_adapter(use_cpf=True)(images)
    control_features = make_adapter(use_cpf=False)(images)

    assert cpf_features.shape == control_features.shape == (2, 24)
    assert torch.isfinite(cpf_features).all()
    assert torch.isfinite(control_features).all()


def test_pair_can_share_identical_backbone_initialization():
    source_backbone = SyntheticTokenBackbone()
    cpf_arm = DinoCpfFeatureAdapter(
        SyntheticTokenBackbone(), dim=24, use_cpf=True,
        num_primitives=4, num_heads=4,
    )
    control_arm = DinoCpfFeatureAdapter(
        SyntheticTokenBackbone(), dim=24, use_cpf=False,
    )
    cpf_arm.backbone.load_state_dict(source_backbone.state_dict(), strict=True)
    control_arm.backbone.load_state_dict(source_backbone.state_dict(), strict=True)
    assert all(
        torch.equal(cpf_arm.backbone.state_dict()[key], control_arm.backbone.state_dict()[key])
        for key in source_backbone.state_dict()
    )


def test_adapter_state_dict_round_trip_preserves_feature_output():
    original = make_adapter(use_cpf=True).eval()
    restored = make_adapter(use_cpf=True).eval()
    restored.load_state_dict(original.state_dict(), strict=True)
    images = torch.randn(2, 3, 16, 16)

    with torch.no_grad():
        assert torch.equal(original(images), restored(images))


def test_backward_reaches_cpf_and_configured_final_backbone_block():
    adapter = make_adapter(use_cpf=True, grad_from_block=2)
    images = torch.randn(2, 3, 16, 16)

    adapter(images).square().mean().backward()

    assert all(not p.requires_grad for p in adapter.backbone.input_projection.parameters())
    assert all(not p.requires_grad for block in adapter.backbone.blocks[:2] for p in block.parameters())
    assert all(p.grad is None for p in adapter.backbone.blocks[:2].parameters())
    assert all(p.grad is not None for p in adapter.backbone.blocks[2].parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.cpf.parameters())


def test_control_can_apply_same_backbone_freeze_policy_without_cpf_parameters():
    adapter = make_adapter(use_cpf=False, grad_from_block=1)

    assert adapter.cpf is None
    assert not any(name.startswith("cpf.") for name, _ in adapter.named_parameters())
    assert all(not p.requires_grad for p in adapter.backbone.blocks[0].parameters())
    assert all(p.requires_grad for block in adapter.backbone.blocks[1:] for p in block.parameters())


@pytest.mark.parametrize("grad_from_block", [-1, 3])
def test_invalid_grad_from_block_is_rejected(grad_from_block):
    with pytest.raises(ValueError, match="grad_from_block"):
        make_adapter(grad_from_block=grad_from_block)


def test_invalid_intermediate_token_contract_is_rejected():
    class BadBackbone(nn.Module):
        def get_intermediate_layers(self, images, n=1):
            return [torch.randn(images.shape[0], 5, 12)]

    adapter = DinoCpfFeatureAdapter(BadBackbone(), dim=24, use_cpf=False)
    with pytest.raises(ValueError, match="token dim"):
        adapter(torch.randn(2, 3, 16, 16))
