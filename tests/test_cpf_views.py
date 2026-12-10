from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from novel_discovery.cpf_views import TwoViewTransform, build_cpf_simgcd_transforms


def test_two_view_transform_calls_base_independently():
    calls = []

    def base(image):
        calls.append(image)
        return torch.full((3, 2, 2), float(len(calls)))

    image = Image.new("RGB", (8, 8))
    views = TwoViewTransform(base)(image)

    assert len(calls) == 2
    assert views[0].shape == views[1].shape == (3, 2, 2)
    assert not torch.equal(views[0], views[1])


def test_two_view_transform_rejects_non_two_view_contract():
    with pytest.raises(ValueError, match="exactly two"):
        TwoViewTransform(transforms.ToTensor(), n_views=1)


def test_pinned_default_transforms_match_cifar100_224_contract():
    train_transform, eval_transform = build_cpf_simgcd_transforms(224)
    train_ops = train_transform.transforms
    eval_ops = eval_transform.transforms

    assert isinstance(train_ops[0], transforms.Resize)
    assert train_ops[0].size == 256  # int(224 / 0.875)
    assert train_ops[0].interpolation == InterpolationMode.BICUBIC
    assert isinstance(train_ops[1], transforms.RandomCrop)
    assert train_ops[1].size == (224, 224)
    assert isinstance(train_ops[2], transforms.RandomHorizontalFlip)
    assert train_ops[2].p == 0.5
    assert isinstance(train_ops[3], transforms.ColorJitter)
    # Upstream calls ColorJitter() with no arguments; torchvision's defaults
    # disable all four jitter operations (they are not the usual SimCLR values).
    assert train_ops[3].brightness is None
    assert train_ops[3].contrast is None
    assert train_ops[3].saturation is None
    assert train_ops[3].hue is None
    assert isinstance(eval_ops[1], transforms.CenterCrop)
    assert eval_ops[1].size == (224, 224)
    assert isinstance(train_ops[-1], transforms.Normalize)
    assert tuple(train_ops[-1].mean) == (0.485, 0.456, 0.406)
    assert tuple(train_ops[-1].std) == (0.229, 0.224, 0.225)


def test_cifar_like_synthetic_image_produces_finite_two_views_without_data_access():
    # A deterministic synthetic image exercises the production transform path;
    # it does not instantiate CIFAR or touch a dataset directory.
    pixels = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    image = Image.fromarray(pixels)
    train_transform, eval_transform = build_cpf_simgcd_transforms()
    views = TwoViewTransform(train_transform)(image)
    eval_image = eval_transform(image)

    assert len(views) == 2
    assert all(view.shape == (3, 224, 224) for view in views)
    assert all(torch.isfinite(view).all() for view in views)
    assert eval_image.shape == (3, 224, 224)
    assert torch.isfinite(eval_image).all()
