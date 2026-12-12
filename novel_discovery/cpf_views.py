"""Isolated CPF/SimGCD two-view augmentation contract.

This mirrors ``CPF_SimGCD/data/augmentations`` at the pinned upstream revision
and its ``ContrastiveLearningViewGenerator``. It is intentionally separate
from the repository's default CIFAR transforms and dataset loaders.
"""

from __future__ import annotations

from collections.abc import Callable

from PIL import Image
from torch import Tensor
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class TwoViewTransform:
    """Apply one base image transform independently to produce two views."""

    def __init__(self, base_transform: Callable[[Image.Image], Tensor], n_views: int = 2):
        if n_views != 2:
            raise ValueError("the isolated CPF SimGCD contract requires exactly two views")
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, image: Image.Image) -> list[Tensor]:
        return [self.base_transform(image) for _ in range(self.n_views)]


def build_cpf_simgcd_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Build the pinned upstream SimGCD ImageNet-style train/eval transforms.

    Upstream sets ``crop_pct=0.875`` and ``interpolation=3`` (bicubic), then
    uses Resize(shorter_side=int(image_size/crop_pct)), RandomCrop, horizontal
    flip, default ColorJitter, ToTensor and ImageNet normalization. The returned
    training transform is a *single-view* base transform; wrap it in
    :class:`TwoViewTransform` for training. This function does not read data.
    """

    if image_size <= 0:
        raise ValueError("image_size must be positive")
    crop_pct = 0.875
    resize_size = int(image_size / crop_pct)
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_transform = transforms.Compose(
        [
            transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform
