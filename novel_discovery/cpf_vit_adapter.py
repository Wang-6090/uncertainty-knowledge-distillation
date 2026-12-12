"""Isolated DINOv1 ViT token adapter for CPF feasibility experiments.

This module does not load weights, datasets, or training objectives. Callers
inject a DINO-compatible backbone exposing ``get_intermediate_layers``. The
CPF and no-CPF arms share exactly the same token extraction and global readout
(``CLS + mean(patches)``); the only representational difference is whether the
patch tokens pass through :class:`CompositionalPrimitiveField`.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from .compositional_primitive_field import CompositionalPrimitiveField


class DinoCpfFeatureAdapter(nn.Module):
    """Return one global feature vector from a DINO-style ViT.

    ``backbone`` must return one ``[batch, 1 + patches, dim]`` tensor from
    ``get_intermediate_layers(images, n=1)``. A configured ``grad_from_block``
    follows the official CPF SimGCD convention: freeze all backbone parameters
    then unfreeze blocks with index greater than or equal to that value. The
    default ``None`` leaves the backbone's existing trainability unchanged.

    This feature adapter intentionally does not implement the SimGCD projector,
    losses, data protocol, checkpoint provenance, or discovery pipeline.
    """

    def __init__(
        self,
        backbone: nn.Module,
        dim: int = 768,
        use_cpf: bool = True,
        num_primitives: int = 16,
        num_heads: int = 16,
        mlp_ratio: float = 2.0,
        grad_from_block: Optional[int] = None,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.backbone = backbone
        self.dim = int(dim)
        self.use_cpf = bool(use_cpf)
        self.cpf = (
            CompositionalPrimitiveField(
                dim=self.dim,
                num_primitives=num_primitives,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
            )
            if self.use_cpf
            else None
        )
        if grad_from_block is not None:
            self.configure_grad_from_block(grad_from_block)

    def configure_grad_from_block(self, grad_from_block: int) -> None:
        """Apply the official CPF fine-tuning policy to transformer blocks."""
        blocks = getattr(self.backbone, "blocks", None)
        if blocks is None or len(blocks) == 0:
            raise ValueError("backbone must expose a non-empty 'blocks' sequence")
        if not 0 <= int(grad_from_block) < len(blocks):
            raise ValueError(
                f"grad_from_block must be in [0, {len(blocks) - 1}], "
                f"got {grad_from_block}"
            )
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for block in blocks[int(grad_from_block) :]:
            for parameter in block.parameters():
                parameter.requires_grad_(True)

    def extract_tokens(self, images: Tensor) -> Tensor:
        if images.ndim != 4:
            raise ValueError(
                f"images must have shape [batch, channels, height, width], got {tuple(images.shape)}"
            )
        outputs = self.backbone.get_intermediate_layers(images, n=1)
        if not isinstance(outputs, (tuple, list)) or len(outputs) != 1:
            raise ValueError("backbone must return exactly one intermediate token tensor")
        tokens = outputs[0]
        if not isinstance(tokens, Tensor) or tokens.ndim != 3:
            raise ValueError("intermediate tokens must be a [batch, sequence, dim] tensor")
        if tokens.shape[1] < 2:
            raise ValueError("intermediate tokens must contain CLS and at least one patch")
        if tokens.shape[2] != self.dim:
            raise ValueError(f"expected token dim {self.dim}, got {tokens.shape[2]}")
        return tokens

    def forward(self, images: Tensor) -> Tensor:
        tokens = self.extract_tokens(images)
        cls_token, patch_tokens = tokens[:, 0], tokens[:, 1:]
        if self.cpf is not None:
            patch_tokens = self.cpf(patch_tokens)
        return cls_token + patch_tokens.mean(dim=1)
