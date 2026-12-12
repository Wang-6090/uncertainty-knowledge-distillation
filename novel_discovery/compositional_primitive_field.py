"""Token-level compositional primitive field for GCD feasibility studies.

This is an in-repository research implementation of the CPF-GCD mechanism
described in Dai et al., "Identifying Latent Concepts and Structures for
Generalized Category Discovery" (arXiv:2607.00620). It is intentionally
standalone: it accepts patch-token tensors and is not wired into UKDNet or the
training/discovery pipeline. It was implemented from the paper's mechanism
description, not copied from the linked repository's source file.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CompositionalPrimitiveField(nn.Module):
    """Refine `[batch, patches, dim]` tokens through a low-rank primitive set.

    This module expects patch tokens only; a ViT CLS token must be removed by
    the caller. Its output has the same shape and includes a residual path.
    ``return_aux=True`` exposes assignment and attention tensors for synthetic
    diagnostics; leave it disabled in production because these tensors retain
    additional memory.
    """

    def __init__(
        self,
        dim: int,
        num_primitives: int = 16,
        num_heads: int = 16,
        mlp_ratio: float = 2.0,
        alpha_prior_init: float = 1.0,
        alpha_data_init: float = 0.01,
        gamma_init: float = 0.1,
        eps: float = 1e-6,
        return_aux: bool = False,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        if num_primitives <= 0:
            raise ValueError("num_primitives must be positive")
        if num_heads <= 0 or dim % num_heads:
            raise ValueError("num_heads must be positive and divide dim")
        if mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")
        if eps <= 0:
            raise ValueError("eps must be positive")

        self.dim = int(dim)
        self.num_primitives = int(num_primitives)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.eps = float(eps)
        self.return_aux = bool(return_aux)

        self.base_primitives = nn.Parameter(torch.empty(self.num_primitives, self.dim))
        nn.init.trunc_normal_(self.base_primitives, std=0.02)

        self.context_norm = nn.LayerNorm(self.dim)
        self.context_to_primitives = nn.Linear(2 * self.dim, self.num_primitives * self.dim)
        nn.init.normal_(self.context_to_primitives.weight, std=0.001)
        nn.init.zeros_(self.context_to_primitives.bias)

        self.token_projection = nn.Linear(self.dim, self.dim)
        nn.init.trunc_normal_(self.token_projection.weight, std=0.02)
        nn.init.zeros_(self.token_projection.bias)

        self.primitive_norm = nn.LayerNorm(self.dim)
        self.token_query = nn.Linear(self.dim, self.dim)
        self.token_key = nn.Linear(self.dim, self.dim)
        self.token_value = nn.Linear(self.dim, self.dim)
        for layer in (self.token_query, self.token_key, self.token_value):
            self._init_linear(layer)
        self.cross_residual_scale = nn.Parameter(torch.tensor(float(gamma_init)))

        self.refined_primitive_norm = nn.LayerNorm(self.dim)
        self.primitive_query = nn.Linear(self.dim, self.dim)
        self.primitive_key = nn.Linear(self.dim, self.dim)
        self.primitive_value = nn.Linear(self.dim, self.dim)
        for layer in (self.primitive_query, self.primitive_key, self.primitive_value):
            self._init_linear(layer)

        self.prior_logit_scale = nn.Parameter(torch.tensor(float(alpha_prior_init)))
        self.data_logit_scale = nn.Parameter(torch.tensor(float(alpha_data_init)))

        hidden_dim = max(1, int(self.dim * mlp_ratio))
        self.primitive_mlp = nn.Sequential(
            nn.Linear(self.dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.dim),
        )
        self._init_mlp(self.primitive_mlp)

        self.message_norm = nn.LayerNorm(self.dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(self.dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.dim),
        )
        self._init_mlp(self.token_mlp, last_std=0.001)

    @staticmethod
    def _init_linear(layer: nn.Linear, std: float = 0.02) -> None:
        nn.init.trunc_normal_(layer.weight, std=std)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)

    @classmethod
    def _init_mlp(cls, module: nn.Sequential, last_std: float = 0.02) -> None:
        cls._init_linear(module[0])
        cls._init_linear(module[2], std=last_std)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, count, _ = x.shape
        return x.reshape(batch, count, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: Tensor) -> Tensor:
        batch, _, count, _ = x.shape
        return x.transpose(1, 2).reshape(batch, count, self.dim)

    def forward(
        self,
        patch_tokens: Tensor,
        return_aux: Optional[bool] = None,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        if patch_tokens.ndim != 3:
            raise ValueError(
                "patch_tokens must have shape [batch, patches, dim], "
                f"got {tuple(patch_tokens.shape)}"
            )
        if patch_tokens.shape[1] == 0:
            raise ValueError("patch_tokens must contain at least one patch")
        if patch_tokens.shape[2] != self.dim:
            raise ValueError(f"expected token dim {self.dim}, got {patch_tokens.shape[2]}")
        if not patch_tokens.is_floating_point():
            raise TypeError("patch_tokens must have a floating-point dtype")

        batch, _, _ = patch_tokens.shape
        token_norm = self.context_norm(patch_tokens)
        context = torch.cat((token_norm.mean(dim=1), token_norm.amax(dim=1)), dim=-1)
        primitive_delta = self.context_to_primitives(context).reshape(
            batch, self.num_primitives, self.dim
        )
        primitives = self.base_primitives.unsqueeze(0) + primitive_delta

        projected_tokens = self.token_projection(token_norm)
        prior_scores = torch.matmul(projected_tokens, primitives.transpose(1, 2))
        prior_scores = prior_scores / (self.dim**0.5)
        prior_assignment = F.softmax(prior_scores, dim=1)

        primitive_state = torch.matmul(prior_assignment.transpose(1, 2), patch_tokens)
        normalized_primitives = self.primitive_norm(primitive_state)
        query = self._split_heads(self.token_query(normalized_primitives))
        key = self._split_heads(self.token_key(token_norm))
        value = self._split_heads(self.token_value(token_norm))
        cross_attention = torch.matmul(query, key.transpose(-2, -1))
        cross_attention = F.softmax(cross_attention / (self.head_dim**0.5), dim=-1)
        attended_primitives = torch.matmul(cross_attention, value)
        primitive_state = primitive_state + self.cross_residual_scale * self._merge_heads(
            attended_primitives
        )

        normalized_primitives = self.refined_primitive_norm(primitive_state)
        query = self._split_heads(self.primitive_query(normalized_primitives))
        key = self._split_heads(self.primitive_key(normalized_primitives))
        value = self._split_heads(self.primitive_value(normalized_primitives))
        primitive_attention = torch.matmul(query, key.transpose(-2, -1))
        primitive_attention = F.softmax(primitive_attention / (self.head_dim**0.5), dim=-1)
        primitive_state = torch.matmul(primitive_attention, value)
        primitive_state = self._merge_heads(primitive_state)

        data_assignment = cross_attention.mean(dim=1).transpose(1, 2)
        fused_logits = self.prior_logit_scale * prior_assignment.clamp_min(self.eps).log()
        fused_logits = fused_logits + self.data_logit_scale * data_assignment.clamp_min(self.eps).log()
        assignment = F.softmax(fused_logits, dim=-1)

        refined_primitives = self.primitive_mlp(primitive_state)
        token_message = torch.matmul(assignment, refined_primitives)
        refined_tokens = patch_tokens + self.token_mlp(self.message_norm(token_message))

        include_aux = self.return_aux if return_aux is None else bool(return_aux)
        if not include_aux:
            return refined_tokens
        return refined_tokens, {
            "prior_assignment": prior_assignment,
            "data_assignment": data_assignment,
            "assignment": assignment,
            "primitives": primitives,
            "primitive_state": primitive_state,
            "cross_attention": cross_attention,
            "primitive_attention": primitive_attention,
            "prior_logit_scale": self.prior_logit_scale,
            "data_logit_scale": self.data_logit_scale,
            "cross_residual_scale": self.cross_residual_scale,
        }
