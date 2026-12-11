"""Isolated two-view SimGCD loss composition used by the CPF reference.

This module composes the repository's existing NT-Xent and supervised
contrastive primitives and implements the remaining cross-view self-distillation
and mean-entropy terms. It does not define a model, loader, class-count policy,
or train/evaluation loop.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .losses import discovery_contrastive_loss, supervised_contrastive_loss


class SimGCDTwoViewObjective(nn.Module):
    """Compute the CPF SimGCD objective from concatenated two-view outputs.

    Inputs use the upstream ordering: all rows from view 0 followed by all rows
    from view 1. The teacher distribution is a detached copy of the same
    student's logits, matching the pinned CPF SimGCD training loop; this is not
    an EMA/independent teacher.
    """

    def __init__(
        self,
        *,
        epochs: int,
        sup_weight: float = 0.35,
        me_max_weight: float = 4.0,
        student_temp: float = 0.1,
        warmup_teacher_temp: float = 0.07,
        teacher_temp: float = 0.04,
        warmup_teacher_temp_epochs: int = 30,
        contrastive_temp: float = 1.0,
        supcon_temp: float = 0.07,
    ) -> None:
        super().__init__()
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if warmup_teacher_temp_epochs < 0 or warmup_teacher_temp_epochs > epochs:
            raise ValueError("warmup_teacher_temp_epochs must be in [0, epochs]")
        if not 0.0 <= sup_weight <= 1.0:
            raise ValueError("sup_weight must be in [0, 1]")
        if me_max_weight < 0.0:
            raise ValueError("me_max_weight must be non-negative")
        if min(student_temp, warmup_teacher_temp, teacher_temp, contrastive_temp, supcon_temp) <= 0:
            raise ValueError("all temperatures must be positive")
        self.epochs = int(epochs)
        self.sup_weight = float(sup_weight)
        self.me_max_weight = float(me_max_weight)
        self.student_temp = float(student_temp)
        self.warmup_teacher_temp = float(warmup_teacher_temp)
        self.teacher_temp = float(teacher_temp)
        self.warmup_teacher_temp_epochs = int(warmup_teacher_temp_epochs)
        self.contrastive_temp = float(contrastive_temp)
        self.supcon_temp = float(supcon_temp)

    def teacher_temperature(self, epoch: int) -> float:
        if not 0 <= int(epoch) < self.epochs:
            raise ValueError(f"epoch must be in [0, {self.epochs - 1}]")
        if self.warmup_teacher_temp_epochs == 0:
            return self.teacher_temp
        if epoch < self.warmup_teacher_temp_epochs:
            if self.warmup_teacher_temp_epochs == 1:
                return self.warmup_teacher_temp
            fraction = epoch / (self.warmup_teacher_temp_epochs - 1)
            return self.warmup_teacher_temp + fraction * (
                self.teacher_temp - self.warmup_teacher_temp
            )
        return self.teacher_temp

    def forward(
        self,
        student_logits: Tensor,
        student_projection: Tensor,
        class_labels: Tensor,
        labeled_mask: Tensor,
        *,
        epoch: int,
        return_components: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        if student_logits.ndim != 2 or student_projection.ndim != 2:
            raise ValueError("logits and projection must both be [2*batch, dim]")
        total_rows = student_logits.shape[0]
        if total_rows < 4 or total_rows % 2:
            raise ValueError("two-view objective requires an even row count >= 4")
        if student_projection.shape[0] != total_rows:
            raise ValueError("logits and projection row counts must match")
        batch = total_rows // 2
        if class_labels.ndim != 1 or class_labels.numel() != batch:
            raise ValueError("class_labels must have shape [batch]")
        if labeled_mask.ndim != 1 or labeled_mask.numel() != batch:
            raise ValueError("labeled_mask must have shape [batch]")
        if labeled_mask.dtype != torch.bool:
            raise TypeError("labeled_mask must have dtype bool")
        if not student_logits.is_floating_point() or not student_projection.is_floating_point():
            raise TypeError("student outputs must be floating point")
        if class_labels.dtype != torch.long:
            raise TypeError("class_labels must have dtype long")
        if student_logits.device != student_projection.device:
            raise ValueError("logits and projection must be on the same device")
        if class_labels.device != student_logits.device or labeled_mask.device != student_logits.device:
            raise ValueError("labels/mask and student outputs must be on the same device")
        epoch = int(epoch)
        teacher_temperature = self.teacher_temperature(epoch)

        logits_by_view = student_logits.chunk(2, dim=0)
        projection_by_view = student_projection.chunk(2, dim=0)
        labels_by_view = class_labels[labeled_mask]
        if bool(labeled_mask.any()):
            supervised_logits = torch.cat(
                [view[labeled_mask] / self.student_temp for view in logits_by_view], dim=0
            )
            supervised_labels = torch.cat([labels_by_view, labels_by_view], dim=0)
            supervised_ce = F.cross_entropy(supervised_logits, supervised_labels)
            supervised_projection = torch.cat(
                [view[labeled_mask] for view in projection_by_view], dim=0
            )
            supervised_projection_labels = torch.cat([labels_by_view, labels_by_view], dim=0)
            supervised_contrastive = supervised_contrastive_loss(
                supervised_projection,
                supervised_projection_labels,
                temperature=self.supcon_temp,
            )
        else:
            supervised_ce = student_logits.new_zeros(())
            supervised_contrastive = student_projection.new_zeros(())

        detached_teacher = student_logits.detach()
        teacher_probs = F.softmax(detached_teacher / teacher_temperature, dim=-1).chunk(2, dim=0)
        student_log_probs = F.log_softmax(student_logits / self.student_temp, dim=-1).chunk(2, dim=0)
        distillation_terms = [
            -(teacher_probs[teacher_view] * student_log_probs[student_view]).sum(dim=-1).mean()
            for teacher_view in range(2)
            for student_view in range(2)
            if student_view != teacher_view
        ]
        cluster_loss = torch.stack(distillation_terms).mean()

        mean_probs = F.softmax(student_logits / self.student_temp, dim=-1).mean(dim=0)
        mean_entropy = -(mean_probs * mean_probs.clamp_min(torch.finfo(mean_probs.dtype).tiny).log()).sum()
        me_max_loss = math.log(float(student_logits.shape[1])) - mean_entropy
        cluster_loss = cluster_loss + self.me_max_weight * me_max_loss

        unsupervised_contrastive = discovery_contrastive_loss(
            projection_by_view[0], projection_by_view[1], temperature=self.contrastive_temp
        )
        loss = (
            (1.0 - self.sup_weight) * cluster_loss
            + self.sup_weight * supervised_ce
            + (1.0 - self.sup_weight) * unsupervised_contrastive
            + self.sup_weight * supervised_contrastive
        )
        if not return_components:
            return loss
        return loss, {
            "loss": loss,
            "supervised_ce": supervised_ce,
            "cross_view_distillation": torch.stack(distillation_terms).mean(),
            "me_max": me_max_loss,
            "cluster": cluster_loss,
            "unsupervised_contrastive": unsupervised_contrastive,
            "supervised_contrastive": supervised_contrastive,
            "mean_assignment_entropy": mean_entropy,
            "teacher_temperature": student_logits.new_tensor(teacher_temperature),
        }
