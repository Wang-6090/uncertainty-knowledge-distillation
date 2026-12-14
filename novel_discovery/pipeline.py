from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np
import torch
from scipy.stats import weibull_min
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader
from torch.nn import functional as F
from tqdm import tqdm

from .losses import (
    classification_loss,
    mixup_classification_loss,
    mixup_confidence_uncertainty_loss,
    episode_pseudo_novel_rejection_loss,
    sample_episode_pseudo_novel_mask,
    feature_cross_covariance_loss,
    feature_variance_floor_loss,
    classification_view_consistency_loss,
    discovery_consistency_loss,
    discovery_scalar_consistency_loss,
    discovery_pairwise_rank_consistency_loss,
    discovery_unknown_loss,
    discovery_view_loss,
    distillation_loss,
    quality_aware_distillation_loss,
    confidence_target_repair_distillation_loss,
    uncertainty_error_repair_distillation_loss,
    uncertainty_target_repair_distillation_loss,
    selective_distillation_loss,
    semantic_representation_distillation,
    teacher_quality_weights,
    uncertainty_decoupled_distillation_loss,
    energy_margin_loss,
    pu_unknown_energy_margin_loss,
    angular_margin_loss,
    feature_distillation_loss,
    centered_feature_distillation_loss,
    class_center_feature_distillation_loss,
    class_holdout_support_margin,
    relational_distance_distillation_loss,
    confidence_gated_relational_distance_distillation_loss,
    hard_proxy_margin_loss,
    pseudo_unknown_loss,
    proxy_contrastive_loss,
    proxy_anchor_loss,
    reciprocal_point_loss,
    known_pseudo_label_consistency_loss,
    prototype_alignment_loss,
    prototype_repulsion_loss,
    supervised_center_loss,
    supervised_radius_loss,
    supervised_center_margin_loss,
    supervised_contrastive_loss,
    superclass_aware_supervised_contrastive_loss,
    uncertainty_alignment_loss,
    teacher_uncertainty_distillation_loss,
    weighted_energy_margin_loss,
    weighted_unknown_bce,
    unknown_feature_margin_loss,
    pu_unknown_feature_margin_loss,
    unknown_feature_separation_loss,
    unknown_feature_boundary_loss,
    pu_unknown_feature_boundary_loss,
    knn_support_boundary_loss,
    pu_knn_support_boundary_loss,
    signed_pu_knn_support_boundary_loss,
    selection_conditional_known_prior,
    objectosphere_loss,
    uncertainty_separation_loss,
    uncertainty_ranking_loss,
    nnpu_known_uncertainty_loss,
    uncertainty_weights,
    outlier_exposure_uniform_loss,
)
from .joint_discovery import (
    combine_known_novel_logits,
    joint_discovery_loss,
    known_residual_weights,
    neighbor_novel_support_weights,
    novel_mass_weights,
    bounded_novel_mass_weights,
)
from .metrics import (
    clustering_report,
    compute_aupr,
    compute_auroc,
    compute_fpr95,
    compute_oscr,
    open_set_confusion,
)
from .utils import AverageMeter
from .models import freeze_batchnorm_stats


def compute_parameter_gradient_diagnostics(
    losses, parameters, *, prefix="", pair_names=None
):
    """Return per-loss gradient norms and pairwise cosine similarities.

    ``parameters`` is an explicit parameter group rather than necessarily the
    whole model.  This is used by the training audit to distinguish gradients
    reaching the shared encoder from gradients reaching the independent
    rejection branch.  The helper is diagnostic only: ``autograd.grad`` does
    not populate or modify ``.grad`` on the parameters.

    Losses are intentionally reported both before and after the caller's
    coefficient is applied when the caller supplies both entries.  A non-zero
    scalar loss alone is not evidence that a branch is being trained; the
    group-specific gradient norm is the relevant check.
    """
    parameters = [p for p in parameters if p.requires_grad]
    prefix = f"{prefix}_" if prefix else ""
    vectors = {}
    diagnostics = {}
    for name, loss in losses.items():
        key_name = f"{prefix}{name}"
        if loss is None or not loss.requires_grad or not parameters:
            vectors[name] = None
            diagnostics[f"grad_norm_{key_name}"] = 0.0
            continue
        gradients = torch.autograd.grad(
            loss,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        vector_parts = [
            (gradient.detach() if gradient is not None else torch.zeros_like(parameter))
            .reshape(-1)
            for gradient, parameter in zip(gradients, parameters)
        ]
        if not vector_parts:
            vectors[name] = None
            diagnostics[f"grad_norm_{key_name}"] = 0.0
            continue
        vector = torch.cat(vector_parts)
        vectors[name] = vector
        diagnostics[f"grad_norm_{key_name}"] = float(vector.norm().item())

    names = list(losses)
    if pair_names is None:
        pairs = [
            (left, right)
            for index, left in enumerate(names)
            for right in names[index + 1 :]
        ]
    else:
        pairs = list(pair_names)
    for left, right in pairs:
        if left not in losses or right not in losses:
            continue
        left_vector = vectors.get(left)
        right_vector = vectors.get(right)
        key = f"grad_cos_{prefix}{left}_{right}"
        if left_vector is None or right_vector is None:
            diagnostics[key] = 0.0
            continue
        denominator = left_vector.norm() * right_vector.norm()
        diagnostics[key] = float(
            torch.where(
                denominator > 0,
                torch.dot(left_vector, right_vector) / denominator.clamp_min(1e-12),
                denominator.new_tensor(0.0),
            ).item()
        )
    return diagnostics


def project_auxiliary_gradient_against_reference(
    reference_gradients,
    auxiliary_gradients,
    parameters,
    *,
    eps: float = 1e-12,
):
    """Project an auxiliary parameter gradient away from a conflicting reference.

    This is the two-objective PCGrad update used by the opt-in rejection
    conflict protocol.  Only the auxiliary vector is modified: when its dot
    product with the reference vector is negative, remove the component that
    points against the reference.  Missing gradients are treated as zeros and
    the returned tensors are detached so callers can assign them to
    ``parameter.grad`` after backpropagating the remaining objective.
    """
    if len(reference_gradients) != len(auxiliary_gradients) or len(parameters) != len(reference_gradients):
        raise ValueError("gradient lists and parameters must have equal length")
    reference_parts = []
    auxiliary_parts = []
    for reference, auxiliary, parameter in zip(
        reference_gradients, auxiliary_gradients, parameters
    ):
        zero = torch.zeros_like(parameter)
        reference_parts.append((reference if reference is not None else zero).detach().reshape(-1))
        auxiliary_parts.append((auxiliary if auxiliary is not None else zero).detach().reshape(-1))
    if not reference_parts:
        return [], {"conflict": False, "dot": 0.0, "projection_fraction": 0.0}
    reference_vector = torch.cat(reference_parts)
    auxiliary_vector = torch.cat(auxiliary_parts)
    dot = float(torch.dot(reference_vector, auxiliary_vector).item())
    reference_norm_sq = float(torch.dot(reference_vector, reference_vector).item())
    conflict = dot < 0.0 and reference_norm_sq > float(eps)
    projected = auxiliary_vector
    if conflict:
        projected = auxiliary_vector - (dot / (reference_norm_sq + float(eps))) * reference_vector
    removed = auxiliary_vector - projected
    auxiliary_norm = float(auxiliary_vector.norm().item())
    projection_fraction = float(removed.norm().item() / max(auxiliary_norm, float(eps)))
    result = []
    offset = 0
    for parameter in parameters:
        count = parameter.numel()
        result.append(projected[offset : offset + count].view_as(parameter).clone())
        offset += count
    return result, {
        "conflict": bool(conflict),
        "dot": dot,
        "projection_fraction": projection_fraction,
    }


def project_auxiliary_gradients_componentwise_against_reference(
    reference_gradients,
    auxiliary_gradient_groups,
    parameters,
    *,
    eps: float = 1e-12,
):
    """Route each named auxiliary gradient independently against a reference.

    The aggregate rejection router first sums all auxiliary objectives.  This
    helper keeps the same projection rule but applies it to each named
    objective before summing, so cancellation between auxiliary terms cannot
    hide a conflict.  It returns aggregate gradients and per-term diagnostics.
    """
    if not auxiliary_gradient_groups:
        return [torch.zeros_like(parameter) for parameter in parameters], {}
    routed = [torch.zeros_like(parameter) for parameter in parameters]
    diagnostics = {}
    for name, gradients in auxiliary_gradient_groups.items():
        projected, details = project_auxiliary_gradient_against_reference(
            reference_gradients,
            gradients,
            parameters,
            eps=eps,
        )
        for index, gradient in enumerate(projected):
            routed[index].add_(gradient)
        diagnostics[name] = details
    return routed, diagnostics


def _parameter_gradients_or_zeros(objective, parameters):
    """Return parameter gradients, using zeros for a disabled objective."""
    if objective is None or not objective.requires_grad:
        return [None for _ in parameters]
    return torch.autograd.grad(
        objective,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )


def compute_encoder_gradient_diagnostics(losses, encoder_parameters):
    """Return raw-loss encoder gradient norms and selected cosine similarities.

    This is an opt-in audit helper. It deliberately uses ``autograd.grad``
    without changing parameter gradients, so the normal combined backward pass
    remains the only update. Zero/constant losses are reported with zero norm.
    """
    diagnostics = compute_parameter_gradient_diagnostics(
        losses, encoder_parameters
    )
    # Keep the historical, compact set of cross-objective diagnostics in the
    # public output.  The full group-specific audit uses the generic helper.
    vectors = {}
    parameters = [p for p in encoder_parameters if p.requires_grad]
    for name, loss in losses.items():
        if loss is None or not loss.requires_grad or not parameters:
            vectors[name] = None
            continue
        gradients = torch.autograd.grad(
            loss, parameters, retain_graph=True, allow_unused=True
        )
        vectors[name] = torch.cat([
            (gradient.detach() if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
            for gradient, parameter in zip(gradients, parameters)
        ])
    for left, right in (
        ("ce", "kd"),
        ("ce", "supcon"),
        ("ce", "discovery_uncertainty_pu"),
        ("kd", "discovery_uncertainty_pu"),
        ("supcon", "discovery_uncertainty_pu"),
        ("ce", "discovery_knn_boundary"),
        ("kd", "discovery_knn_boundary"),
        ("supcon", "discovery_knn_boundary"),
        ("discovery_uncertainty_pu", "discovery_knn_boundary"),
        ("ce", "discovery_feature_margin"),
        ("ce", "discovery_uncertainty_feature_margin"),
    ):
        left_vector = vectors.get(left)
        right_vector = vectors.get(right)
        key = f"grad_cos_{left}_{right}"
        if left_vector is None or right_vector is None:
            diagnostics[key] = 0.0
            continue
        denominator = left_vector.norm() * right_vector.norm()
        diagnostics[key] = float(
            torch.where(
                denominator > 0,
                torch.dot(left_vector, right_vector) / denominator.clamp_min(1e-12),
                denominator.new_tensor(0.0),
            ).item()
        )
    return diagnostics


def power_novelty_weights(weights: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    """Sharpen bounded soft-novelty weights without changing their ordering."""
    power = float(power)
    if not math.isfinite(power) or power <= 0.0:
        raise ValueError("novelty weight power must be finite and greater than zero")
    return weights.clamp(0.0, 1.0).pow(power)


def cross_view_min_uncertainty(
    first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    """Keep only uncertainty supported by both augmentations of a sample."""
    if first.shape != second.shape:
        raise ValueError("cross-view uncertainty tensors must have matching shapes")
    return torch.minimum(first.clamp(0.0, 1.0), second.clamp(0.0, 1.0))


def build_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 4,
    generator: torch.Generator | None = None,
):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        generator=generator,
    )


def weighted_discovery_view_loss(
    first_projection: torch.Tensor,
    second_projection: torch.Tensor,
    alpha: float,
    mode: str = "nt_xent",
    temperature: float = 0.2,
) -> torch.Tensor:
    """Apply two-view loss only when its own explicit coefficient is active."""
    if float(alpha) <= 0.0:
        return first_projection.new_tensor(0.0)
    return discovery_view_loss(
        first_projection,
        second_projection,
        mode=mode,
        temperature=temperature,
    )


def make_pseudo_unknown(
    images: torch.Tensor,
    noise_scale: float = 0.15,
    mode: str = "strong",
) -> torch.Tensor:
    """Create a pseudo-unknown batch from known images.

    ``legacy`` reproduces the original mix-plus-noise generator. ``strong``
    additionally applies random erasing and a local smoothing perturbation,
    producing samples farther from individual known-class appearances.
    """
    if images.size(0) > 1:
        permutation = torch.randperm(images.size(0), device=images.device)
        mixed = 0.5 * images + 0.5 * images[permutation]
    else:
        mixed = images
    if mode == "legacy":
        return mixed + noise_scale * torch.randn_like(mixed)
    if mode != "strong":
        raise ValueError(f"Unsupported pseudo mode: {mode}")

    # Randomly erase a rectangle in each image. The mask is sampled per image
    # so the pseudo batch does not collapse to one shared corruption pattern.
    batch, _, height, width = mixed.shape
    erase_h = max(1, int(height * 0.25))
    erase_w = max(1, int(width * 0.25))
    top = torch.randint(0, max(height - erase_h + 1, 1), (batch, 1, 1), device=images.device)
    left = torch.randint(0, max(width - erase_w + 1, 1), (batch, 1, 1), device=images.device)
    yy = torch.arange(height, device=images.device).view(1, height, 1)
    xx = torch.arange(width, device=images.device).view(1, 1, width)
    erase_mask = (yy >= top) & (yy < top + erase_h) & (xx >= left) & (xx < left + erase_w)
    mixed = mixed.masked_fill(erase_mask.unsqueeze(1), 0.0)

    # Local averaging changes texture while preserving the tensor shape and
    # keeps the operation cheap on both CPU and GPU.
    smoothed = torch.nn.functional.avg_pool2d(mixed, kernel_size=3, stride=1, padding=1)
    mixed = 0.75 * mixed + 0.25 * smoothed
    return mixed + (noise_scale * 1.5) * torch.randn_like(mixed)


def pseudo_forward_from_features(
    model,
    features: torch.Tensor,
    stochastic: bool = True,
    rejection_features: torch.Tensor | None = None,
):
    """Classify perturbed pseudo-unknown features with the model heads."""
    features = torch.nn.functional.dropout(
        features,
        p=model.dropout_p,
        training=stochastic,
    )
    logits = model.classifier(features)
    if rejection_features is not None and hasattr(model, "rejection_head_forward"):
        rejection_features = torch.nn.functional.dropout(
            rejection_features,
            p=model.dropout_p,
            training=stochastic,
        )
        _, _, uncertainty = model.rejection_head_forward(rejection_features)
    elif getattr(model, "independent_rejection_encoder_enabled", False):
        # Feature-synthesized VOS samples have no image from which the
        # independent rejection encoder could produce an embedding. Their
        # classification/energy objective remains valid, but they must not
        # silently train the image-based rejector.
        uncertainty = features.new_zeros(features.size(0))
    elif hasattr(model, "rejection_forward"):
        _, _, uncertainty = model.rejection_forward(features)
    else:
        uncertainty = torch.sigmoid(model.uncertainty_head(features)).squeeze(-1)
    return logits, uncertainty


def synthesize_virtual_outliers(
    features: torch.Tensor,
    labels: torch.Tensor,
    classifier_weight: torch.Tensor,
    tail_scale: float = 1.5,
    noise_scale: float = 0.25,
) -> torch.Tensor:
    """Generate VOS-inspired low-density feature candidates.

    This lightweight approximation estimates class centers from the current
    known batch and extrapolates a sample toward a low-density tail direction.
    The classifier weight is only a fallback for a degenerate class center. A
    small random orthogonal perturbation prevents collapse to one direction.
    It is not a reproduction of the full VOS algorithm.
    """
    if features.numel() == 0:
        return features.new_empty(features.shape)
    if labels.numel() != features.size(0):
        raise ValueError("labels must have one entry per feature")
    if classifier_weight.ndim != 2 or classifier_weight.size(1) != features.size(1):
        raise ValueError("classifier_weight must have shape [num_classes, feature_dim]")
    if labels.min().item() < 0 or labels.max().item() >= classifier_weight.size(0):
        raise ValueError("labels contain an invalid classifier index")

    feature_norm = features.norm(dim=-1, keepdim=True).detach().clamp_min(1e-4)
    class_means = features.new_zeros(classifier_weight.size(0), features.size(1))
    class_means.index_add_(0, labels, features)
    counts = torch.bincount(labels, minlength=classifier_weight.size(0)).to(features)
    class_means = class_means / counts.clamp_min(1.0).unsqueeze(-1)
    batch_proxies = class_means[labels]
    fallback_proxies = classifier_weight[labels]
    use_fallback = batch_proxies.norm(dim=-1, keepdim=True) < 1e-6
    proxies = torch.where(use_fallback, fallback_proxies, batch_proxies)
    proxies = F.normalize(proxies, dim=-1)
    normalized_features = F.normalize(features, dim=-1)
    centered = features - class_means[labels].detach()
    residual = F.normalize(centered, dim=-1)
    residual_norm = centered.norm(dim=-1, keepdim=True)
    residual = torch.where(residual_norm > 1e-6, residual, normalized_features)
    projection = (residual * proxies).sum(dim=-1, keepdim=True)
    residual = residual - projection * proxies
    noise = torch.randn_like(normalized_features)
    noise = noise - (noise * proxies).sum(dim=-1, keepdim=True) * proxies
    candidate_direction = residual + float(noise_scale) * noise
    candidate_norm = candidate_direction.norm(dim=-1, keepdim=True)
    fallback_direction = F.normalize(noise, dim=-1)
    direction = torch.where(
        candidate_norm > 1e-6,
        F.normalize(candidate_direction, dim=-1),
        fallback_direction,
    )
    base = class_means[labels].detach()
    base = torch.where(use_fallback, fallback_proxies, base)
    base_norm = base.norm(dim=-1, keepdim=True).clamp_min(1e-4)
    return base + float(tail_scale) * base_norm * direction


def synthesize_gaussian_virtual_outliers(
    labels: torch.Tensor,
    means: torch.Tensor,
    variances: torch.Tensor,
    tail_scale: float = 2.0,
) -> torch.Tensor:
    """Sample class-conditional low-likelihood feature tails.

    ``means`` and ``variances`` are estimated from known training features and
    treated as fixed statistics for the current epoch. A normalized random
    direction is scaled by the class-wise diagonal standard deviation and a
    tail multiplier, which avoids the very large norm produced by sampling an
    unnormalized 512-dimensional Gaussian vector. This is a lightweight
    VOS-style approximation, not a full VOS implementation.
    """
    if means.ndim != 2 or variances.shape != means.shape:
        raise ValueError("means and variances must have shape [num_classes, feature_dim]")
    if labels.numel() == 0:
        return means.new_empty((0, means.size(1)))
    if labels.min().item() < 0 or labels.max().item() >= means.size(0):
        raise ValueError("labels contain an invalid Gaussian class index")
    class_mean = means[labels]
    class_std = variances[labels].clamp_min(1e-6).sqrt()
    direction = F.normalize(torch.randn_like(class_mean), dim=-1)
    return class_mean + float(tail_scale) * direction * class_std


def synthesize_interclass_virtual_outliers(
    features: torch.Tensor,
    labels: torch.Tensor,
    mix_low: float = 0.35,
    mix_high: float = 0.65,
    radial_scale: float = 1.0,
    partner_strategy: str = "random",
    detach_source: bool = True,
) -> torch.Tensor:
    """Create boundary-focused virtual outliers by mixing different classes.

    The original VOS-style paths generate a tail from one known class. This
    variant samples a partner from a different known class and places a
    virtual feature between the two normalized embeddings. The generated
    point has no class label and is trained by the existing energy/uniform
    outlier objective. ``nearest_class`` selects the closest different class
    centroid in the current batch, concentrating the synthetic points near
    observed class boundaries instead of using unrelated random pairs.
    """
    if features.ndim != 2 or labels.ndim != 1 or labels.numel() != features.size(0):
        raise ValueError("features and labels must be aligned 2-D/1-D tensors")
    if features.size(0) == 0:
        return features.new_empty(features.shape)
    if float(mix_low) <= 0.0 or float(mix_high) >= 1.0 or mix_low > mix_high:
        raise ValueError("mix range must satisfy 0 < mix_low <= mix_high < 1")
    if float(radial_scale) <= 0.0:
        raise ValueError("radial_scale must be positive")
    partner_strategy = str(partner_strategy).strip().lower()
    if partner_strategy not in {"random", "nearest_class"}:
        raise ValueError("partner_strategy must be random or nearest_class")
    if torch.unique(labels).numel() < 2:
        raise ValueError("inter-class virtual outliers require at least two labels")

    # The virtual point is an auxiliary target.  By default, do not let its
    # construction backpropagate through real known features: otherwise the
    # encoder can reduce VOS loss by moving the source representations rather
    # than learning a boundary that transfers to real unknowns.  The legacy
    # behavior remains available explicitly for ablations.
    source_features = features.detach() if detach_source else features
    normalized = F.normalize(source_features, dim=-1)
    norms = source_features.norm(dim=-1, keepdim=True).clamp_min(1e-4)
    if partner_strategy == "random":
        partner_indices = []
        for index in range(features.size(0)):
            candidates = torch.nonzero(labels != labels[index], as_tuple=False).flatten()
            choice = torch.randint(candidates.numel(), (1,), device=features.device)
            partner_indices.append(candidates[choice].squeeze(0))
        partner_indices = torch.stack(partner_indices)
    else:
        unique_labels = torch.unique(labels, sorted=True)
        class_means = torch.stack(
            [normalized[labels == class_label].mean(dim=0) for class_label in unique_labels]
        )
        class_means = F.normalize(class_means, dim=-1)
        class_similarity = class_means @ class_means.T
        class_similarity.fill_diagonal_(-float("inf"))
        nearest_class_indices = class_similarity.argmax(dim=1)
        source_class_indices = torch.searchsorted(unique_labels, labels)
        partner_labels = unique_labels[nearest_class_indices[source_class_indices]]
        partner_indices = []
        for partner_label in partner_labels:
            candidates = torch.nonzero(labels == partner_label, as_tuple=False).flatten()
            choice = torch.randint(candidates.numel(), (1,), device=features.device)
            partner_indices.append(candidates[choice].squeeze(0))
        partner_indices = torch.stack(partner_indices)
    partner = normalized[partner_indices]
    mix = torch.empty(features.size(0), 1, device=features.device, dtype=features.dtype)
    mix.uniform_(float(mix_low), float(mix_high))
    direction = F.normalize((1.0 - mix) * normalized + mix * partner, dim=-1)
    target_norm = 0.5 * (norms + norms[partner_indices])
    return direction * target_norm * float(radial_scale)


def _rank_normalize(score: torch.Tensor) -> torch.Tensor:
    """Map a 1D score to [0, 1] ranks while preserving high-risk ordering."""
    if score.numel() <= 1:
        return torch.ones_like(score)
    order = torch.argsort(score, descending=False)
    ranks = torch.empty_like(score, dtype=torch.float32)
    ranks[order] = torch.linspace(0.0, 1.0, steps=score.numel(), device=score.device)
    return ranks


def select_discovery_candidates(
    logits: torch.Tensor,
    uncertainty: torch.Tensor | None = None,
    ratio: float = 0.25,
    mode: str = "entropy",
    features: torch.Tensor | None = None,
    prototypes: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select high-risk unlabeled discovery samples without using labels."""
    batch_size = logits.size(0)
    if batch_size == 0 or ratio <= 0.0:
        return torch.zeros(batch_size, dtype=torch.bool, device=logits.device)
    with torch.no_grad():
        probs = logits.softmax(dim=-1)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
        max_softmax_risk = 1.0 - probs.max(dim=-1).values
        energy_risk = -torch.logsumexp(logits, dim=-1)
        prototype_risk = None
        if mode in {"prototype_distance", "distance_consensus"}:
            if features is None or prototypes is None:
                raise ValueError(
                    f"{mode} candidate selection requires features and prototypes"
                )
            normalized_features = F.normalize(features.detach(), dim=-1)
            normalized_prototypes = F.normalize(prototypes.detach(), dim=-1)
            prototype_risk = 1.0 - (
                normalized_features @ normalized_prototypes.T
            ).max(dim=-1).values
        if mode == "prototype_distance":
            score = prototype_risk
        elif mode == "distance_consensus":
            components = [
                _rank_normalize(prototype_risk),
                _rank_normalize(entropy),
                _rank_normalize(max_softmax_risk),
            ]
            if uncertainty is not None:
                components.append(_rank_normalize(uncertainty))
            score = torch.stack(components, dim=0).mean(dim=0)
        elif mode == "entropy":
            score = entropy
        elif mode == "max_softmax":
            score = max_softmax_risk
        elif mode == "energy":
            score = energy_risk
        elif mode == "entropy_uncertainty":
            score = entropy if uncertainty is None else entropy + uncertainty
        elif mode == "consensus":
            count = max(1, min(batch_size, int(np.ceil(batch_size * ratio))))
            scores = [entropy, max_softmax_risk, energy_risk]
            if uncertainty is not None:
                scores.append(uncertainty)
            top_masks = []
            for item in scores:
                item_indices = torch.topk(item, k=count, largest=True).indices
                item_mask = torch.zeros(batch_size, dtype=torch.bool, device=logits.device)
                item_mask[item_indices] = True
                top_masks.append(item_mask)
            votes = torch.stack(top_masks, dim=0).sum(dim=0)
            required_votes = len(scores) if len(scores) <= 3 else len(scores) - 1
            mask = votes >= required_votes
            max_selected = count
            min_selected = max(1, min(batch_size, int(np.ceil(count * 0.25))))
            composite = _rank_normalize(entropy) + _rank_normalize(max_softmax_risk) + _rank_normalize(energy_risk)
            if uncertainty is not None:
                composite = composite + _rank_normalize(uncertainty)
            selected = int(mask.sum().item())
            if selected > max_selected:
                selected_indices = torch.topk(composite.masked_fill(~mask, float("-inf")), k=max_selected, largest=True).indices
                mask = torch.zeros(batch_size, dtype=torch.bool, device=logits.device)
                mask[selected_indices] = True
            elif selected < min_selected:
                fill_score = votes.float() * (len(scores) + 1.0) + _rank_normalize(composite)
                fill_indices = torch.topk(fill_score, k=min_selected, largest=True).indices
                mask = torch.zeros(batch_size, dtype=torch.bool, device=logits.device)
                mask[fill_indices] = True
            return mask
        else:
            raise ValueError(f"Unsupported discovery selection mode: {mode}")
        count = max(1, min(batch_size, int(np.ceil(batch_size * ratio))))
        indices = torch.topk(score, k=count, largest=True).indices
        mask = torch.zeros(batch_size, dtype=torch.bool, device=logits.device)
        mask[indices] = True
    return mask


def select_mc_epistemic_head_candidates(
    epistemic: torch.Tensor,
    head_uncertainty: torch.Tensor,
    ratio: float = 0.25,
) -> torch.Tensor:
    """Select by fixed 50/50 rank fusion of MC epistemic MI and head uncertainty."""
    epistemic = epistemic.detach().reshape(-1).float()
    head_uncertainty = head_uncertainty.detach().reshape(-1).to(epistemic.device).float()
    if epistemic.numel() == 0 or epistemic.shape != head_uncertainty.shape:
        raise ValueError("epistemic and head_uncertainty must be nonempty aligned vectors")
    if not torch.isfinite(epistemic).all() or not torch.isfinite(head_uncertainty).all():
        raise ValueError("candidate uncertainty scores must be finite")
    if not 0.0 < float(ratio) <= 1.0:
        raise ValueError("ratio must be in (0, 1]")

    def rank(values: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(values, stable=True)
        ranks = torch.empty_like(values)
        ranks[order] = torch.linspace(0.0, 1.0, len(values), device=values.device)
        return ranks

    score = 0.5 * rank(epistemic) + 0.5 * rank(head_uncertainty)
    count = min(len(score), max(1, int(np.ceil(len(score) * float(ratio)))))
    indices = torch.argsort(score, descending=True, stable=True)[:count]
    mask = torch.zeros(len(score), dtype=torch.bool, device=score.device)
    mask[indices] = True
    return mask


def select_mc_epistemic_plus_head_candidates(
    epistemic: torch.Tensor,
    head_uncertainty: torch.Tensor,
    ratio: float = 0.25,
) -> torch.Tensor:
    """Select a fixed budget by the audited raw sum of epistemic MI and head uncertainty."""
    epistemic = epistemic.detach().reshape(-1).float()
    head_uncertainty = head_uncertainty.detach().reshape(-1).to(epistemic.device).float()
    if epistemic.numel() == 0 or epistemic.shape != head_uncertainty.shape:
        raise ValueError("epistemic and head_uncertainty must be nonempty aligned vectors")
    if not torch.isfinite(epistemic).all() or not torch.isfinite(head_uncertainty).all():
        raise ValueError("candidate uncertainty scores must be finite")
    if not 0.0 < float(ratio) <= 1.0:
        raise ValueError("ratio must be in (0, 1]")
    score = epistemic + head_uncertainty
    count = min(len(score), max(1, int(np.ceil(len(score) * float(ratio)))) )
    indices = torch.argsort(score, descending=True, stable=True)[:count]
    mask = torch.zeros(len(score), dtype=torch.bool, device=score.device)
    mask[indices] = True
    return mask


@torch.no_grad()
def select_support_distance_candidates(
    features: torch.Tensor,
    support_bank: dict,
    ratio: float = 0.25,
    k: int = 5,
) -> torch.Tensor:
    """Select candidates by distance from the known class-conditional support.

    This gate deliberately uses the same representation and class-wise kNN
    support bank as ``knn_support_boundary_loss``.  It is useful for an
    ablation of the older shared-classifier gate: a rejection loss should not
    be trained only on samples selected by an unrelated feature space.
    The support bank contains labelled known training features only; no
    discovery/test labels are used here.
    """
    batch_size = int(features.size(0))
    if batch_size == 0 or ratio <= 0.0:
        return torch.zeros(batch_size, dtype=torch.bool, device=features.device)
    if not support_bank or "features_by_class" not in support_bank:
        raise ValueError("support-distance candidate selection requires a support bank")
    banks = support_bank["features_by_class"]
    radii = support_bank.get("radii")
    if radii is None or len(banks) != int(radii.numel()):
        raise ValueError("support bank must contain one radius per class bank")
    query = F.normalize(features.detach().float(), dim=-1)
    class_risks = []
    for class_index, bank in enumerate(banks):
        if bank.numel() == 0:
            continue
        normalized_bank = F.normalize(bank.detach().to(query), dim=-1)
        similarities = query @ normalized_bank.T
        neighbor_count = min(max(int(k), 1), normalized_bank.size(0))
        distance = 1.0 - similarities.topk(neighbor_count, dim=-1).values.mean(dim=-1)
        radius = radii[class_index].detach().to(query).clamp_min(1e-4)
        # Positive values are outside the estimated class support.  Taking
        # the minimum over classes asks whether a sample is outside *all*
        # plausible known supports, rather than merely far from one class.
        class_risks.append((distance - radius) / radius)
    if not class_risks:
        raise ValueError("support bank contains no non-empty class feature bank")
    risk = torch.stack(class_risks, dim=1).min(dim=1).values
    count = max(1, min(batch_size, int(np.ceil(batch_size * float(ratio)))))
    indices = torch.topk(risk, k=count, largest=True).indices
    mask = torch.zeros(batch_size, dtype=torch.bool, device=features.device)
    mask[indices] = True
    return mask


@torch.no_grad()
def select_support_boundary_candidates(
    features: torch.Tensor,
    support_bank: dict,
    ratio: float = 0.25,
    k: int = 5,
) -> torch.Tensor:
    """Select samples closest to the estimated known-support boundary.

    The distance selector above deliberately chooses samples far outside all
    known supports.  This selector instead targets semantic-near samples by
    ranking the absolute distance from the nearest class support radius and
    slightly preferring points just outside that boundary.
    """
    batch_size = int(features.size(0))
    if batch_size == 0 or ratio <= 0.0:
        return torch.zeros(batch_size, dtype=torch.bool, device=features.device)
    boundary_score = support_boundary_candidate_scores(features, support_bank, k=k)
    count = max(1, min(batch_size, int(np.ceil(batch_size * float(ratio)))))
    indices = torch.topk(boundary_score, k=count, largest=True).indices
    mask = torch.zeros(batch_size, dtype=torch.bool, device=features.device)
    mask[indices] = True
    return mask


@torch.no_grad()
def support_boundary_candidate_scores(
    features: torch.Tensor,
    support_bank: dict,
    k: int = 5,
) -> torch.Tensor:
    """Return the deterministic support-boundary ranking used for mining.

    Keeping the ranking separate lets a cross-view union use the same score
    to enforce a fixed candidate budget. This remains label-free: the bank
    contains only labelled-known support features.
    """
    batch_size = int(features.size(0))
    if batch_size == 0:
        return torch.empty(0, device=features.device, dtype=torch.float32)
    if not support_bank or "features_by_class" not in support_bank:
        raise ValueError("support-boundary candidate selection requires a support bank")
    banks = support_bank["features_by_class"]
    radii = support_bank.get("radii")
    if radii is None or len(banks) != int(radii.numel()):
        raise ValueError("support bank must contain one radius per class bank")
    query = F.normalize(features.detach().float(), dim=-1)
    relative_distances = []
    for class_index, bank in enumerate(banks):
        if bank.numel() == 0:
            continue
        normalized_bank = F.normalize(bank.detach().to(query), dim=-1)
        similarities = query @ normalized_bank.T
        neighbor_count = min(max(int(k), 1), normalized_bank.size(0))
        distance = 1.0 - similarities.topk(neighbor_count, dim=-1).values.mean(dim=-1)
        radius = radii[class_index].detach().to(query).clamp_min(1e-4)
        relative_distances.append(distance / radius)
    if not relative_distances:
        raise ValueError("support bank contains no non-empty class feature bank")
    nearest_relative_distance = torch.stack(relative_distances, dim=1).min(dim=1).values
    # Boundary proximity is primary.  The tiny signed term breaks ties in
    # favour of points just outside the support.
    boundary_score = -torch.abs(nearest_relative_distance - 1.0)
    return boundary_score + 1e-3 * (nearest_relative_distance - 1.0)


@torch.no_grad()
def select_single_view_discovery_candidates(
    output: dict,
    *,
    candidate_space: str,
    ratio: float,
    mode: str,
    prototypes: torch.Tensor,
    support_bank: dict | None = None,
    k: int = 5,
) -> torch.Tensor:
    """Apply one exact candidate-selection rule to one model output.

    The selection-conditional PU ablation uses a single view on both the
    mixed and known sides. Cross-view intersection is intentionally handled
    by the caller and is not silently approximated here.
    """
    if candidate_space == "shared":
        return select_discovery_candidates(
            output["logits"],
            output.get("uncertainty"),
            ratio=ratio,
            mode=mode,
            features=output.get("features"),
            prototypes=prototypes,
        )
    if candidate_space == "rejection_support":
        if support_bank is None or output.get("rejection_features") is None:
            raise ValueError(
                "rejection-support single-view selection requires a rejection "
                "feature and support bank"
            )
        return select_support_distance_candidates(
            output["rejection_features"], support_bank, ratio=ratio, k=k
        )
    if candidate_space in {
        "shared_boundary",
        "shared_boundary_consensus",
        "shared_boundary_soft_consensus",
    }:
        if support_bank is None:
            raise ValueError(
                "shared-boundary single-view selection requires a support bank"
            )
        mask = select_support_boundary_candidates(
            output["features"], support_bank, ratio=ratio, k=k
        )
        if candidate_space == "shared_boundary_consensus":
            mask = mask & select_discovery_candidates(
                output["logits"],
                output.get("uncertainty"),
                ratio=ratio,
                mode=mode,
                features=output.get("features"),
                prototypes=prototypes,
            )
        return mask
    raise ValueError(f"Unsupported discovery feature candidate space: {candidate_space}")


@torch.no_grad()
def select_prototype_boundary_candidates(
    features: torch.Tensor,
    prototypes: torch.Tensor,
    radii: torch.Tensor,
    ratio: float = 0.25,
) -> torch.Tensor:
    """Select unlabeled samples close to a known prototype support boundary.

    This is a lightweight boundary-mining selector for rejector ablations. It
    uses only known-class prototype centers and radii estimated from known
    samples. Unlike entropy selection, it deliberately targets semantic-near
    points that may still receive confident known-class predictions.
    """
    batch_size = int(features.size(0))
    if batch_size == 0 or ratio <= 0.0:
        return torch.zeros(batch_size, dtype=torch.bool, device=features.device)
    if prototypes.ndim != 2 or radii.ndim != 1 or prototypes.size(0) != radii.numel():
        raise ValueError("prototype boundary centers and radii must be aligned")
    query = F.normalize(features.detach().float(), dim=-1)
    centers = F.normalize(prototypes.detach().to(query), dim=-1)
    class_distances = 1.0 - query @ centers.T
    relative = class_distances / radii.detach().to(query).clamp_min(1e-4)
    nearest_relative = relative.min(dim=1).values
    score = -torch.abs(nearest_relative - 1.0)
    score = score + 1e-3 * (nearest_relative - 1.0)
    count = max(1, min(batch_size, int(np.ceil(batch_size * float(ratio)))))
    indices = torch.topk(score, k=count, largest=True).indices
    mask = torch.zeros(batch_size, dtype=torch.bool, device=features.device)
    mask[indices] = True
    return mask


@torch.no_grad()
def select_confident_boundary_candidates(
    features: torch.Tensor,
    logits: torch.Tensor,
    prototypes: torch.Tensor,
    radii: torch.Tensor,
    ratio: float = 0.25,
    confidence_weight: float = 0.5,
) -> torch.Tensor:
    """Mine confident samples close to their predicted known-class boundary.

    Semantic-near unknowns can receive a confident known prediction, so an
    entropy-only gate tends to miss exactly the difficult cases of interest.
    This selector combines the predicted-class relative support distance with
    the prediction confidence.  It is a candidate mining heuristic only: the
    selected samples remain unlabeled and must not be interpreted as unknown
    labels.
    """
    batch_size = int(features.size(0))
    if batch_size == 0 or ratio <= 0.0:
        return torch.zeros(batch_size, dtype=torch.bool, device=features.device)
    if logits.ndim != 2 or logits.size(0) != batch_size:
        raise ValueError("confident-boundary logits must align with features")
    if prototypes.ndim != 2 or radii.ndim != 1:
        raise ValueError("prototype boundary centers and radii must be aligned")
    if prototypes.size(0) != radii.numel() or logits.size(1) != prototypes.size(0):
        raise ValueError("confident-boundary class dimensions must be aligned")
    if not 0.0 <= float(confidence_weight) <= 1.0:
        raise ValueError("confidence_weight must be in [0, 1]")

    query = F.normalize(features.detach().float(), dim=-1)
    centers = F.normalize(prototypes.detach().to(query), dim=-1)
    class_distances = 1.0 - query @ centers.T
    predicted_class = logits.detach().argmax(dim=-1)
    predicted_distance = class_distances.gather(1, predicted_class[:, None]).squeeze(1)
    predicted_relative = predicted_distance / radii.detach().to(query)[predicted_class].clamp_min(1e-4)

    # Use bounded scores so exact/near ties at the boundary do not acquire
    # arbitrary ordering from argsort. The boundary term peaks at relative
    # distance 1; confidence selects among otherwise similarly placed points.
    boundary_score = torch.reciprocal(1.0 + torch.abs(predicted_relative - 1.0))
    confidence_score = logits.detach().softmax(dim=-1).max(dim=-1).values
    score = (
        (1.0 - float(confidence_weight)) * boundary_score
        + float(confidence_weight) * confidence_score
    )
    count = max(1, min(batch_size, int(np.ceil(batch_size * float(ratio)))))
    indices = torch.topk(score, k=count, largest=True).indices
    mask = torch.zeros(batch_size, dtype=torch.bool, device=features.device)
    mask[indices] = True
    return mask


def aggregate_cross_view_candidate_masks(
    first_mask: torch.Tensor,
    second_mask: torch.Tensor,
    mode: str = "intersection",
    first_score: torch.Tensor | None = None,
    second_score: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine two label-free candidate masks from paired augmentations.

    The intersection is the historical conservative gate. The union keeps a
    sample when either deterministic view identifies it as a candidate; this
    is useful when the intersection is known to reduce boundary coverage.
    ``union_budgeted`` ranks the union by the supplied per-view scores but
    keeps exactly the intersection cardinality, isolating coverage from
    candidate-budget effects.
    The function intentionally does not inspect labels or scores.
    """
    if first_mask.shape != second_mask.shape:
        raise ValueError("cross-view candidate masks must have matching shapes")
    if first_mask.dtype != torch.bool or second_mask.dtype != torch.bool:
        raise ValueError("cross-view candidate masks must be boolean")
    if mode == "intersection":
        return first_mask & second_mask
    if mode == "union":
        return first_mask | second_mask
    if mode == "union_budgeted":
        union = first_mask | second_mask
        budget = int((first_mask & second_mask).sum().item())
        if budget <= 0 or not union.any():
            return torch.zeros_like(union)
        if first_score is None or second_score is None:
            ranking = first_mask.to(dtype=torch.float32) + second_mask.to(
                dtype=torch.float32
            )
        else:
            if first_score.shape != first_mask.shape or second_score.shape != second_mask.shape:
                raise ValueError("cross-view candidate scores must match mask shapes")
            ranking = torch.maximum(first_score.detach(), second_score.detach())
        ranking = ranking.masked_fill(~union, float("-inf"))
        indices = torch.topk(ranking, k=min(budget, int(union.sum().item()))).indices
        result = torch.zeros_like(union)
        result[indices] = True
        return result
    raise ValueError(f"Unsupported cross-view candidate aggregation: {mode}")


@torch.no_grad()
def select_joint_candidates(
    known_logits: torch.Tensor,
    novel_logits: torch.Tensor,
    uncertainty: torch.Tensor | None = None,
    features: torch.Tensor | None = None,
    known_prototypes: torch.Tensor | None = None,
    ratio: float = 0.25,
    mode: str = "consensus",
    known_temperature: float = 1.0,
) -> torch.Tensor:
    """Select joint-discovery candidates without using discovery labels.

    ``novel_mass`` uses the posterior mass of the novel subspace rather than
    the entropy of the known classifier.  This avoids treating every hard
    known example as a pseudo-novel sample.
    """
    if mode in {"prototype_distance", "distance_consensus"}:
        if features is None or known_prototypes is None:
            raise ValueError(
                "prototype_distance candidate selection requires features and known_prototypes"
            )
        if features.size(0) == 0:
            return torch.zeros(0, dtype=torch.bool, device=known_logits.device)
        normalized_features = F.normalize(features.detach(), dim=-1)
        normalized_prototypes = F.normalize(known_prototypes.detach(), dim=-1)
        prototype_risk = 1.0 - (normalized_features @ normalized_prototypes.T).max(dim=-1).values
        if mode == "distance_consensus":
            probs = known_logits.softmax(dim=-1)
            entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
            max_softmax_risk = 1.0 - probs.max(dim=-1).values
            components = [
                _rank_normalize(prototype_risk),
                _rank_normalize(entropy),
                _rank_normalize(max_softmax_risk),
            ]
            if uncertainty is not None:
                components.append(_rank_normalize(uncertainty))
            risk = torch.stack(components, dim=0).mean(dim=0)
        else:
            risk = prototype_risk
        count = max(1, min(known_logits.size(0), int(np.ceil(known_logits.size(0) * ratio))))
        indices = torch.topk(risk, k=count, largest=True).indices
        mask = torch.zeros(known_logits.size(0), dtype=torch.bool, device=known_logits.device)
        mask[indices] = True
        return mask
    if mode != "novel_mass":
        return select_discovery_candidates(
            known_logits,
            uncertainty,
            ratio=ratio,
            mode=mode,
            features=features,
            prototypes=known_prototypes,
        )
    if known_logits.size(0) == 0:
        return torch.zeros(0, dtype=torch.bool, device=known_logits.device)
    unified = combine_known_novel_logits(
        known_logits, novel_logits, known_temperature=known_temperature
    )
    novel_mass = unified.softmax(dim=-1)[:, known_logits.size(-1):].sum(dim=-1)
    count = max(1, min(known_logits.size(0), int(np.ceil(known_logits.size(0) * ratio))))
    indices = torch.topk(novel_mass, k=count, largest=True).indices
    mask = torch.zeros(known_logits.size(0), dtype=torch.bool, device=known_logits.device)
    mask[indices] = True
    return mask


def filter_discovery_candidates_by_neighbors(
    mask: torch.Tensor,
    features: torch.Tensor,
    k: int = 5,
    min_votes: int = 2,
) -> tuple[torch.Tensor, float]:
    """Keep selected discovery samples whose nearest neighbors are also selected.

    The filter follows the SCAN/AutoNovel-style intuition that reliable novel
    candidates should not only look risky by themselves, but should also live
    near other risky samples in representation space.
    """
    agreement = compute_neighbor_agreement(mask, features, k=k)
    batch_size = mask.numel()
    if batch_size <= 1 or k <= 0:
        return mask, agreement[mask].mean().item() if mask.any() else 0.0
    with torch.no_grad():
        effective_k = min(int(k), batch_size - 1)
        required_votes = min(max(int(min_votes), 1), effective_k)
        filtered = mask & (agreement * effective_k >= required_votes)
        selected_agreement = agreement[mask].mean().item() if mask.any() else 0.0
    return filtered, selected_agreement


@torch.no_grad()
def compute_neighbor_agreement(
    mask: torch.Tensor,
    features: torch.Tensor,
    k: int = 5,
) -> torch.Tensor:
    """Return the fraction of selected kNN neighbors for every sample."""
    batch_size = mask.numel()
    agreement = torch.zeros(batch_size, dtype=torch.float32, device=mask.device)
    if batch_size <= 1 or k <= 0:
        return agreement
    effective_k = min(int(k), batch_size - 1)
    normalized = F.normalize(features.detach().float(), dim=-1)
    similarity = torch.matmul(normalized, normalized.T)
    similarity.fill_diagonal_(float("-inf"))
    neighbor_indices = torch.topk(similarity, k=effective_k, dim=1, largest=True).indices
    return mask[neighbor_indices].float().mean(dim=1)


@torch.no_grad()
def compute_discovery_candidate_weights(
    logits: torch.Tensor,
    uncertainty: torch.Tensor | None = None,
    features: torch.Tensor | None = None,
    student_logits: torch.Tensor | None = None,
    student_uncertainty: torch.Tensor | None = None,
    prototypes: torch.Tensor | None = None,
    ratio: float = 0.25,
    mode: str = "consensus",
    neighbor_k: int = 5,
    neighbor_temperature: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute soft candidate weights without using discovery labels.

    The hard candidate mask remains the gate. Selected samples receive a
    continuous weight based on risk strength, local neighbor agreement, and
    optional EMA/student agreement. This follows FixMatch-style confidence
    weighting while using SCAN/AutoNovel-style local structure.
    """
    mask = select_discovery_candidates(
        logits,
        uncertainty,
        ratio=ratio,
        mode=mode,
        features=features,
        prototypes=prototypes,
    )
    weights = torch.zeros_like(logits[:, 0], dtype=torch.float32)
    if not mask.any():
        return mask, weights, 0.0
    probs = logits.softmax(dim=-1)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
    max_softmax_risk = 1.0 - probs.max(dim=-1).values
    energy_risk = -torch.logsumexp(logits, dim=-1)
    if mode in {"prototype_distance", "distance_consensus"}:
        if features is None or prototypes is None:
            raise ValueError(
                f"{mode} candidate weighting requires features and prototypes"
            )
        normalized_features = F.normalize(features.detach(), dim=-1)
        normalized_prototypes = F.normalize(prototypes.detach(), dim=-1)
        prototype_risk = 1.0 - (
            normalized_features @ normalized_prototypes.T
        ).max(dim=-1).values
    else:
        prototype_risk = None
    if mode == "prototype_distance":
        risk = prototype_risk
    elif mode == "distance_consensus":
        components = [
            _rank_normalize(prototype_risk),
            _rank_normalize(entropy),
            _rank_normalize(max_softmax_risk),
        ]
        if uncertainty is not None:
            components.append(_rank_normalize(uncertainty))
        risk = torch.stack(components, dim=0).mean(dim=0)
    elif mode == "entropy":
        risk = entropy
    elif mode == "max_softmax":
        risk = max_softmax_risk
    elif mode == "energy":
        risk = energy_risk
    elif mode == "entropy_uncertainty":
        risk = entropy if uncertainty is None else entropy + uncertainty
    elif mode == "consensus":
        components = [entropy, max_softmax_risk, energy_risk]
        if uncertainty is not None:
            components.append(uncertainty)
        risk = torch.stack([_rank_normalize(item) for item in components], dim=0).mean(dim=0)
    else:
        raise ValueError(f"Unsupported discovery selection mode: {mode}")
    risk = _rank_normalize(risk)
    candidate_weight = 0.5 + 0.5 * risk
    neighbor_agreement = torch.zeros_like(candidate_weight)
    if features is not None:
        neighbor_agreement = compute_neighbor_agreement(mask, features, k=neighbor_k)
        temperature = max(float(neighbor_temperature), 1e-6)
        # A smooth gate keeps isolated candidates trainable, but downweights them.
        candidate_weight = candidate_weight * torch.sigmoid(
            (neighbor_agreement - 0.5) / temperature
        )
    if student_logits is not None:
        student_mask = select_discovery_candidates(
            student_logits,
            student_uncertainty,
            ratio=ratio,
            mode=mode,
            features=features,
            prototypes=prototypes,
        )
        agreement = (student_mask == mask).float()
        candidate_weight = candidate_weight * (0.5 + 0.5 * agreement)
    weights[mask] = candidate_weight[mask].clamp(0.0, 1.0)
    selected_agreement = neighbor_agreement[mask].mean().item() if mask.any() else 0.0
    return mask, weights, selected_agreement


@torch.no_grad()
def compute_discovery_consensus_weights(
    logits: torch.Tensor,
    uncertainty: torch.Tensor | None = None,
    floor: float = 0.25,
) -> torch.Tensor:
    """Return bounded label-free risk weights for selected mixed-pool samples."""
    if not 0.0 <= float(floor) <= 1.0:
        raise ValueError("floor must be in [0, 1]")
    if logits.ndim != 2 or logits.size(0) == 0:
        return logits.new_zeros((logits.size(0),), dtype=torch.float32)
    probs = logits.softmax(dim=-1)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
    max_softmax_risk = 1.0 - probs.max(dim=-1).values
    energy_risk = -torch.logsumexp(logits, dim=-1)
    components = [entropy, max_softmax_risk, energy_risk]
    if uncertainty is not None:
        components.append(uncertainty.detach().float())
    risk = torch.stack(
        [_rank_normalize(item) for item in components], dim=0
    ).mean(dim=0)
    # Unlike the hard consensus intersection, every boundary candidate remains
    # trainable; low classifier risk only reduces its contribution.
    return (float(floor) + (1.0 - float(floor)) * risk).clamp(float(floor), 1.0)


@torch.no_grad()
def compute_uncertainty_pu_unlabeled_weights(
    logits: torch.Tensor,
    uncertainty: torch.Tensor | None = None,
    features: torch.Tensor | None = None,
    prototypes: torch.Tensor | None = None,
    mode: str = "none",
    temperature: float = 0.5,
    power: float = 1.0,
    support_bank: dict | None = None,
    neighbor_k: int = 10,
) -> torch.Tensor | None:
    """Estimate soft likely-unknown weights for mixed-pool PU training.

    The weights are not labels. They only emphasize unlabeled samples that look
    farther from the known classifier by prototype distance, local known
    support, entropy, MSP, or a consensus of these signals. The nnPU loss
    normalizes them to mean 1.
    """
    if mode == "none":
        return None
    if logits.size(0) == 0:
        return logits.new_empty((0,))
    if temperature <= 0.0:
        raise ValueError("uncertainty PU weight temperature must be positive")
    probs = logits.detach().softmax(dim=-1)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
    max_softmax_risk = 1.0 - probs.max(dim=-1).values
    prototype_risk = None
    if mode in {
        "prototype_distance",
        "distance_consensus",
        "distance_neighbor_consensus",
        "support_consensus",
        "support_blended",
    }:
        if features is None or prototypes is None:
            raise ValueError(
                f"{mode} uncertainty PU weighting requires features and prototypes"
            )
        normalized_features = F.normalize(features.detach(), dim=-1)
        normalized_prototypes = F.normalize(prototypes.detach(), dim=-1)
        prototype_risk = 1.0 - (
            normalized_features @ normalized_prototypes.T
        ).max(dim=-1).values
    support_risk = None
    if mode in {"known_support", "support_consensus", "support_blended"}:
        if features is None or support_bank is None:
            raise ValueError(
                f"{mode} uncertainty PU weighting requires features and a known support bank"
            )
        normalized_features = F.normalize(features.detach().float(), dim=-1)
        radii = support_bank["radii"].to(normalized_features)
        relative_distances = []
        for class_id, bank in enumerate(support_bank["features_by_class"]):
            # A singleton cannot provide a leave-one-out support radius.
            if bank.size(0) < 2 or not torch.isfinite(radii[class_id]) or radii[class_id] <= 0:
                continue
            class_features = F.normalize(
                bank.to(device=normalized_features.device, dtype=normalized_features.dtype),
                dim=-1,
            )
            # Match the leave-one-out radius statistic: mean k-neighbour
            # cosine distance, not distance to the centroid.
            k = min(int(support_bank.get("k", 5)), class_features.size(0) - 1)
            if k <= 0:
                raise ValueError("known support bank k must be positive")
            similarity = normalized_features @ class_features.T
            distance = (1.0 - similarity.topk(k, dim=-1).values.mean(dim=-1)).clamp_min(0.0)
            relative_distances.append(distance / radii[class_id].clamp_min(1e-6))
        if not relative_distances:
            raise ValueError("known support bank has no classes with valid support radii")
        support_risk = torch.stack(relative_distances, dim=-1).min(dim=-1).values
    if mode == "prototype_distance":
        risk = prototype_risk
    elif mode == "known_support":
        risk = support_risk
    elif mode == "msp":
        risk = max_softmax_risk
    elif mode == "entropy":
        risk = entropy
    elif mode in {"distance_consensus", "distance_neighbor_consensus"}:
        components = [
            _rank_normalize(prototype_risk),
            _rank_normalize(entropy),
            _rank_normalize(max_softmax_risk),
        ]
        if uncertainty is not None:
            components.append(_rank_normalize(uncertainty.detach()))
        base_risk = torch.stack(components, dim=0).mean(dim=0)
        if mode == "distance_neighbor_consensus":
            if features is None or features.ndim != 2:
                raise ValueError(
                    "distance_neighbor_consensus requires 2-D feature vectors"
                )
            if neighbor_k <= 0:
                raise ValueError("neighbor_k must be positive")
            if features.size(0) <= 1:
                risk = base_risk
            else:
                normalized_features = F.normalize(features.detach().float(), dim=-1)
                similarity = normalized_features @ normalized_features.T
                similarity.fill_diagonal_(float("-inf"))
                k = min(int(neighbor_k), features.size(0) - 1)
                neighbor_indices = similarity.topk(k, dim=1, largest=True).indices
                neighbor_risk = base_risk[neighbor_indices].mean(dim=1)
                # Local structure stabilizes the point-wise risk; it is not a label.
                risk = 0.75 * base_risk + 0.25 * neighbor_risk
        else:
            risk = base_risk
    elif mode == "support_consensus":
        components = [
            _rank_normalize(support_risk),
            _rank_normalize(prototype_risk),
            _rank_normalize(entropy),
            _rank_normalize(max_softmax_risk),
        ]
        if uncertainty is not None:
            components.append(_rank_normalize(uncertainty.detach()))
        risk = torch.stack(components, dim=0).mean(dim=0)
    elif mode == "support_blended":
        base_components = [
            _rank_normalize(prototype_risk),
            _rank_normalize(entropy),
            _rank_normalize(max_softmax_risk),
        ]
        if uncertainty is not None:
            base_components.append(_rank_normalize(uncertainty.detach()))
        base_risk = torch.stack(base_components, dim=0).mean(dim=0)
        # Keep the established consensus dominant; use local support as a
        # small geometric correction rather than a competing detector.
        risk = 0.75 * base_risk + 0.25 * _rank_normalize(support_risk)
    else:
        raise ValueError(f"Unsupported uncertainty PU weight source: {mode}")
    ranked = _rank_normalize(risk)
    centered = ranked - ranked.mean()
    soft = torch.sigmoid(centered / max(float(temperature), 1e-6))
    return power_novelty_weights(soft, power)


def uncertainty_pu_predictions(
    model,
    known_output: dict,
    unlabeled_outputs: tuple[dict, ...],
    *,
    detach_features: bool = False,
):
    """Return uncertainty predictions used by the mixed-pool PU objective.

    Detaching the encoder features isolates the PU gradient to the uncertainty
    (and optional rejection) head while leaving the other training losses free
    to update the shared representation.
    """
    if not detach_features:
        return (
            known_output["uncertainty"],
            torch.cat([output["uncertainty"] for output in unlabeled_outputs]),
        )
    known_rejection = known_output.get("rejection_features")
    if known_rejection is not None and getattr(
        model, "independent_rejection_encoder_enabled", False
    ):
        known_uncertainty = model.rejection_head_forward(known_rejection.detach())[2]
    else:
        known_uncertainty = model.rejection_forward(
            known_output["features"].detach()
        )[2]
    unlabeled_uncertainty = [
        (
            model.rejection_head_forward(output["rejection_features"].detach())[2]
            if output.get("rejection_features") is not None
            and getattr(model, "independent_rejection_encoder_enabled", False)
            else model.rejection_forward(output["features"].detach())[2]
        )
        for output in unlabeled_outputs
    ]
    return known_uncertainty, torch.cat(unlabeled_uncertainty)


@torch.no_grad()
def compute_joint_candidate_weights(
    logits: torch.Tensor,
    uncertainty: torch.Tensor | None = None,
    novel_logits: torch.Tensor | None = None,
    ratio: float = 0.25,
    mode: str = "entropy_uncertainty",
    floor: float = 0.05,
    known_temperature: float = 1.0,
) -> torch.Tensor:
    """Return continuous risk weights for joint discovery without labels."""
    if logits.size(0) == 0:
        return logits.new_empty((0,))
    if mode == "novel_mass":
        if novel_logits is None:
            raise ValueError("novel_mass candidate weighting requires novel_logits")
        unified = combine_known_novel_logits(
            logits, novel_logits, known_temperature=known_temperature
        )
        risk = _rank_normalize(
            unified.softmax(dim=-1)[:, logits.size(-1):].sum(dim=-1)
        )
        ratio = min(max(float(ratio), 1e-3), 1.0)
        cutoff = torch.quantile(risk.detach(), 1.0 - ratio)
        high_risk = ((risk - cutoff) / (1.0 - cutoff).clamp_min(1e-6)).clamp(0.0, 1.0)
        floor = min(max(float(floor), 0.0), 1.0)
        return floor + (1.0 - floor) * high_risk
    probs = logits.softmax(dim=-1)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
    max_softmax_risk = 1.0 - probs.max(dim=-1).values
    energy_risk = -torch.logsumexp(logits, dim=-1)
    if mode == "entropy":
        risk = entropy
    elif mode == "max_softmax":
        risk = max_softmax_risk
    elif mode == "energy":
        risk = energy_risk
    elif mode == "entropy_uncertainty":
        risk = entropy if uncertainty is None else entropy + uncertainty
    elif mode == "consensus":
        components = [entropy, max_softmax_risk, energy_risk]
        if uncertainty is not None:
            components.append(uncertainty)
        risk = torch.stack([_rank_normalize(item) for item in components], dim=0).mean(dim=0)
    else:
        raise ValueError(f"Unsupported discovery selection mode: {mode}")
    risk = _rank_normalize(risk)
    ratio = min(max(float(ratio), 1e-3), 1.0)
    cutoff = torch.quantile(risk.detach(), 1.0 - ratio)
    high_risk = ((risk - cutoff) / (1.0 - cutoff).clamp_min(1e-6)).clamp(0.0, 1.0)
    floor = min(max(float(floor), 0.0), 1.0)
    return floor + (1.0 - floor) * high_risk


def update_ema_model(ema_model, model, decay: float = 0.99):
    """Update a non-gradient EMA copy used for stable discovery selection."""
    decay = min(max(float(decay), 0.0), 0.999999)
    with torch.no_grad():
        ema_params = dict(ema_model.named_parameters())
        for name, parameter in model.named_parameters():
            ema_params[name].mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
        ema_buffers = dict(ema_model.named_buffers())
        for name, buffer in model.named_buffers():
            # BatchNorm statistics are copied from the current student instead of
            # being exponentially averaged, matching common EMA implementations.
            ema_buffers[name].copy_(buffer.detach())
    ema_model.eval()


def train_one_epoch_teacher(
    model,
    loader,
    optimizer,
    device,
    alpha_unc: float = 0.1,
    alpha_rejection_known_ce: float = 0.0,
    alpha_rejection_supcon: float = 0.0,
    alpha_rejection_center: float = 0.0,
    alpha_structure_supcon: float = 0.0,
    alpha_proto: float = 0.0,
    alpha_center: float = 0.0,
    alpha_radius: float = 0.0,
    radius: float = 0.2,
    alpha_center_margin: float = 0.0,
    center_margin: float = 0.1,
    alpha_proto_repulsion: float = 0.0,
    proto_repulsion_margin: float = 0.0,
    alpha_proxy: float = 0.0,
    alpha_pseudo: float = 0.0,
    alpha_energy: float = 0.0,
    pseudo_mode: str = "strong",
    pseudo_feature_noise: float = 0.05,
    uncertainty_target_mode: str = "confidence",
    energy_margin: float = 1.0,
    energy_temperature: float = 1.0,
    proxy_temperature: float = 0.1,
    alpha_angular: float = 0.0,
    angular_margin: float = 0.2,
    angular_scale: float = 16.0,
    angular_correct_only: bool = False,
    alpha_proxy_anchor: float = 0.0,
    proxy_anchor_alpha: float = 32.0,
    proxy_anchor_margin: float = 0.1,
    alpha_hard_proxy_margin: float = 0.0,
    hard_proxy_margin: float = 0.2,
    reciprocal_points=None,
    alpha_reciprocal: float = 0.0,
    reciprocal_margin: float = 0.2,
    freeze_bn_stats: bool = False,
    mixup_alpha: float = 0.0,
    mixup_numpy_rng=None,
    mixup_torch_generator=None,
    ema_model=None,
    ema_decay: float = 0.99,
    audit_ce_encoder_gradient_first_batch: bool = False,
):
    mixup_alpha = float(mixup_alpha)
    if not math.isfinite(mixup_alpha) or mixup_alpha < 0.0:
        raise ValueError("mixup_alpha must be finite and non-negative")
    if mixup_alpha > 0.0:
        incompatible_weights = {
            "alpha_rejection_known_ce": alpha_rejection_known_ce,
            "alpha_rejection_supcon": alpha_rejection_supcon,
            "alpha_rejection_center": alpha_rejection_center,
            "alpha_structure_supcon": alpha_structure_supcon,
            "alpha_proto": alpha_proto,
            "alpha_center": alpha_center,
            "alpha_radius": alpha_radius,
            "alpha_center_margin": alpha_center_margin,
            "alpha_proto_repulsion": alpha_proto_repulsion,
            "alpha_proxy": alpha_proxy,
            "alpha_pseudo": alpha_pseudo,
            "alpha_energy": alpha_energy,
            "alpha_angular": alpha_angular,
            "alpha_proxy_anchor": alpha_proxy_anchor,
            "alpha_hard_proxy_margin": alpha_hard_proxy_margin,
            "alpha_reciprocal": alpha_reciprocal,
        }
        active = [name for name, weight in incompatible_weights.items() if weight != 0.0]
        if active:
            raise ValueError(
                "teacher MixUp currently supports only classification and "
                f"confidence uncertainty losses; disable hard-label auxiliaries: {active}"
            )
        if uncertainty_target_mode != "confidence":
            raise ValueError(
                "teacher MixUp currently requires --uncertainty-target-mode confidence"
            )
        if mixup_numpy_rng is None:
            mixup_numpy_rng = np.random.default_rng(0)
        if mixup_torch_generator is None:
            mixup_torch_generator = torch.Generator(device="cpu").manual_seed(0)
    model.train()
    if freeze_bn_stats:
        freeze_batchnorm_stats(model)
    ce_meter = AverageMeter()
    unc_meter = AverageMeter()
    mixup_coefficient_meter = AverageMeter()
    rejection_ce_meter = AverageMeter()
    rejection_supcon_meter = AverageMeter()
    rejection_center_meter = AverageMeter()
    structure_supcon_meter = AverageMeter()
    proto_meter = AverageMeter()
    center_meter = AverageMeter()
    radius_meter = AverageMeter()
    center_margin_meter = AverageMeter()
    proto_repulsion_meter = AverageMeter()
    proxy_meter = AverageMeter()
    pseudo_meter = AverageMeter()
    energy_meter = AverageMeter()
    angular_meter = AverageMeter()
    angular_active_meter = AverageMeter()
    proxy_anchor_meter = AverageMeter()
    hard_proxy_margin_meter = AverageMeter()
    reciprocal_meter = AverageMeter()
    ce_encoder_gradient_norm_first_batch = None
    for batch in tqdm(loader, desc="teacher-train", leave=False):
        images, labels, raw_labels, is_known, _ = batch
        images = images.to(device)
        labels = labels.to(device)
        if mixup_alpha > 0.0:
            permutation = torch.randperm(
                labels.size(0), generator=mixup_torch_generator
            ).to(device=labels.device)
            partner_labels = labels[permutation]
            coefficient = float(mixup_numpy_rng.beta(mixup_alpha, mixup_alpha))
            mixup_coefficient_meter.update(coefficient, labels.size(0))
            mixed_images = coefficient * images + (1.0 - coefficient) * images[permutation]
            out = model(mixed_images)
            loss_ce = mixup_classification_loss(
                out["logits"], labels, partner_labels, coefficient
            )
        else:
            partner_labels = None
            coefficient = 1.0
            out = model(images)
            loss_ce = classification_loss(out["logits"], labels)
        loss_rejection_ce = out["logits"].new_tensor(0.0)
        if alpha_rejection_known_ce > 0.0 and out.get("rejection_logits") is not None:
            loss_rejection_ce = classification_loss(out["rejection_logits"], labels)
        loss_rejection_supcon = out["logits"].new_tensor(0.0)
        if alpha_rejection_supcon > 0.0 and out.get("rejection_logits") is not None:
            loss_rejection_supcon = supervised_contrastive_loss(
                out["rejection_features"], labels
            )
        loss_rejection_center = out["logits"].new_tensor(0.0)
        if alpha_rejection_center > 0.0 and out.get("rejection_logits") is not None:
            loss_rejection_center = supervised_center_loss(
                out["rejection_features"], labels
            )
        loss_structure_supcon = out["logits"].new_tensor(0.0)
        if alpha_structure_supcon > 0.0:
            teacher_structure = out.get("structure_features")
            if teacher_structure is None:
                raise ValueError(
                    "alpha_structure_supcon requires structure_feature_dim > 0"
                )
            loss_structure_supcon = supervised_contrastive_loss(
                teacher_structure, labels
            )
        if mixup_alpha > 0.0:
            loss_unc = mixup_confidence_uncertainty_loss(
                out["uncertainty"],
                out["logits"],
                labels,
                partner_labels,
                coefficient,
            )
        else:
            loss_unc = uncertainty_alignment_loss(
                out["uncertainty"], out["logits"], labels,
                target_mode=uncertainty_target_mode
            )
        loss_proto = prototype_alignment_loss(out["features"], labels, model.classifier.weight)
        loss_center = supervised_center_loss(out["features"], labels)
        loss_radius = supervised_radius_loss(out["features"], labels, radius=radius)
        loss_center_margin = supervised_center_margin_loss(
            out["features"], labels, margin=center_margin
        )
        loss_proto_repulsion = prototype_repulsion_loss(
            model.classifier.weight, similarity_margin=proto_repulsion_margin
        )
        loss_proxy = proxy_contrastive_loss(
            out["features"], labels, model.classifier.weight, temperature=proxy_temperature
        )
        pseudo_images = make_pseudo_unknown(images, mode=pseudo_mode)
        pseudo_out = model(pseudo_images)
        pseudo_features = pseudo_out["features"] + pseudo_feature_noise * torch.randn_like(pseudo_out["features"])
        pseudo_rejection_features = pseudo_out.get("rejection_features")
        if pseudo_rejection_features is not None:
            pseudo_rejection_features = pseudo_rejection_features + (
                pseudo_feature_noise * torch.randn_like(pseudo_rejection_features)
            )
        pseudo_logits, pseudo_uncertainty = pseudo_forward_from_features(
            model, pseudo_features, rejection_features=pseudo_rejection_features
        )
        loss_pseudo = pseudo_unknown_loss(pseudo_logits, pseudo_uncertainty)
        loss_energy = energy_margin_loss(
            out["logits"], pseudo_logits, margin=energy_margin, temperature=energy_temperature
        )
        angular_mask = (
            out["logits"].argmax(dim=-1).eq(labels)
            if angular_correct_only
            else None
        )
        loss_angular = angular_margin_loss(
            out["features"], labels, model.classifier.weight,
            margin=angular_margin, scale=angular_scale,
            sample_mask=angular_mask,
        )
        angular_active_meter.update(
            angular_mask.float().mean().item() if angular_mask is not None else 1.0,
            images.size(0),
        )
        loss_proxy_anchor = proxy_anchor_loss(
            out["features"], labels, model.classifier.weight,
            alpha=proxy_anchor_alpha, margin=proxy_anchor_margin,
        )
        loss_hard_proxy_margin = hard_proxy_margin_loss(
            out["features"], labels, model.classifier.weight,
            margin=hard_proxy_margin,
        )
        loss_reciprocal = out["logits"].new_tensor(0.0)
        loss = (
            loss_ce
            + alpha_unc * loss_unc
            + alpha_rejection_known_ce * loss_rejection_ce
            + alpha_rejection_supcon * loss_rejection_supcon
            + alpha_rejection_center * loss_rejection_center
            + alpha_structure_supcon * loss_structure_supcon
            + alpha_proto * loss_proto
            + alpha_center * loss_center
            + alpha_radius * loss_radius
            + alpha_center_margin * loss_center_margin
            + alpha_proto_repulsion * loss_proto_repulsion
            + alpha_proxy * loss_proxy
            + alpha_pseudo * loss_pseudo
            + alpha_energy * loss_energy
            + alpha_angular * loss_angular
            + alpha_proxy_anchor * loss_proxy_anchor
            + alpha_hard_proxy_margin * loss_hard_proxy_margin
            + alpha_reciprocal * loss_reciprocal
        )
        if audit_ce_encoder_gradient_first_batch and ce_encoder_gradient_norm_first_batch is None:
            gradient = compute_parameter_gradient_diagnostics(
                {"ce": loss_ce}, model.encoder.parameters()
            )
            ce_encoder_gradient_norm_first_batch = gradient["grad_norm_ce"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if ema_model is not None:
            update_ema_model(ema_model, model, decay=ema_decay)
        ce_meter.update(loss_ce.item(), images.size(0))
        unc_meter.update(loss_unc.item(), images.size(0))
        rejection_ce_meter.update(loss_rejection_ce.item(), images.size(0))
        rejection_supcon_meter.update(loss_rejection_supcon.item(), images.size(0))
        rejection_center_meter.update(loss_rejection_center.item(), images.size(0))
        structure_supcon_meter.update(loss_structure_supcon.item(), images.size(0))
        proto_meter.update(loss_proto.item(), images.size(0))
        center_meter.update(loss_center.item(), images.size(0))
        radius_meter.update(loss_radius.item(), images.size(0))
        center_margin_meter.update(loss_center_margin.item(), images.size(0))
        proto_repulsion_meter.update(loss_proto_repulsion.item(), images.size(0))
        proxy_meter.update(loss_proxy.item(), images.size(0))
        pseudo_meter.update(loss_pseudo.item(), images.size(0))
        energy_meter.update(loss_energy.item(), images.size(0))
        angular_meter.update(loss_angular.item(), images.size(0))
        proxy_anchor_meter.update(loss_proxy_anchor.item(), images.size(0))
        hard_proxy_margin_meter.update(loss_hard_proxy_margin.item(), images.size(0))
        reciprocal_meter.update(loss_reciprocal.item(), images.size(0))
    stats = {
        "ce": ce_meter.avg,
        "unc": unc_meter.avg,
        "mixup_alpha": mixup_alpha,
        "mixup_coefficient_mean": mixup_coefficient_meter.avg,
        "rejection_ce": rejection_ce_meter.avg,
        "rejection_supcon": rejection_supcon_meter.avg,
        "rejection_center": rejection_center_meter.avg,
        "structure_supcon": structure_supcon_meter.avg,
        "proto": proto_meter.avg,
        "center": center_meter.avg,
        "radius": radius_meter.avg,
        "center_margin": center_margin_meter.avg,
        "proto_repulsion": proto_repulsion_meter.avg,
        "proxy": proxy_meter.avg,
        "pseudo": pseudo_meter.avg,
        "energy": energy_meter.avg,
        "angular": angular_meter.avg,
        "angular_active_ratio": angular_active_meter.avg,
        "proxy_anchor": proxy_anchor_meter.avg,
        "hard_proxy_margin": hard_proxy_margin_meter.avg,
        "reciprocal": reciprocal_meter.avg,
    }
    if audit_ce_encoder_gradient_first_batch:
        stats["ce_encoder_gradient_norm_first_batch"] = float(
            ce_encoder_gradient_norm_first_batch or 0.0
        )
    return stats


@torch.no_grad()
def teacher_kd_uncertainty(
    teacher,
    images: torch.Tensor,
    source: str = "head",
    mc_samples: int = 4,
    logits_source: str = "source",
):
    """Return teacher outputs and the uncertainty used by KD.

    The historical ``head`` source is the learned uncertainty head.  The MC
    sources use stochastic dropout passes and normalize entropy by log(K),
    making the result comparable to the head's [0, 1] output.  This helper is
    deliberately separate so the uncertainty source can be unit-tested and
    audited independently from the large student-training loop.
    """
    if source not in {"head", "mc_epistemic", "mc_predictive_entropy"}:
        raise ValueError(
            "source must be 'head', 'mc_epistemic', or 'mc_predictive_entropy'"
        )
    if (source != "head" or logits_source == "mc_mean") and int(mc_samples) < 2:
        raise ValueError("mc_samples must be at least 2 for MC uncertainty")
    if logits_source not in {"source", "deterministic", "mc_mean"}:
        raise ValueError(
            "logits_source must be 'source', 'deterministic', or 'mc_mean'"
        )
    outputs = teacher(images)
    logits = outputs["logits"]
    uncertainty = outputs["uncertainty"]
    needs_mc = source != "head" or logits_source == "mc_mean"
    if not needs_mc:
        return outputs, logits, uncertainty
    # MC dropout is an estimator here, not an extra source of randomness for
    # the student optimizer/data pipeline. Restore CPU and relevant CUDA RNGs.
    devices = []
    if images.is_cuda:
        device_index = (
            images.device.index
            if images.device.index is not None
            else torch.cuda.current_device()
        )
        devices = [device_index]
    with torch.random.fork_rng(devices=devices):
        mc = teacher.mc_predict(images, mc_samples=int(mc_samples))
    if logits_source == "mc_mean" or (logits_source == "source" and source != "head"):
        logits = mc["mean_logits"]
    if source != "head":
        normalizer = max(float(outputs["logits"].size(-1)), 2.0)
        uncertainty = (
            mc["epistemic"]
            if source == "mc_epistemic"
            else mc["predictive_entropy"]
        )
        uncertainty = (
            uncertainty / outputs["logits"].new_tensor(normalizer).log()
        ).clamp(0.0, 1.0)
    return outputs, logits, uncertainty


def unpack_discovery_training_batch(batch, allow_label_diagnostics: bool = False):
    """Return paired views and, only when requested, hidden diagnostic labels."""
    if len(batch) == 2:
        return batch[0], batch[1], None, None
    if len(batch) != 5:
        raise ValueError(
            "discovery training batches must contain either two views "
            "or two views plus three metadata fields"
        )
    if not allow_label_diagnostics:
        return batch[0], batch[1], None, None
    return batch[0], batch[1], batch[3], batch[4]


def train_one_epoch_student(
    student,
    teacher,
    loader,
    optimizer,
    device,
    alpha_unc: float = 0.1,
    alpha_rejection_known_ce: float = 0.0,
    alpha_rejection_episode_pseudonovel: float = 0.0,
    rejection_episode_holdout_fraction: float = 0.25,
    rejection_episode_uncertainty_weight: float = 1.0,
    rejection_episode_seed: int | None = None,
    alpha_rejection_supcon: float = 0.0,
    alpha_rejection_superclass_supcon: float = 0.0,
    rejection_coarse_by_known_label=None,
    alpha_rejection_center: float = 0.0,
    alpha_rejection_decorrelation: float = 0.0,
    alpha_rejection_variance_floor: float = 0.0,
    rejection_variance_floor: float = 0.05,
    alpha_rejection_kd: float = 0.0,
    alpha_rejection_feat_kd: float = 0.0,
    alpha_rejection_relational_kd: float = 0.0,
    alpha_rejection_confidence_relational_kd: float = 0.0,
    rejection_relational_kd_drop_quantile: float = 0.25,
    rejection_feature_kd_weighting: str = "inherit",
    alpha_discovery_rejection_pu_feature_margin: float = 0.0,
    discovery_rejection_pu_risk: str = "hard_nnpu",
    discovery_rejection_pu_softness: float = 0.05,
    alpha_discovery_rejection_boundary: float = 0.0,
    alpha_kd: float = 1.0,
    alpha_feat_kd: float = 0.0,
    alpha_centered_feat_kd: float = 0.0,
    alpha_class_center_feat_kd: float = 0.0,
    alpha_class_holdout_proxy: float = 0.0,
    class_holdout_proxy_fraction: float = 0.25,
    class_holdout_proxy_margin: float = 0.2,
    alpha_relational_kd: float = 0.0,
    alpha_classification_view_consistency: float = 0.0,
    paired_classification_views: bool = False,
    alpha_supcon: float = 0.1,
    alpha_raw_supcon: float = 0.0,
    alpha_structure_supcon: float = 0.0,
    alpha_proto: float = 0.0,
    alpha_center: float = 0.0,
    alpha_radius: float = 0.0,
    radius: float = 0.2,
    alpha_center_margin: float = 0.0,
    center_margin: float = 0.1,
    alpha_proto_repulsion: float = 0.0,
    proto_repulsion_margin: float = 0.0,
    alpha_proxy: float = 0.0,
    alpha_pseudo: float = 0.0,
    alpha_energy: float = 0.0,
    alpha_vos: float = 0.0,
    alpha_vos_rejection: float = 0.0,
    vos_mode: str = "gaussian",
    vos_gaussian_stats: Dict[str, torch.Tensor] | None = None,
    vos_tail_scale: float = 1.5,
    vos_noise_scale: float = 0.25,
    vos_interclass_pairing: str = "random",
    vos_detach_source: bool = True,
    vos_boundary_fraction: float = 1.0,
    vos_uniform_weight: float = 0.25,
    pseudo_mode: str = "strong",
    pseudo_feature_noise: float = 0.05,
    uncertainty_target_mode: str = "confidence",
    temperature: float = 2.0,
    teacher_target_temperature: float = 1.0,
    kd_mode: str = "uncertainty",
    kd_uncertainty_source: str = "head",
    kd_mc_samples: int = 4,
    kd_logits_source: str = "source",
    uncertainty_weight_mode: str = "raw",
    uncertainty_weight_min: float | None = None,
    uncertainty_weight_max: float | None = None,
    kd_quality_floor: float = 0.25,
    kd_quality_power: float = 1.0,
    kd_quality_weight_mode: str = "mean_normalized",
    audit_loss_gradients: bool = False,
    audit_ce_encoder_gradient_first_batch: bool = False,
    allow_discovery_label_diagnostics: bool = False,
    rejection_gradient_conflict_mode: str = "off",
    discovery_loader=None,
    alpha_discovery: float = 0.0,
    alpha_discovery_unknown: float = 0.0,
    alpha_discovery_energy: float = 0.0,
    alpha_discovery_energy_pu: float = 0.0,
    discovery_energy_pu_known_prior: float = 0.2,
    discovery_energy_pu_risk: str = "hard_nnpu",
    discovery_energy_pu_softness: float = 0.05,
    alpha_discovery_uniform: float = 0.0,
    alpha_discovery_feature_consistency: float = 0.0,
    alpha_discovery_rejection_consistency: float = 0.0,
    alpha_discovery_rejection_score_consistency: float = 0.0,
    alpha_discovery_rejection_rank_consistency: float = 0.0,
    discovery_rejection_rank_gap: float = 0.05,
    discovery_rejection_rank_max_pairs: int = 2048,
    alpha_discovery_projection_consistency: float = 0.0,
    alpha_discovery_feature_margin: float = 0.0,
    discovery_feature_margin: float = 0.2,
    alpha_discovery_rejection_feature_margin: float = 0.0,
    discovery_rejection_feature_margin: float = 0.2,
    alpha_discovery_rejection_feature_separation: float = 0.0,
    discovery_rejection_feature_separation_margin: float = 0.0,
    discovery_rejection_feature_separation_temperature: float = 0.1,
    alpha_discovery_uncertainty_feature_margin: float = 0.0,
    discovery_uncertainty_feature_margin: float = 0.2,
    discovery_feature_margin_weight_source: str = "uncertainty",
    discovery_feature_margin_weight_power: float = 1.0,
    discovery_uncertainty_feature_margin_mode: str = "soft_weighted",
    alpha_discovery_objectosphere: float = 0.0,
    objectosphere_known_radius: float = 10.0,
    objectosphere_unknown_weight: float = 1.0,
    alpha_discovery_feature_separation: float = 0.0,
    discovery_feature_separation_margin: float = 0.0,
    discovery_feature_separation_temperature: float = 0.1,
    discovery_feature_candidate_gating: bool = False,
    discovery_cross_view_gating: bool = False,
    discovery_single_view_candidate_gating: bool = False,
    discovery_cross_view_aggregation: str = "intersection",
    discovery_feature_candidate_space: str = "shared",
    discovery_feature_candidate_soft_floor: float = 0.25,
    discovery_pool_mode: str = "unknown",
    alpha_discovery_boundary: float = 0.0,
    discovery_boundary_mode: str = "pure",
    discovery_boundary_known_prior: float = 0.2,
    discovery_boundary_pu_risk: str = "hard_nnpu",
    discovery_boundary_pu_softness: float = 0.05,
    discovery_boundary_margin: float = 0.2,
    discovery_boundary_prototype_weight: float = 0.5,
    discovery_boundary_temperature: float = 0.1,
    alpha_discovery_knn_boundary: float = 0.0,
    discovery_knn_support=None,
    alpha_discovery_rejection_knn_boundary: float = 0.0,
    rejection_knn_support=None,
    discovery_knn_k: int = 5,
    discovery_knn_margin: float = 0.02,
    discovery_knn_soft_weighting: bool = False,
    discovery_knn_risk: str = "pure",
    discovery_knn_known_prior: float = 0.2,
    discovery_knn_softness: float = 0.05,
    discovery_knn_selection_conditional: bool = False,
    discovery_knn_aggregation: str = "max",
    discovery_knn_temperature: float = 0.1,
    discovery_knn_boundary_objective: str = "outward",
    alpha_discovery_uncertainty_separation: float = 0.0,
    discovery_uncertainty_loss: str = "bce",
    discovery_uncertainty_margin: float = 0.1,
    alpha_discovery_uncertainty_pu: float = 0.0,
    discovery_uncertainty_known_prior: float = 0.2,
    discovery_uncertainty_pu_risk: str = "legacy",
    discovery_uncertainty_pu_weight_source: str = "none",
    discovery_uncertainty_pu_weight_temperature: float = 0.5,
    discovery_uncertainty_pu_weight_power: float = 1.0,
    discovery_uncertainty_pu_detach_features: bool = False,
    alpha_discovery_selective_unknown: float = 0.0,
    alpha_discovery_selective_energy: float = 0.0,
    alpha_angular: float = 0.0,
    angular_margin: float = 0.2,
    angular_scale: float = 16.0,
    angular_correct_only: bool = False,
    alpha_proxy_anchor: float = 0.0,
    proxy_anchor_alpha: float = 32.0,
    proxy_anchor_margin: float = 0.1,
    alpha_hard_proxy_margin: float = 0.0,
    hard_proxy_margin: float = 0.2,
    reciprocal_points=None,
    alpha_reciprocal: float = 0.0,
    reciprocal_margin: float = 0.2,
    discovery_select_ratio: float = 0.25,
    discovery_select_mode: str = "entropy_uncertainty",
    discovery_loss_mode: str = "nt_xent",
    discovery_temperature: float = 0.2,
    energy_margin: float = 1.0,
    energy_temperature: float = 1.0,
    proxy_temperature: float = 0.1,
    discovery_selection_model=None,
    discovery_selection_model_updates_ema: bool = True,
    discovery_ema_decay: float = 0.99,
    alpha_discovery_known_consistency: float = 0.0,
    discovery_known_consistency_confidence: float = 0.8,
    discovery_known_consistency_target: str = "ema",
    discovery_known_consistency_gate: str = "confidence",
    discovery_known_consistency_support=None,
    discovery_known_consistency_support_multiplier: float = 1.0,
    discovery_known_consistency_uncertainty_max: float | None = None,
    discovery_known_consistency_uncertainty_source: str = "head",
    discovery_known_consistency_uncertainty_mc_samples: int = 4,
    discovery_neighbor_filter: bool = False,
    discovery_neighbor_k: int = 5,
    discovery_neighbor_min_votes: int = 2,
    discovery_soft_weighting: bool = False,
    discovery_neighbor_temperature: float = 0.5,
    novel_head=None,
    alpha_joint_discovery: float = 0.0,
    joint_confidence_threshold: float = 0.6,
    joint_assignment_temperature: float = 1.0,
    alpha_joint_consistency: float = 1.0,
    alpha_joint_balance: float = 0.1,
    alpha_joint_information: float = 0.1,
    alpha_joint_neighbor: float = 0.1,
    alpha_joint_pseudo: float = 0.0,
    alpha_joint_gate: float = 0.0,
    joint_gate_margin: float = 0.1,
    joint_neighbor_k: int = 5,
    alpha_joint_proto_repulsion: float = 0.0,
    joint_proto_repulsion_margin: float = 0.0,
    joint_space: str = "novel",
    alpha_joint_known_ce: float = 0.1,
    joint_known_temperature: float = 1.0,
    joint_mixed_residual: bool = False,
    joint_residual_temperature: float = 1.0,
    joint_residual_floor: float = 0.0,
    joint_residual_view_agreement: bool = False,
    joint_novel_mass: bool = False,
    joint_novel_weight_floor: float = 0.0,
    joint_novel_neighbor_support: bool = False,
    joint_novel_neighbor_k: int = 5,
    joint_novel_ema_weights: bool = False,
    joint_weighted_sinkhorn: bool = True,
    alpha_joint_memory_neighbor: float = 0.0,
    joint_memory_size: int = 4096,
    joint_memory_k: int = 5,
    joint_memory_temperature: float = 0.2,
    joint_memory_warmup_size: int = 256,
    joint_memory_bank: dict | None = None,
    joint_global_assignment: bool = False,
    joint_global_assignment_memory_weight: float = 1.0,
    joint_global_assignment_iterations: int = 3,
    joint_pseudo_target_mode: str = "hard",
    joint_pseudo_target_model=None,
    joint_pseudo_target_novel_head=None,
    joint_pseudo_target_decay: float = 0.99,
    joint_known_class_prior: float | None = None,
    alpha_joint_novel_margin: float = 0.0,
    joint_novel_margin: float = 0.2,
    joint_candidate_gating: bool = False,
    joint_candidate_ratio: float = 0.25,
    joint_candidate_mode: str = "consensus",
    joint_candidate_neighbor_filter: bool = False,
    joint_candidate_neighbor_k: int = 5,
    joint_candidate_min_votes: int = 2,
    joint_candidate_soft_weighting: bool = False,
    joint_candidate_weight_floor: float = 0.05,
    joint_mixed_known_consistency: bool = False,
    alpha_joint_known_consistency: float = 0.0,
    joint_known_confidence_threshold: float = 0.8,
    joint_known_target: str = "ema",
    outlier_loader=None,
    alpha_outlier_uniform: float = 0.0,
    alpha_outlier_energy: float = 0.0,
    alpha_outlier_uncertainty: float = 0.0,
    alpha_outlier_feature_margin: float = 0.0,
    outlier_feature_margin: float = 0.2,
    alpha_outlier_rejection_feature_margin: float = 0.0,
    outlier_rejection_feature_margin: float = 0.2,
    alpha_outlier_rejection_uniform: float = 0.0,
    freeze_bn_stats: bool = False,
):
    if float(alpha_classification_view_consistency) < 0.0:
        raise ValueError("alpha_classification_view_consistency must be non-negative")
    if alpha_classification_view_consistency > 0.0 and not paired_classification_views:
        raise ValueError(
            "classification view consistency requires paired_classification_views"
        )
    if rejection_gradient_conflict_mode not in {
        "off",
        "project_auxiliary",
        "project_auxiliary_componentwise",
    }:
        raise ValueError(
            "rejection_gradient_conflict_mode must be off, project_auxiliary, "
            "or project_auxiliary_componentwise"
        )
    if (
        rejection_gradient_conflict_mode != "off"
        and not getattr(student, "independent_rejection_encoder_enabled", False)
    ):
        raise ValueError(
            "rejection gradient conflict projection requires an independent rejection encoder"
        )
    if kd_uncertainty_source not in {"head", "mc_epistemic", "mc_predictive_entropy"}:
        raise ValueError(
            "kd_uncertainty_source must be 'head', 'mc_epistemic', "
            "or 'mc_predictive_entropy'"
        )
    if kd_uncertainty_source != "head" and int(kd_mc_samples) < 2:
        raise ValueError("kd_mc_samples must be at least 2 for MC uncertainty")
    if kd_logits_source not in {"source", "deterministic", "mc_mean"}:
        raise ValueError("kd_logits_source must be source, deterministic, or mc_mean")
    if kd_logits_source == "mc_mean" and int(kd_mc_samples) < 2:
        raise ValueError("kd_mc_samples must be at least 2 for MC-mean KD logits")
    student.train()
    if freeze_bn_stats:
        freeze_batchnorm_stats(student)
    teacher.eval()
    ce_meter = AverageMeter()
    kd_meter = AverageMeter()
    kd_target_meter = AverageMeter()
    kd_non_target_meter = AverageMeter()
    kd_non_target_weighted_meter = AverageMeter()
    student_classifier_update_meter = AverageMeter()
    kd_weight_mean_meter = AverageMeter()
    kd_weight_std_meter = AverageMeter()
    kd_weight_ess_meter = AverageMeter()
    kd_selective_active_fraction_meter = AverageMeter()
    kd_target_repair_mean_meter = AverageMeter()
    kd_error_repair_active_fraction_meter = AverageMeter()
    kd_error_repair_mean_meter = AverageMeter()
    kd_confidence_target_repair_mean_meter = AverageMeter()
    feat_kd_meter = AverageMeter()
    centered_feat_kd_meter = AverageMeter()
    centered_feat_kd_active_fraction_meter = AverageMeter()
    class_center_feat_kd_meter = AverageMeter()
    class_center_feat_kd_active_fraction_meter = AverageMeter()
    class_holdout_proxy_meter = AverageMeter()
    class_holdout_proxy_active_fraction_meter = AverageMeter()
    classification_view_consistency_meter = AverageMeter()
    relational_kd_meter = AverageMeter()
    unc_meter = AverageMeter()
    rejection_ce_meter = AverageMeter()
    rejection_episode_pseudonovel_meter = AverageMeter()
    rejection_episode_pseudonovel_fraction_meter = AverageMeter()
    rejection_supcon_meter = AverageMeter()
    rejection_superclass_supcon_meter = AverageMeter()
    rejection_center_meter = AverageMeter()
    rejection_decorrelation_meter = AverageMeter()
    rejection_variance_floor_meter = AverageMeter()
    rejection_kd_meter = AverageMeter()
    rejection_feat_kd_meter = AverageMeter()
    rejection_relational_kd_meter = AverageMeter()
    rejection_confidence_relational_kd_meter = AverageMeter()
    rejection_confidence_relational_kd_gate_meter = AverageMeter()
    sc_meter = AverageMeter()
    raw_sc_meter = AverageMeter()
    structure_supcon_meter = AverageMeter()
    proto_meter = AverageMeter()
    center_meter = AverageMeter()
    radius_meter = AverageMeter()
    center_margin_meter = AverageMeter()
    proto_repulsion_meter = AverageMeter()
    proxy_meter = AverageMeter()
    pseudo_meter = AverageMeter()
    energy_meter = AverageMeter()
    vos_meter = AverageMeter()
    vos_rejection_meter = AverageMeter()
    discovery_meter = AverageMeter()
    discovery_unknown_meter = AverageMeter()
    discovery_energy_meter = AverageMeter()
    discovery_energy_pu_meter = AverageMeter()
    discovery_uniform_meter = AverageMeter()
    discovery_feature_margin_meter = AverageMeter()
    discovery_rejection_feature_margin_meter = AverageMeter()
    discovery_rejection_feature_separation_meter = AverageMeter()
    discovery_feature_consistency_meter = AverageMeter()
    discovery_rejection_consistency_meter = AverageMeter()
    discovery_rejection_score_consistency_meter = AverageMeter()
    discovery_rejection_rank_consistency_meter = AverageMeter()
    discovery_projection_consistency_meter = AverageMeter()
    discovery_uncertainty_feature_margin_meter = AverageMeter()
    discovery_uncertainty_feature_margin_weight_meter = AverageMeter()
    discovery_objectosphere_meter = AverageMeter()
    discovery_feature_separation_meter = AverageMeter()
    discovery_boundary_meter = AverageMeter()
    discovery_knn_boundary_meter = AverageMeter()
    discovery_rejection_knn_boundary_meter = AverageMeter()
    discovery_uncertainty_separation_meter = AverageMeter()
    discovery_uncertainty_pu_meter = AverageMeter()
    discovery_uncertainty_pu_weight_meter = AverageMeter()
    discovery_rejection_pu_feature_margin_meter = AverageMeter()
    discovery_rejection_boundary_meter = AverageMeter()
    discovery_selective_unknown_meter = AverageMeter()
    discovery_selective_energy_meter = AverageMeter()
    angular_meter = AverageMeter()
    angular_active_meter = AverageMeter()
    proxy_anchor_meter = AverageMeter()
    hard_proxy_margin_meter = AverageMeter()
    reciprocal_meter = AverageMeter()
    discovery_selected_meter = AverageMeter()
    discovery_raw_selected_meter = AverageMeter()
    discovery_neighbor_agreement_meter = AverageMeter()
    discovery_weight_mean_meter = AverageMeter()
    discovery_known_consistency_meter = AverageMeter()
    discovery_known_anchor_ratio_meter = AverageMeter()
    discovery_known_anchor_known_fraction_meter = AverageMeter()
    feature_candidate_ratio_meter = AverageMeter()
    feature_candidate_weight_mean_meter = AverageMeter()
    feature_candidate_known_fraction_meter = AverageMeter()
    feature_candidate_unknown_recall_meter = AverageMeter()
    feature_candidate_known_selection_rate_meter = AverageMeter()
    feature_candidate_view_agreement_meter = AverageMeter()
    # These per-class counters are retrospective diagnostics only.  The raw
    # mixed-pool labels never enter a loss, candidate mask, prior estimate,
    # checkpoint decision, or threshold calibration.
    feature_candidate_novel_selected_by_raw_label = {}
    feature_candidate_novel_total_by_raw_label = {}
    discovery_knn_mixed_selection_rate_meter = AverageMeter()
    discovery_knn_known_selection_rate_meter = AverageMeter()
    discovery_knn_effective_prior_meter = AverageMeter()
    discovery_boundary_effective_prior_meter = AverageMeter()
    joint_meter = AverageMeter()
    joint_consistency_meter = AverageMeter()
    joint_balance_meter = AverageMeter()
    joint_information_meter = AverageMeter()
    joint_neighbor_meter = AverageMeter()
    joint_memory_neighbor_meter = AverageMeter()
    joint_pseudo_meter = AverageMeter()
    joint_assignment_entropy_meter = AverageMeter()
    joint_assignment_max_probability_meter = AverageMeter()
    joint_assignment_active_classes_meter = AverageMeter()
    joint_global_assignment_entropy_meter = AverageMeter()
    joint_global_assignment_max_probability_meter = AverageMeter()
    joint_global_assignment_active_classes_meter = AverageMeter()
    joint_gate_meter = AverageMeter()
    joint_proto_repulsion_meter = AverageMeter()
    joint_known_ce_meter = AverageMeter()
    joint_candidate_meter = AverageMeter()
    joint_known_consistency_meter = AverageMeter()
    joint_residual_weight_meter = AverageMeter()
    joint_novel_mass_weight_meter = AverageMeter()
    joint_novel_weight_min_meter = AverageMeter()
    joint_novel_margin_meter = AverageMeter()
    joint_novel_neighbor_support_meter = AverageMeter()
    outlier_uniform_meter = AverageMeter()
    outlier_energy_meter = AverageMeter()
    outlier_uncertainty_meter = AverageMeter()
    outlier_feature_margin_meter = AverageMeter()
    outlier_rejection_feature_margin_meter = AverageMeter()
    outlier_rejection_uniform_meter = AverageMeter()
    gradient_audit_sums = {}
    gradient_audit_batches = 0
    rejection_gradient_conflict_batches = 0
    rejection_gradient_conflict_total_batches = 0
    rejection_gradient_conflict_projection_sum = 0.0
    rejection_gradient_componentwise_conflict_counts = {}
    rejection_gradient_componentwise_seen_batches = {}
    rejection_gradient_componentwise_total_batches = 0
    rejection_gradient_componentwise_projection_sums = {}
    rejection_gradient_componentwise_active_terms_sum = 0
    encoder_parameters = list(student.encoder.parameters()) if audit_loss_gradients else []
    ce_encoder_gradient_norm_first_batch = None
    classifier_parameters = (
        list(student.classifier.parameters()) if audit_loss_gradients else []
    )
    structure_parameters = []
    if audit_loss_gradients:
        structure_module = getattr(student, "structure_projector", None)
        if structure_module is not None:
            structure_parameters.extend(structure_module.parameters())
    rejection_parameters = []
    if audit_loss_gradients or rejection_gradient_conflict_mode != "off":
        for module_name in (
            "rejection_encoder",
            "rejection_projector",
            "rejection_classifier",
            "rejection_uncertainty_head",
        ):
            module = getattr(student, module_name, None)
            if module is not None:
                rejection_parameters.extend(module.parameters())
    discovery_iter = iter(discovery_loader) if discovery_loader is not None else None
    if joint_memory_bank is None:
        joint_memory_bank = {}
    episode_generator = None
    if alpha_rejection_episode_pseudonovel > 0.0 and rejection_episode_seed is not None:
        episode_generator = torch.Generator(device="cpu")
        episode_generator.manual_seed(int(rejection_episode_seed))
    joint_memory_features = joint_memory_bank.get("features")
    joint_memory_logits = joint_memory_bank.get("logits")
    outlier_iter = iter(outlier_loader) if outlier_loader is not None else None
    for batch in tqdm(loader, desc="student-train", leave=False):
        if paired_classification_views:
            if len(batch) != 5:
                raise ValueError(
                    "paired classification view loader must return two images and "
                    "three metadata fields"
                )
            images, second_images, labels, raw_labels, is_known = batch
            second_images = second_images.to(device)
        else:
            images, labels, raw_labels, is_known, _ = batch
        images = images.to(device)
        labels = labels.to(device)
        with torch.no_grad():
            t_out, teacher_kd_logits, teacher_kd_uncertainty_value = teacher_kd_uncertainty(
                teacher,
                images,
                source=kd_uncertainty_source,
                mc_samples=kd_mc_samples,
                logits_source=kd_logits_source,
            )
            if not math.isfinite(float(teacher_target_temperature)) or float(teacher_target_temperature) <= 0:
                raise ValueError("teacher_target_temperature must be finite and positive")
            if float(teacher_target_temperature) != 1.0:
                from .teacher_temperature import scale_teacher_logits_for_kd

                teacher_kd_logits = scale_teacher_logits_for_kd(
                    teacher_kd_logits, float(teacher_target_temperature)
                )
        if kd_mode == "quality_aware":
            diagnostic_kd_weights = teacher_quality_weights(
                teacher_kd_logits,
                labels,
                floor=kd_quality_floor,
                power=kd_quality_power,
                mode=kd_quality_weight_mode,
            )
        elif kd_mode == "selective":
            diagnostic_kd_weights = teacher_kd_logits.detach().argmax(dim=1).eq(labels).float()
        elif kd_mode == "srd":
            diagnostic_kd_weights = torch.ones_like(labels, dtype=torch.float32)
        elif kd_mode == "uncertainty_target_repair":
            # Target repair changes the detached teacher distribution; it does
            # not reweight the per-sample KD mass.
            diagnostic_kd_weights = torch.ones_like(labels, dtype=torch.float32)
        elif kd_mode == "confidence_target_repair":
            # Confidence target repair changes the detached target, not KD mass.
            diagnostic_kd_weights = torch.ones_like(labels, dtype=torch.float32)
        elif kd_mode in {"teacher_error_repair", "uncertainty_error_repair"}:
            # Error-only target repair changes detached targets, not KD mass.
            diagnostic_kd_weights = torch.ones_like(labels, dtype=torch.float32)
        else:
            diagnostic_kd_weights = uncertainty_weights(
                teacher_kd_uncertainty_value,
                mode=uncertainty_weight_mode,
                uncertainty_weight_min=uncertainty_weight_min,
                uncertainty_weight_max=uncertainty_weight_max,
            )
        kd_weight_ess_fraction = (
            diagnostic_kd_weights.sum().square()
            / (diagnostic_kd_weights.square().sum().clamp_min(1e-12)
               * max(int(diagnostic_kd_weights.numel()), 1))
        )
        s_out = student(images)
        if paired_classification_views:
            second_out = student(second_images)
        else:
            second_out = None
        loss_ce = classification_loss(s_out["logits"], labels)
        if alpha_classification_view_consistency > 0.0:
            if second_out is None:
                raise ValueError(
                    "classification view consistency requires paired_classification_views"
                )
            loss_classification_view_consistency = classification_view_consistency_loss(
                s_out["features"], second_out["features"]
            )
        else:
            loss_classification_view_consistency = s_out["logits"].sum() * 0.0
        episode_pseudo_novel_mask = torch.zeros_like(labels, dtype=torch.bool)
        if alpha_rejection_episode_pseudonovel > 0.0:
            if s_out.get("rejection_logits") is None:
                raise ValueError(
                    "alpha_rejection_episode_pseudonovel requires a rejection branch"
                )
            episode_pseudo_novel_mask, _ = (
                sample_episode_pseudo_novel_mask(
                    labels,
                    holdout_fraction=rejection_episode_holdout_fraction,
                    generator=episode_generator,
                )
            )
        episode_support_mask = ~episode_pseudo_novel_mask
        if uncertainty_target_mode == "teacher":
            uncertainty_logits = s_out["uncertainty"]
            uncertainty_target = teacher_kd_uncertainty_value
            if alpha_rejection_episode_pseudonovel > 0.0:
                uncertainty_logits = uncertainty_logits[episode_support_mask]
                uncertainty_target = uncertainty_target[episode_support_mask]
            loss_unc = teacher_uncertainty_distillation_loss(
                uncertainty_logits, uncertainty_target
            )
        else:
            uncertainty_logits = s_out["uncertainty"]
            uncertainty_class_logits = s_out["logits"]
            uncertainty_labels = labels
            if alpha_rejection_episode_pseudonovel > 0.0:
                uncertainty_logits = uncertainty_logits[episode_support_mask]
                uncertainty_class_logits = uncertainty_class_logits[episode_support_mask]
                uncertainty_labels = labels[episode_support_mask]
            loss_unc = uncertainty_alignment_loss(
                uncertainty_logits, uncertainty_class_logits, uncertainty_labels,
                target_mode=uncertainty_target_mode,
            )
        loss_rejection_ce = s_out["logits"].new_tensor(0.0)
        if alpha_rejection_known_ce > 0.0 and s_out.get("rejection_logits") is not None:
            rejection_ce_logits = s_out["rejection_logits"]
            rejection_ce_labels = labels
            if alpha_rejection_episode_pseudonovel > 0.0:
                rejection_ce_logits = rejection_ce_logits[episode_support_mask]
                rejection_ce_labels = labels[episode_support_mask]
            if rejection_ce_labels.numel() > 0:
                loss_rejection_ce = classification_loss(
                    rejection_ce_logits, rejection_ce_labels
                )
        loss_rejection_episode_pseudonovel = s_out["logits"].new_tensor(0.0)
        if alpha_rejection_episode_pseudonovel > 0.0:
            loss_rejection_episode_pseudonovel = episode_pseudo_novel_rejection_loss(
                s_out["rejection_logits"],
                s_out["uncertainty"],
                episode_pseudo_novel_mask,
                uncertainty_weight=rejection_episode_uncertainty_weight,
            )
        loss_rejection_supcon = s_out["logits"].new_tensor(0.0)
        if alpha_rejection_supcon > 0.0 and s_out.get("rejection_logits") is not None:
            loss_rejection_supcon = supervised_contrastive_loss(
                s_out["rejection_features"], labels
            )
        loss_rejection_superclass_supcon = s_out["logits"].new_tensor(0.0)
        if alpha_rejection_superclass_supcon > 0.0:
            if s_out.get("rejection_logits") is None:
                raise ValueError("superclass-aware rejection SupCon requires a rejection branch")
            if rejection_coarse_by_known_label is None:
                raise ValueError("superclass-aware rejection SupCon requires a known-label coarse map")
            coarse_map = torch.as_tensor(
                rejection_coarse_by_known_label, device=device, dtype=torch.long
            )
            if labels.numel() and ((labels < 0).any() or (labels >= coarse_map.numel()).any()):
                raise ValueError("superclass-aware loss received a label outside the known-class map")
            coarse_labels = coarse_map[labels]
            loss_rejection_superclass_supcon = superclass_aware_supervised_contrastive_loss(
                s_out["rejection_features"], labels, coarse_labels
            )
        loss_rejection_center = s_out["logits"].new_tensor(0.0)
        if alpha_rejection_center > 0.0 and s_out.get("rejection_logits") is not None:
            loss_rejection_center = supervised_center_loss(
                s_out["rejection_features"], labels
            )
        loss_rejection_decorrelation = s_out["logits"].new_tensor(0.0)
        if (
            alpha_rejection_decorrelation > 0.0
            and s_out.get("rejection_logits") is not None
        ):
            loss_rejection_decorrelation = feature_cross_covariance_loss(
                s_out["features"], s_out["rejection_features"]
            )
        loss_rejection_variance_floor = s_out["logits"].new_tensor(0.0)
        if (
            alpha_rejection_variance_floor > 0.0
            and s_out.get("rejection_logits") is not None
        ):
            known_mask = labels >= 0
            if int(known_mask.sum().item()) >= 2:
                loss_rejection_variance_floor = feature_variance_floor_loss(
                    s_out["rejection_features"][known_mask],
                    floor=rejection_variance_floor,
                )
        loss_rejection_kd = s_out["logits"].new_tensor(0.0)
        loss_rejection_feat_kd = s_out["logits"].new_tensor(0.0)
        loss_rejection_relational_kd = s_out["logits"].new_tensor(0.0)
        loss_rejection_confidence_relational_kd = s_out["logits"].new_tensor(0.0)
        rejection_confidence_relational_kd_gate = s_out["logits"].new_tensor(0.0)
        if alpha_rejection_relational_kd > 0.0:
            if s_out.get("rejection_features") is None:
                raise ValueError(
                    "alpha_rejection_relational_kd requires a rejection branch"
                )
            loss_rejection_relational_kd = relational_distance_distillation_loss(
                s_out["rejection_features"], t_out["features"]
            )
        if alpha_rejection_confidence_relational_kd > 0.0:
            if s_out.get("rejection_features") is None:
                raise ValueError(
                    "alpha_rejection_confidence_relational_kd requires a rejection branch"
                )
            loss_rejection_confidence_relational_kd, rejection_confidence_relational_kd_gate = (
                confidence_gated_relational_distance_distillation_loss(
                    s_out["rejection_features"],
                    t_out["features"],
                    teacher_kd_logits,
                    drop_quantile=rejection_relational_kd_drop_quantile,
                )
            )
        if s_out.get("rejection_logits") is not None and t_out.get("rejection_logits") is not None:
            if alpha_rejection_kd > 0.0:
                loss_rejection_kd = distillation_loss(
                    s_out["rejection_logits"],
                    t_out["rejection_logits"],
                    teacher_uncertainty=teacher_kd_uncertainty_value,
                    temperature=temperature,
                    uncertainty_weighted=(kd_mode == "uncertainty"),
                    uncertainty_weight_mode=uncertainty_weight_mode,
                    uncertainty_weight_min=uncertainty_weight_min,
                    uncertainty_weight_max=uncertainty_weight_max,
                )
            if alpha_rejection_feat_kd > 0.0:
                if rejection_feature_kd_weighting not in {
                    "inherit", "uniform", "teacher_uncertainty"
                }:
                    raise ValueError(
                        "rejection_feature_kd_weighting must be inherit, "
                        "uniform, or teacher_uncertainty"
                    )
                use_rejection_feature_uncertainty = (
                    kd_mode == "uncertainty"
                    if rejection_feature_kd_weighting == "inherit"
                    else rejection_feature_kd_weighting == "teacher_uncertainty"
                )
                loss_rejection_feat_kd = feature_distillation_loss(
                    s_out["rejection_features"],
                    t_out["rejection_features"],
                    teacher_uncertainty=(
                        teacher_kd_uncertainty_value
                        if use_rejection_feature_uncertainty
                        else None
                    ),
                    uncertainty_weight_mode=uncertainty_weight_mode,
                    uncertainty_weight_min=uncertainty_weight_min,
                    uncertainty_weight_max=uncertainty_weight_max,
                )
            elif rejection_feature_kd_weighting not in {
                "inherit", "uniform", "teacher_uncertainty"
            }:
                raise ValueError(
                    "rejection_feature_kd_weighting must be inherit, "
                    "uniform, or teacher_uncertainty"
                )
        loss_kd_target = s_out["logits"].new_tensor(0.0)
        loss_kd_non_target = s_out["logits"].new_tensor(0.0)
        loss_kd_non_target_weighted = s_out["logits"].new_tensor(0.0)
        kd_target_repair_mean = s_out["logits"].new_tensor(0.0)
        kd_error_repair_active_fraction = s_out["logits"].new_tensor(0.0)
        kd_error_repair_mean = s_out["logits"].new_tensor(0.0)
        kd_confidence_target_repair_mean = s_out["logits"].new_tensor(0.0)
        if kd_mode in {"decoupled", "uncertainty_decoupled"}:
            (
                loss_kd_target,
                loss_kd_non_target,
                loss_kd_non_target_weighted,
            ) = uncertainty_decoupled_distillation_loss(
                s_out["logits"],
                teacher_kd_logits,
                labels,
                (
                    teacher_kd_uncertainty_value
                    if kd_mode == "uncertainty_decoupled"
                    else None
                ),
                temperature=temperature,
                uncertainty_weight_mode=uncertainty_weight_mode,
                return_components=True,
            )
            loss_kd = loss_kd_target + loss_kd_non_target_weighted
        elif kd_mode == "quality_aware":
            loss_kd = quality_aware_distillation_loss(
                s_out["logits"],
                teacher_kd_logits,
                labels,
                temperature=temperature,
                quality_floor=kd_quality_floor,
                quality_power=kd_quality_power,
                quality_weight_mode=kd_quality_weight_mode,
            )
        elif kd_mode == "uncertainty_target_repair":
            loss_kd, kd_target_repair_mean = uncertainty_target_repair_distillation_loss(
                s_out["logits"],
                teacher_kd_logits,
                labels,
                teacher_kd_uncertainty_value,
                temperature=temperature,
            )
        elif kd_mode == "confidence_target_repair":
            loss_kd, kd_confidence_target_repair_mean = confidence_target_repair_distillation_loss(
                s_out["logits"],
                teacher_kd_logits,
                labels,
                temperature=temperature,
            )
        elif kd_mode in {"teacher_error_repair", "uncertainty_error_repair"}:
            repair_uncertainty = (
                torch.ones_like(teacher_kd_uncertainty_value)
                if kd_mode == "teacher_error_repair"
                else teacher_kd_uncertainty_value
            )
            (
                loss_kd,
                kd_error_repair_active_fraction,
                kd_error_repair_mean,
            ) = uncertainty_error_repair_distillation_loss(
                s_out["logits"],
                teacher_kd_logits,
                labels,
                repair_uncertainty,
                temperature=temperature,
            )
        elif kd_mode == "selective":
            loss_kd, selective_active_fraction = selective_distillation_loss(
                s_out["logits"], teacher_kd_logits, labels, temperature=temperature
            )
        elif kd_mode == "srd":
            loss_kd = semantic_representation_distillation(
                s_out["features"],
                teacher_kd_logits,
                teacher.classifier.weight,
                teacher.classifier.bias,
                temperature=temperature,
            )
        else:
            loss_kd = distillation_loss(
                s_out["logits"],
                teacher_kd_logits,
                teacher_uncertainty=teacher_kd_uncertainty_value,
                temperature=temperature,
                uncertainty_weighted=(kd_mode == "uncertainty"),
                uncertainty_weight_mode=uncertainty_weight_mode,
                uncertainty_weight_min=uncertainty_weight_min,
                uncertainty_weight_max=uncertainty_weight_max,
            )
            selective_active_fraction = s_out["logits"].new_tensor(0.0)
        if kd_mode != "selective":
            selective_active_fraction = s_out["logits"].new_tensor(0.0)
        feature_teacher_uncertainty = (
            teacher_kd_uncertainty_value if kd_mode == "uncertainty" else None
        )
        loss_feat_kd = feature_distillation_loss(
            s_out["proj"],
            t_out["proj"],
            teacher_uncertainty=feature_teacher_uncertainty,
            uncertainty_weight_mode=uncertainty_weight_mode,
            uncertainty_weight_min=uncertainty_weight_min,
            uncertainty_weight_max=uncertainty_weight_max,
        )
        if alpha_centered_feat_kd > 0.0:
            loss_centered_feat_kd = centered_feature_distillation_loss(
                s_out["features"], t_out["features"], labels
            )
            centered_labels = labels >= 0
            centered_active_count = 0
            if centered_labels.any():
                for class_label in torch.unique(labels[centered_labels], sorted=True):
                    class_count = int(
                        (centered_labels & labels.eq(class_label)).sum().item()
                    )
                    if class_count >= 2:
                        centered_active_count += class_count
            centered_feat_kd_active_fraction = centered_active_count / max(
                int(labels.numel()), 1
            )
        else:
            loss_centered_feat_kd = s_out["logits"].new_tensor(0.0)
            centered_feat_kd_active_fraction = 0.0
        if alpha_class_center_feat_kd > 0.0:
            loss_class_center_feat_kd = class_center_feature_distillation_loss(
                s_out["features"], t_out["features"], labels
            )
            class_center_labels = labels >= 0
            class_center_active_count = int(class_center_labels.sum().item())
            class_center_feat_kd_active_fraction = class_center_active_count / max(
                int(labels.numel()), 1
            )
        else:
            loss_class_center_feat_kd = s_out["logits"].new_tensor(0.0)
            class_center_feat_kd_active_fraction = 0.0
        if alpha_class_holdout_proxy > 0.0:
            loss_class_holdout_proxy, class_holdout_proxy_active_fraction = (
                class_holdout_support_margin(
                    s_out["features"],
                    labels,
                    holdout_fraction=class_holdout_proxy_fraction,
                    margin=class_holdout_proxy_margin,
                )
            )
        else:
            loss_class_holdout_proxy = s_out["logits"].new_tensor(0.0)
            class_holdout_proxy_active_fraction = 0.0
        loss_relational_kd = s_out["logits"].new_tensor(0.0)
        if alpha_relational_kd > 0.0:
            loss_relational_kd = relational_distance_distillation_loss(
                s_out["features"], t_out["features"]
            )
        loss_supcon = supervised_contrastive_loss(s_out["proj"], labels)
        loss_raw_supcon = supervised_contrastive_loss(s_out["features"], labels)
        loss_structure_supcon = s_out["logits"].new_tensor(0.0)
        if alpha_structure_supcon > 0.0:
            student_structure = s_out.get("structure_features")
            if student_structure is None:
                raise ValueError(
                    "alpha_structure_supcon requires structure_feature_dim > 0"
                )
            loss_structure_supcon = supervised_contrastive_loss(
                student_structure, labels
            )
        loss_proto = prototype_alignment_loss(s_out["features"], labels, student.classifier.weight)
        loss_center = supervised_center_loss(s_out["features"], labels)
        loss_radius = supervised_radius_loss(s_out["features"], labels, radius=radius)
        loss_center_margin = supervised_center_margin_loss(
            s_out["features"], labels, margin=center_margin
        )
        loss_proto_repulsion = prototype_repulsion_loss(
            student.classifier.weight, similarity_margin=proto_repulsion_margin
        )
        loss_proxy = proxy_contrastive_loss(
            s_out["features"], labels, student.classifier.weight, temperature=proxy_temperature
        )
        pseudo_images = make_pseudo_unknown(images, mode=pseudo_mode)
        pseudo_out = student(pseudo_images)
        pseudo_features = pseudo_out["features"] + pseudo_feature_noise * torch.randn_like(pseudo_out["features"])
        pseudo_rejection_features = pseudo_out.get("rejection_features")
        if pseudo_rejection_features is not None:
            pseudo_rejection_features = pseudo_rejection_features + (
                pseudo_feature_noise * torch.randn_like(pseudo_rejection_features)
            )
        pseudo_logits, pseudo_uncertainty = pseudo_forward_from_features(
            student, pseudo_features, rejection_features=pseudo_rejection_features
        )
        loss_pseudo = pseudo_unknown_loss(pseudo_logits, pseudo_uncertainty)
        loss_energy = energy_margin_loss(
            s_out["logits"], pseudo_logits, margin=energy_margin, temperature=energy_temperature
        )
        loss_vos = s_out["logits"].new_tensor(0.0)
        loss_vos_virtual_path = s_out["logits"].new_tensor(0.0)
        if alpha_vos > 0.0:
            boundary_fraction = float(vos_boundary_fraction)
            if not 0.0 < boundary_fraction <= 1.0:
                raise ValueError("vos_boundary_fraction must be in (0, 1]")
            if vos_mode == "gaussian" and vos_gaussian_stats is not None:
                virtual_features = synthesize_gaussian_virtual_outliers(
                    labels,
                    vos_gaussian_stats["means"],
                    vos_gaussian_stats["variances"],
                    tail_scale=vos_tail_scale,
                )
            elif vos_mode == "batch_center":
                virtual_features = synthesize_virtual_outliers(
                    s_out["features"],
                    labels,
                    student.classifier.weight,
                    tail_scale=vos_tail_scale,
                    noise_scale=vos_noise_scale,
                )
            elif vos_mode == "interclass_mix":
                virtual_features = synthesize_interclass_virtual_outliers(
                    s_out["features"],
                    labels,
                    radial_scale=1.0,
                    partner_strategy=vos_interclass_pairing,
                    detach_source=vos_detach_source,
                )
            else:
                raise ValueError(
                    "Gaussian VOS requires vos_gaussian_stats; use batch_center "
                    "or interclass_mix for online alternatives."
                )
            virtual_logits, virtual_uncertainty = pseudo_forward_from_features(
                student, virtual_features, stochastic=True
            )
            if boundary_fraction < 1.0:
                true_logits = s_out["logits"].gather(1, labels.view(-1, 1)).squeeze(1)
                competitor_logits = s_out["logits"].clone()
                competitor_logits.scatter_(1, labels.view(-1, 1), -float("inf"))
                known_margin = true_logits - competitor_logits.max(dim=1).values
                keep_count = max(1, int(round(boundary_fraction * known_margin.numel())))
                keep_indices = torch.topk(
                    known_margin.detach(), k=keep_count, largest=False
                ).indices
                boundary_weight = torch.zeros_like(known_margin)
                boundary_weight[keep_indices] = 1.0
            else:
                boundary_weight = None
            loss_vos = weighted_energy_margin_loss(
                s_out["logits"],
                virtual_logits,
                outlier_weight=boundary_weight,
                margin=energy_margin,
                temperature=energy_temperature,
            )
            # Isolate the gradient that flows through construction of virtual
            # features. Detaching known logits removes the separate, real-known
            # branch of the energy-margin objective from this diagnostic.
            loss_vos_virtual_path = weighted_energy_margin_loss(
                s_out["logits"].detach(),
                virtual_logits,
                outlier_weight=boundary_weight,
                margin=energy_margin,
                temperature=energy_temperature,
            )
            if vos_uniform_weight > 0.0:
                loss_vos = loss_vos + float(vos_uniform_weight) * outlier_exposure_uniform_loss(
                    virtual_logits
                )
                loss_vos_virtual_path = loss_vos_virtual_path + (
                    float(vos_uniform_weight)
                    * outlier_exposure_uniform_loss(virtual_logits)
                )
            # VOS candidates are auxiliary unknown-like features.  The energy
            # term above only trains the classifier head; this optional term
            # sends an explicit signal to the rejector used by detection.
            # Keep it disabled by default because synthetic candidates are not
            # guaranteed to be true unknowns.
            loss_vos_rejection = weighted_unknown_bce(
                virtual_uncertainty,
                weight=boundary_weight,
            )
        else:
            loss_vos_rejection = s_out["logits"].new_tensor(0.0)
        angular_mask = (
            s_out["logits"].argmax(dim=-1).eq(labels)
            if angular_correct_only
            else None
        )
        loss_angular = angular_margin_loss(
            s_out["features"], labels, student.classifier.weight,
            margin=angular_margin, scale=angular_scale,
            sample_mask=angular_mask,
        )
        angular_active_meter.update(
            angular_mask.float().mean().item() if angular_mask is not None else 1.0,
            images.size(0),
        )
        loss_proxy_anchor = proxy_anchor_loss(
            s_out["features"], labels, student.classifier.weight,
            alpha=proxy_anchor_alpha, margin=proxy_anchor_margin,
        )
        loss_hard_proxy_margin = hard_proxy_margin_loss(
            s_out["features"], labels, student.classifier.weight,
            margin=hard_proxy_margin,
        )
        loss_reciprocal = s_out["logits"].new_tensor(0.0)
        loss_discovery = s_out["logits"].new_tensor(0.0)
        loss_discovery_unknown = s_out["logits"].new_tensor(0.0)
        loss_discovery_energy = s_out["logits"].new_tensor(0.0)
        loss_discovery_energy_pu = s_out["logits"].new_tensor(0.0)
        loss_discovery_uniform = s_out["logits"].new_tensor(0.0)
        loss_discovery_feature_margin = s_out["logits"].new_tensor(0.0)
        loss_discovery_rejection_feature_margin = s_out["logits"].new_tensor(0.0)
        loss_discovery_rejection_feature_separation = s_out["logits"].new_tensor(0.0)
        loss_discovery_feature_consistency = s_out["logits"].new_tensor(0.0)
        loss_discovery_rejection_consistency = s_out["logits"].new_tensor(0.0)
        loss_discovery_rejection_score_consistency = s_out["logits"].new_tensor(0.0)
        loss_discovery_rejection_rank_consistency = s_out["logits"].new_tensor(0.0)
        loss_discovery_projection_consistency = s_out["logits"].new_tensor(0.0)
        loss_discovery_uncertainty_feature_margin = s_out["logits"].new_tensor(0.0)
        loss_discovery_objectosphere = s_out["logits"].new_tensor(0.0)
        loss_discovery_feature_separation = s_out["logits"].new_tensor(0.0)
        loss_discovery_boundary = s_out["logits"].new_tensor(0.0)
        loss_discovery_knn_boundary = s_out["logits"].new_tensor(0.0)
        loss_discovery_rejection_knn_boundary = s_out["logits"].new_tensor(0.0)
        loss_discovery_uncertainty_separation = s_out["logits"].new_tensor(0.0)
        loss_discovery_uncertainty_pu = s_out["logits"].new_tensor(0.0)
        loss_discovery_rejection_pu_feature_margin = s_out["logits"].new_tensor(0.0)
        loss_discovery_rejection_boundary = s_out["logits"].new_tensor(0.0)
        loss_discovery_selective_unknown = s_out["logits"].new_tensor(0.0)
        loss_discovery_selective_energy = s_out["logits"].new_tensor(0.0)
        loss_joint_discovery = s_out["logits"].new_tensor(0.0)
        joint_consistency = s_out["logits"].new_tensor(0.0)
        joint_balance = s_out["logits"].new_tensor(0.0)
        joint_information = s_out["logits"].new_tensor(0.0)
        joint_neighbor = s_out["logits"].new_tensor(0.0)
        joint_memory_neighbor = s_out["logits"].new_tensor(0.0)
        joint_pseudo = s_out["logits"].new_tensor(0.0)
        joint_assignment_entropy = s_out["logits"].new_tensor(0.0)
        joint_assignment_max_probability = s_out["logits"].new_tensor(0.0)
        joint_assignment_active_classes = s_out["logits"].new_tensor(0.0)
        joint_global_assignment_entropy = s_out["logits"].new_tensor(0.0)
        joint_global_assignment_max_probability = s_out["logits"].new_tensor(0.0)
        joint_global_assignment_active_classes = s_out["logits"].new_tensor(0.0)
        joint_gate = s_out["logits"].new_tensor(0.0)
        joint_proto_repulsion = s_out["logits"].new_tensor(0.0)
        loss_joint_known_ce = s_out["logits"].new_tensor(0.0)
        loss_joint_known_consistency = s_out["logits"].new_tensor(0.0)
        loss_discovery_known_consistency = s_out["logits"].new_tensor(0.0)
        loss_joint_novel_margin = s_out["logits"].new_tensor(0.0)
        joint_candidate_ratio_value = 0.0
        joint_residual_weight_value = 0.0
        joint_novel_mass_weight_value = 0.0
        joint_novel_margin_value = 0.0
        joint_novel_neighbor_support_value = 0.0
        joint_sample_weights = None
        first_selection_out = None
        second_selection_out = None
        main_novel_logits = None
        first_target_joint_logits = None
        second_target_joint_logits = None
        loss_outlier_uniform = s_out["logits"].new_tensor(0.0)
        loss_outlier_energy = s_out["logits"].new_tensor(0.0)
        loss_outlier_uncertainty = s_out["logits"].new_tensor(0.0)
        loss_outlier_feature_margin = s_out["logits"].new_tensor(0.0)
        loss_outlier_rejection_feature_margin = s_out["logits"].new_tensor(0.0)
        loss_outlier_rejection_uniform = s_out["logits"].new_tensor(0.0)
        if outlier_iter is not None and (
            alpha_outlier_uniform > 0.0
            or alpha_outlier_energy > 0.0
            or alpha_outlier_uncertainty > 0.0
            or alpha_outlier_feature_margin > 0.0
            or alpha_outlier_rejection_feature_margin > 0.0
            or alpha_outlier_rejection_uniform > 0.0
        ):
            try:
                outlier_images, _ = next(outlier_iter)
            except StopIteration:
                outlier_iter = iter(outlier_loader)
                outlier_images, _ = next(outlier_iter)
            outlier_out = student(outlier_images.to(device, non_blocking=True))
            if alpha_outlier_uniform > 0.0:
                loss_outlier_uniform = outlier_exposure_uniform_loss(outlier_out["logits"])
            if alpha_outlier_energy > 0.0:
                loss_outlier_energy = energy_margin_loss(
                    s_out["logits"], outlier_out["logits"],
                    margin=energy_margin, temperature=energy_temperature,
                )
            if alpha_outlier_uncertainty > 0.0:
                loss_outlier_uncertainty = F.binary_cross_entropy(
                    outlier_out["uncertainty"].clamp(1e-6, 1.0 - 1e-6),
                    torch.ones_like(outlier_out["uncertainty"]),
                )
            if alpha_outlier_feature_margin > 0.0:
                loss_outlier_feature_margin = unknown_feature_margin_loss(
                    outlier_out["features"],
                    student.classifier.weight,
                    similarity_margin=outlier_feature_margin,
                )
            if alpha_outlier_rejection_feature_margin > 0.0:
                if outlier_out.get("rejection_logits") is None:
                    raise ValueError(
                        "outlier rejection feature margin requires "
                        "--rejection-feature-dim > 0"
                    )
                loss_outlier_rejection_feature_margin = unknown_feature_margin_loss(
                    outlier_out["rejection_features"],
                    student.rejection_classifier.weight,
                    similarity_margin=outlier_rejection_feature_margin,
                )
            if alpha_outlier_rejection_uniform > 0.0:
                if outlier_out.get("rejection_logits") is None:
                    raise ValueError(
                        "outlier rejection uniform loss requires "
                        "--rejection-feature-dim > 0"
                    )
                loss_outlier_rejection_uniform = outlier_exposure_uniform_loss(
                    outlier_out["rejection_logits"]
                )
        if novel_head is not None and alpha_joint_discovery > 0.0:
            main_novel_logits = novel_head(s_out["features"])
            if alpha_joint_proto_repulsion > 0.0:
                joint_proto_repulsion = prototype_repulsion_loss(
                    novel_head.prototypes,
                    similarity_margin=joint_proto_repulsion_margin,
                )
            if joint_space == "unified" and alpha_joint_known_ce > 0.0:
                unified_logits = combine_known_novel_logits(
                    s_out["logits"],
                    main_novel_logits,
                    known_temperature=joint_known_temperature,
                )
                loss_joint_known_ce = classification_loss(unified_logits, labels)
        discovery_selected_ratio = 0.0
        discovery_known_anchor_ratio = 0.0
        discovery_raw_selected_ratio = 0.0
        discovery_neighbor_agreement = 0.0
        discovery_weight_mean = 0.0
        feature_candidate_ratio = 0.0
        feature_candidate_weight_mean = 0.0
        feature_candidate_known_fraction = 0.0
        feature_candidate_unknown_recall = 0.0
        feature_candidate_known_selection_rate = 0.0
        feature_candidate_view_agreement = 0.0
        discovery_knn_mixed_selection_rate = 0.0
        discovery_knn_known_selection_rate = 0.0
        discovery_knn_effective_prior = float(discovery_knn_known_prior)
        discovery_boundary_effective_prior = float(discovery_boundary_known_prior)
        discovery_knn_known_selection_mask = None
        discovery_uncertainty_feature_margin_weight_mean = 0.0
        discovery_uncertainty_pu_weight_mean = 0.0
        if discovery_iter is not None and (
            alpha_discovery > 0.0
            or alpha_discovery_unknown > 0.0
            or alpha_discovery_energy > 0.0
            or alpha_discovery_energy_pu > 0.0
            or alpha_discovery_uniform > 0.0
            or alpha_discovery_feature_consistency > 0.0
            or alpha_discovery_rejection_consistency > 0.0
            or alpha_discovery_rejection_score_consistency > 0.0
            or alpha_discovery_rejection_rank_consistency > 0.0
            or alpha_discovery_projection_consistency > 0.0
            or alpha_discovery_feature_margin > 0.0
            or alpha_discovery_rejection_feature_margin > 0.0
            or alpha_discovery_rejection_feature_separation > 0.0
            or alpha_discovery_uncertainty_feature_margin > 0.0
            or alpha_discovery_objectosphere > 0.0
            or alpha_discovery_feature_separation > 0.0
            or alpha_discovery_boundary > 0.0
            or alpha_discovery_knn_boundary > 0.0
            or alpha_discovery_rejection_knn_boundary > 0.0
            or alpha_discovery_uncertainty_separation > 0.0
            or alpha_discovery_uncertainty_pu > 0.0
            or alpha_discovery_rejection_pu_feature_margin > 0.0
            or alpha_discovery_rejection_boundary > 0.0
            or alpha_discovery_selective_unknown > 0.0
            or alpha_discovery_selective_energy > 0.0
            or alpha_discovery_known_consistency > 0.0
            or alpha_reciprocal > 0.0
            or alpha_joint_discovery > 0.0
        ):
            try:
                discovery_images = next(discovery_iter)
            except StopIteration:
                discovery_iter = iter(discovery_loader)
                discovery_images = next(discovery_iter)
            discovery_is_known = None
            discovery_raw_labels = None
            (
                first_view,
                second_view,
                discovery_raw_labels,
                discovery_is_known,
            ) = unpack_discovery_training_batch(
                discovery_images,
                allow_label_diagnostics=allow_discovery_label_diagnostics,
            )
            first_view = first_view.to(device)
            second_view = second_view.to(device)
            first_out = student(first_view)
            second_out = student(second_view)
            if alpha_discovery_rejection_score_consistency > 0.0:
                # The uncertainty head is the trainable scalar proxy for the
                # final rejection risk. Aligning this scalar preserves the
                # risk ordering target without forcing the full rejection
                # feature vectors to coincide.
                loss_discovery_rejection_score_consistency = (
                    discovery_scalar_consistency_loss(
                        first_out["uncertainty"], second_out["uncertainty"]
                    )
                )
            if alpha_discovery_known_consistency > 0.0:
                if discovery_pool_mode != "mixed":
                    raise ValueError(
                        "alpha_discovery_known_consistency requires "
                        "discovery_pool_mode='mixed'"
                    )
                if discovery_known_consistency_uncertainty_source not in {
                    "head",
                    "mc_epistemic",
                    "mc_predictive_entropy",
                }:
                    raise ValueError(
                        "discovery_known_consistency_uncertainty_source must be "
                        "head, mc_epistemic, or mc_predictive_entropy"
                    )
                if (
                    discovery_known_consistency_uncertainty_source != "head"
                    and int(discovery_known_consistency_uncertainty_mc_samples) < 2
                ):
                    raise ValueError(
                        "MC known-anchor uncertainty requires at least 2 samples"
                    )
                if discovery_known_consistency_target == "teacher":
                    with torch.no_grad():
                        if discovery_known_consistency_uncertainty_source == "head":
                            first_target = teacher(first_view)
                            second_target = teacher(second_view)
                            first_target_logits = first_target["logits"]
                            second_target_logits = second_target["logits"]
                            first_target_uncertainty = first_target["uncertainty"]
                            second_target_uncertainty = second_target["uncertainty"]
                        else:
                            (
                                first_target,
                                first_target_logits,
                                first_target_uncertainty,
                            ) = teacher_kd_uncertainty(
                                teacher,
                                first_view,
                                source=discovery_known_consistency_uncertainty_source,
                                mc_samples=discovery_known_consistency_uncertainty_mc_samples,
                            )
                            (
                                second_target,
                                second_target_logits,
                                second_target_uncertainty,
                            ) = teacher_kd_uncertainty(
                                teacher,
                                second_view,
                                source=discovery_known_consistency_uncertainty_source,
                                mc_samples=discovery_known_consistency_uncertainty_mc_samples,
                            )
                elif discovery_known_consistency_target == "ema":
                    if discovery_selection_model is None:
                        raise ValueError(
                            "EMA known consistency requires "
                            "discovery_selection_model='ema'"
                        )
                    with torch.no_grad():
                        first_target = discovery_selection_model(first_view)
                        second_target = discovery_selection_model(second_view)
                    first_target_logits = first_target["logits"]
                    second_target_logits = second_target["logits"]
                    first_target_uncertainty = first_target["uncertainty"]
                    second_target_uncertainty = second_target["uncertainty"]
                else:
                    raise ValueError(
                        "discovery_known_consistency_target must be 'ema' or 'teacher'"
                    )
                first_target_probs = first_target_logits.detach().softmax(dim=-1)
                second_target_probs = second_target_logits.detach().softmax(dim=-1)
                first_target_labels = first_target_probs.argmax(dim=-1)
                second_target_labels = second_target_probs.argmax(dim=-1)
                target_confidence = 0.5 * (
                    first_target_probs.max(dim=-1).values
                    + second_target_probs.max(dim=-1).values
                )
                known_anchor_mask = (
                    (first_target_labels == second_target_labels)
                    & (target_confidence >= float(discovery_known_consistency_confidence))
                )
                gate = str(discovery_known_consistency_gate).strip().lower()
                if gate not in {"confidence", "prototype", "support", "prototype_support"}:
                    raise ValueError(
                        "discovery_known_consistency_gate must be one of "
                        "confidence, prototype, support, prototype_support"
                    )
                if gate != "confidence":
                    if discovery_known_consistency_support is None:
                        raise ValueError(
                            "prototype/support known-anchor gates require a known support bank"
                        )
                    first_support = known_anchor_support_mask(
                        first_out["features"],
                        first_target_labels,
                        discovery_known_consistency_support,
                        multiplier=discovery_known_consistency_support_multiplier,
                        use_prototype=gate in {"prototype", "prototype_support"},
                        use_knn=gate in {"support", "prototype_support"},
                    )
                    second_support = known_anchor_support_mask(
                        second_out["features"],
                        second_target_labels,
                        discovery_known_consistency_support,
                        multiplier=discovery_known_consistency_support_multiplier,
                        use_prototype=gate in {"prototype", "prototype_support"},
                        use_knn=gate in {"support", "prototype_support"},
                    )
                    known_anchor_mask = known_anchor_mask & first_support & second_support
                if discovery_known_consistency_uncertainty_max is not None:
                    target_uncertainty = 0.5 * (
                        first_target_uncertainty.detach()
                        + second_target_uncertainty.detach()
                    )
                    known_anchor_mask = known_anchor_mask & (
                        target_uncertainty <= float(discovery_known_consistency_uncertainty_max)
                    )
                discovery_known_anchor_ratio = known_anchor_mask.float().mean().item()
                if discovery_is_known is not None:
                    anchor_count = known_anchor_mask.sum()
                    if anchor_count > 0:
                        anchor_known_fraction = (
                            discovery_is_known.to(device).bool()[known_anchor_mask]
                            .float()
                            .mean()
                            .item()
                        )
                    else:
                        anchor_known_fraction = 0.0
                else:
                    anchor_known_fraction = 0.0
                loss_discovery_known_consistency = known_pseudo_label_consistency_loss(
                    first_out["logits"],
                    second_out["logits"],
                    first_target_labels,
                    mask=known_anchor_mask,
                )
            if alpha_discovery_feature_consistency > 0.0:
                # Keep the backbone representation stable across augmentations
                # without assigning pseudo labels to the mixed pool. This is
                # intentionally separate from projection-space NT-Xent and
                # from the unknown-vs-known margin.
                loss_discovery_feature_consistency = discovery_consistency_loss(
                    first_out["features"], second_out["features"]
                )
            if alpha_discovery_projection_consistency > 0.0:
                # Keep discovery geometry in the projection head while
                # blocking this auxiliary objective from changing the shared
                # backbone used by known/unknown rejection.
                first_discovery_projection = F.normalize(
                    student.projector(first_out["features"].detach()), dim=-1
                )
                second_discovery_projection = F.normalize(
                    student.projector(second_out["features"].detach()), dim=-1
                )
                loss_discovery_projection_consistency = discovery_consistency_loss(
                    first_discovery_projection, second_discovery_projection
                )
            if reciprocal_points is not None and alpha_reciprocal > 0.0:
                loss_reciprocal = 0.5 * (
                    reciprocal_point_loss(
                        s_out["features"], first_out["features"],
                        student.classifier.weight, reciprocal_points,
                        margin=reciprocal_margin,
                    )
                    + reciprocal_point_loss(
                        s_out["features"], second_out["features"],
                        student.classifier.weight, reciprocal_points,
                        margin=reciprocal_margin,
                    )
                )
            joint_mask = None
            if joint_candidate_gating and alpha_joint_discovery > 0.0:
                if discovery_selection_model is None:
                    first_selection_out = first_out
                    second_selection_out = second_out
                else:
                    with torch.no_grad():
                        first_selection_out = discovery_selection_model(first_view)
                        second_selection_out = discovery_selection_model(second_view)
                first_selection_novel_logits = novel_head(first_selection_out["features"])
                second_selection_novel_logits = novel_head(second_selection_out["features"])
                if joint_candidate_soft_weighting:
                    first_weight = compute_joint_candidate_weights(
                        first_selection_out["logits"],
                        first_selection_out["uncertainty"],
                        novel_logits=first_selection_novel_logits,
                        ratio=joint_candidate_ratio,
                        mode=joint_candidate_mode,
                        floor=joint_candidate_weight_floor,
                        known_temperature=joint_known_temperature,
                    )
                    second_weight = compute_joint_candidate_weights(
                        second_selection_out["logits"],
                        second_selection_out["uncertainty"],
                        novel_logits=second_selection_novel_logits,
                        ratio=joint_candidate_ratio,
                        mode=joint_candidate_mode,
                        floor=joint_candidate_weight_floor,
                        known_temperature=joint_known_temperature,
                    )
                    joint_sample_weights = 0.5 * (first_weight + second_weight)
                    joint_candidate_ratio_value = (
                        joint_sample_weights >= 0.5
                    ).float().mean().item()
                else:
                    # Rank the paired views jointly.  Selecting top-k in each
                    # view and intersecting the masks can erase the whole
                    # training signal on small batches, even when both views
                    # agree on the same risk ordering.
                    paired_known_logits = 0.5 * (
                        first_selection_out["logits"] + second_selection_out["logits"]
                    )
                    paired_novel_logits = 0.5 * (
                        first_selection_novel_logits + second_selection_novel_logits
                    )
                    paired_uncertainty = 0.5 * (
                        first_selection_out["uncertainty"]
                        + second_selection_out["uncertainty"]
                    )
                    paired_features = 0.5 * (
                        first_selection_out["features"] + second_selection_out["features"]
                    )
                    joint_mask = select_joint_candidates(
                        paired_known_logits,
                        paired_novel_logits,
                        paired_uncertainty,
                        features=paired_features,
                        known_prototypes=student.classifier.weight,
                        ratio=joint_candidate_ratio,
                        mode=joint_candidate_mode,
                        known_temperature=joint_known_temperature,
                    )
                    if joint_candidate_neighbor_filter:
                        joint_mask, _ = filter_discovery_candidates_by_neighbors(
                            joint_mask,
                            0.5 * (
                                first_selection_out["proj"] + second_selection_out["proj"]
                            ),
                            k=joint_candidate_neighbor_k,
                            min_votes=joint_candidate_min_votes,
                        )
                    joint_candidate_ratio_value = joint_mask.float().mean().item()
            if (
                joint_mixed_known_consistency
                and alpha_joint_known_consistency > 0.0
                and joint_mask is not None
            ):
                # The complement of the high-risk gate is not automatically
                # known.  Retain only EMA/student predictions that agree
                # across views and exceed a confidence floor.
                if joint_known_target == "teacher":
                    with torch.no_grad():
                        first_target = teacher(first_view)
                        second_target = teacher(second_view)
                elif joint_known_target == "ema":
                    first_target = first_selection_out if first_selection_out is not None else first_out
                    second_target = second_selection_out if second_selection_out is not None else second_out
                else:
                    raise ValueError(
                        "joint_known_target must be either 'ema' or 'teacher'"
                    )
                first_probs = first_target["logits"].detach().softmax(dim=-1)
                second_probs = second_target["logits"].detach().softmax(dim=-1)
                first_labels = first_probs.argmax(dim=-1)
                second_labels = second_probs.argmax(dim=-1)
                confidence = 0.5 * (
                    first_probs.max(dim=-1).values + second_probs.max(dim=-1).values
                )
                known_anchor_mask = (
                    (~joint_mask)
                    & (first_labels == second_labels)
                    & (confidence >= float(joint_known_confidence_threshold))
                )
                loss_joint_known_consistency = known_pseudo_label_consistency_loss(
                    first_out["logits"],
                    second_out["logits"],
                    ((first_labels + second_labels) // 2),
                    mask=known_anchor_mask,
                )
            if novel_head is not None and alpha_joint_discovery > 0.0:
                first_novel_logits = novel_head(first_out["features"])
                second_novel_logits = novel_head(second_out["features"])
                if (
                    joint_pseudo_target_model is not None
                    and joint_pseudo_target_novel_head is not None
                ):
                    with torch.no_grad():
                        first_target_out = joint_pseudo_target_model(first_view)
                        second_target_out = joint_pseudo_target_model(second_view)
                        first_target_novel = joint_pseudo_target_novel_head(
                            first_target_out["features"]
                        )
                        second_target_novel = joint_pseudo_target_novel_head(
                            second_target_out["features"]
                        )
                        use_unified_target = (
                            joint_space == "unified"
                            and not joint_mixed_residual
                            and not joint_novel_mass
                        )
                        first_target_joint_logits = (
                            combine_known_novel_logits(
                                first_target_out["logits"],
                                first_target_novel,
                                known_temperature=joint_known_temperature,
                            )
                            if use_unified_target
                            else first_target_novel
                        )
                        second_target_joint_logits = (
                            combine_known_novel_logits(
                                second_target_out["logits"],
                                second_target_novel,
                                known_temperature=joint_known_temperature,
                            )
                            if use_unified_target
                            else second_target_novel
                        )
                first_weight_out = first_out
                second_weight_out = second_out
                first_weight_novel_logits = first_novel_logits
                second_weight_novel_logits = second_novel_logits
                if joint_novel_ema_weights and discovery_selection_model is not None:
                    with torch.no_grad():
                        first_weight_out = discovery_selection_model(first_view)
                        second_weight_out = discovery_selection_model(second_view)
                        first_weight_novel_logits = novel_head(first_weight_out["features"])
                        second_weight_novel_logits = novel_head(second_weight_out["features"])
                elif joint_novel_ema_weights and discovery_selection_model is None:
                    raise ValueError(
                        "--joint-novel-ema-weights requires "
                        "--discovery-selection-model ema"
                    )
                first_residual = None
                second_residual = None
                first_novel_mass = None
                second_novel_mass = None
                if joint_mixed_residual:
                    first_residual = known_residual_weights(
                        first_out["logits"],
                        temperature=joint_residual_temperature,
                        floor=joint_residual_floor,
                    )
                    second_residual = known_residual_weights(
                        second_out["logits"],
                        temperature=joint_residual_temperature,
                        floor=joint_residual_floor,
                    )
                if joint_novel_mass:
                    first_novel_mass = novel_mass_weights(
                        first_weight_out["logits"],
                        first_weight_novel_logits,
                        known_temperature=joint_known_temperature,
                        floor=joint_residual_floor,
                    )
                    second_novel_mass = novel_mass_weights(
                        second_weight_out["logits"],
                        second_weight_novel_logits,
                        known_temperature=joint_known_temperature,
                        floor=joint_residual_floor,
                    )
                if joint_mask is not None:
                    first_features = first_out["features"][joint_mask]
                    second_features = second_out["features"][joint_mask]
                    first_novel_logits = first_novel_logits[joint_mask]
                    second_novel_logits = second_novel_logits[joint_mask]
                    first_known_logits = first_out["logits"][joint_mask]
                    second_known_logits = second_out["logits"][joint_mask]
                    if joint_sample_weights is not None:
                        joint_sample_weights = joint_sample_weights[joint_mask]
                    if joint_mixed_residual:
                        first_residual_masked = first_residual[joint_mask]
                        second_residual_masked = second_residual[joint_mask]
                        residual_weights = 0.5 * (
                            first_residual_masked + second_residual_masked
                        )
                        if joint_residual_view_agreement:
                            residual_agreement = 1.0 - (
                                first_residual_masked - second_residual_masked
                            ).abs()
                            residual_weights = bounded_novel_mass_weights(
                                residual_weights,
                                residual_agreement,
                                floor=joint_residual_floor,
                            )
                    if joint_novel_mass:
                        novel_mass_weights_value = 0.5 * (
                            first_novel_mass[joint_mask] + second_novel_mass[joint_mask]
                        )
                        novel_mass_agreement = 1.0 - (
                            first_novel_mass[joint_mask] - second_novel_mass[joint_mask]
                        ).abs()
                        mass_weights = bounded_novel_mass_weights(
                            novel_mass_weights_value,
                            novel_mass_agreement,
                            floor=joint_novel_weight_floor,
                        )
                else:
                    first_features = first_out["features"]
                    second_features = second_out["features"]
                    first_known_logits = first_out["logits"]
                    second_known_logits = second_out["logits"]
                    if joint_mixed_residual:
                        residual_weights = 0.5 * (first_residual + second_residual)
                        if joint_residual_view_agreement:
                            residual_agreement = 1.0 - (
                                first_residual - second_residual
                            ).abs()
                            residual_weights = bounded_novel_mass_weights(
                                residual_weights,
                                residual_agreement,
                                floor=joint_residual_floor,
                            )
                    if joint_novel_mass:
                        novel_mass_weights_value = 0.5 * (
                            first_novel_mass + second_novel_mass
                        )
                        novel_mass_agreement = 1.0 - (
                            first_novel_mass - second_novel_mass
                        ).abs()
                        mass_weights = bounded_novel_mass_weights(
                            novel_mass_weights_value,
                            novel_mass_agreement,
                            floor=joint_novel_weight_floor,
                        )
                if joint_mixed_residual:
                    joint_residual_weight_value = (
                        residual_weights.mean().item() if residual_weights.numel() else 0.0
                    )
                    if joint_sample_weights is None:
                        joint_sample_weights = residual_weights
                    else:
                        joint_sample_weights = joint_sample_weights * residual_weights
                if joint_novel_mass:
                    joint_novel_mass_weight_value = (
                        mass_weights.mean().item() if mass_weights.numel() else 0.0
                    )
                    if joint_novel_neighbor_support:
                        if joint_mask is not None:
                            support_first = first_weight_out["features"][joint_mask]
                            support_second = second_weight_out["features"][joint_mask]
                        else:
                            support_first = first_weight_out["features"]
                            support_second = second_weight_out["features"]
                        support_features = 0.5 * (support_first + support_second)
                        mass_weights = neighbor_novel_support_weights(
                            support_features,
                            mass_weights,
                            k=joint_novel_neighbor_k,
                        ).clamp_min(
                            max(float(joint_residual_floor), float(joint_novel_weight_floor))
                        )
                        joint_novel_neighbor_support_value = (
                            mass_weights.mean().item() if mass_weights.numel() else 0.0
                        )
                    joint_novel_weight_min_meter.update(
                        mass_weights.min().item() if mass_weights.numel() else 0.0,
                        images.size(0),
                    )
                    if joint_sample_weights is None:
                        joint_sample_weights = mass_weights
                    else:
                        joint_sample_weights = joint_sample_weights * mass_weights
                    if alpha_joint_novel_margin > 0.0:
                        loss_joint_novel_margin = 0.5 * (
                            unknown_feature_margin_loss(
                                first_features,
                                student.classifier.weight,
                                similarity_margin=joint_novel_margin,
                                sample_weight=joint_sample_weights,
                            )
                            + unknown_feature_margin_loss(
                                second_features,
                                student.classifier.weight,
                                similarity_margin=joint_novel_margin,
                                sample_weight=joint_sample_weights,
                            )
                        )
                        joint_novel_margin_value = loss_joint_novel_margin.item()
                confidence_threshold = (
                    0.0
                    if joint_mask is not None or joint_sample_weights is not None
                    else joint_confidence_threshold
                )
                joint_losses = joint_discovery_loss(
                    first_features,
                    second_features,
                    first_novel_logits,
                    second_novel_logits,
                    confidence_threshold=confidence_threshold,
                    assignment_temperature=joint_assignment_temperature,
                    alpha_consistency=alpha_joint_consistency,
                    alpha_balance=alpha_joint_balance,
                    alpha_information=alpha_joint_information,
                    alpha_neighbor=alpha_joint_neighbor,
                    alpha_pseudo=alpha_joint_pseudo,
                    neighbor_k=joint_neighbor_k,
                    # In residual mode, known logits are used only to produce
                    # sample weights.  Keeping them in the Sinkhorn space
                    # would again force known and novel classes to compete in
                    # one balanced assignment problem.
                    first_known_logits=(
                        first_known_logits
                        if (
                            joint_space == "unified"
                            and not joint_mixed_residual
                            and not joint_novel_mass
                        )
                        else None
                    ),
                    second_known_logits=(
                        second_known_logits
                        if (
                            joint_space == "unified"
                            and not joint_mixed_residual
                            and not joint_novel_mass
                        )
                        else None
                    ),
                    known_temperature=joint_known_temperature,
                    sample_weights=joint_sample_weights,
                    weighted_assignments=joint_weighted_sinkhorn,
                    memory_features=(
                        joint_memory_features
                        if joint_memory_features is not None
                        and joint_memory_features.size(0) >= max(int(joint_memory_warmup_size), 1)
                        else None
                    ),
                    memory_logits=(
                        joint_memory_logits
                        if joint_memory_logits is not None
                        and joint_memory_logits.size(0) >= max(int(joint_memory_warmup_size), 1)
                        else None
                    ),
                    alpha_memory_neighbor=alpha_joint_memory_neighbor,
                    memory_neighbor_k=joint_memory_k,
                    memory_temperature=joint_memory_temperature,
                    global_assignment=joint_global_assignment,
                    global_memory_logits=(
                        joint_memory_logits
                        if joint_memory_logits is not None
                        and joint_memory_logits.size(0) >= max(int(joint_memory_warmup_size), 1)
                        else None
                    ),
                    global_memory_weight=joint_global_assignment_memory_weight,
                    global_assignment_iterations=joint_global_assignment_iterations,
                    pseudo_target_mode=joint_pseudo_target_mode,
                    first_target_logits=(
                        first_target_joint_logits[joint_mask]
                        if first_target_joint_logits is not None and joint_mask is not None
                        else first_target_joint_logits
                    ),
                    second_target_logits=(
                        second_target_joint_logits[joint_mask]
                        if second_target_joint_logits is not None and joint_mask is not None
                        else second_target_joint_logits
                    ),
                    known_class_prior=joint_known_class_prior,
                )
                loss_joint_discovery = joint_losses["total"]
                joint_consistency = joint_losses["consistency"]
                joint_balance = joint_losses["balance"]
                joint_information = joint_losses["information"]
                joint_neighbor = joint_losses["neighbor"]
                joint_memory_neighbor = joint_losses["memory_neighbor"]
                joint_pseudo = joint_losses["pseudo"]
                joint_assignment_entropy = joint_losses["assignment_entropy"]
                joint_assignment_max_probability = joint_losses[
                    "assignment_max_probability"
                ]
                joint_assignment_active_classes = joint_losses[
                    "assignment_active_classes"
                ]
                joint_global_assignment_entropy = joint_losses[
                    "global_assignment_entropy"
                ]
                joint_global_assignment_max_probability = joint_losses[
                    "global_assignment_max_probability"
                ]
                joint_global_assignment_active_classes = joint_losses[
                    "global_assignment_active_classes"
                ]
            # Keep unknown gating independent from the novel-class logits.  In
            # a mixed discovery pool, only the paired high-risk candidates are
            # used as pseudo-unknowns; treating the whole pool as unknown would
            # contaminate the gate with known samples.
            if alpha_joint_gate > 0.0 and joint_mask is not None and joint_mask.any():
                first_unknown_unc = first_out["uncertainty"][joint_mask]
                second_unknown_unc = second_out["uncertainty"][joint_mask]
                joint_gate = 0.5 * (
                    uncertainty_ranking_loss(
                        s_out["uncertainty"],
                        first_unknown_unc,
                        margin=joint_gate_margin,
                    )
                    + uncertainty_ranking_loss(
                        s_out["uncertainty"],
                        second_unknown_unc,
                        margin=joint_gate_margin,
                    )
                )
            feature_candidate_masks = None
            feature_candidate_weights = None
            first_feature_candidate_score = None
            second_feature_candidate_score = None
            if (
                discovery_feature_candidate_gating
                and discovery_pool_mode == "mixed"
                and (
                    alpha_discovery_feature_margin > 0.0
                    or alpha_discovery_feature_separation > 0.0
                    or alpha_discovery_boundary > 0.0
                    or alpha_discovery_knn_boundary > 0.0
                    or alpha_discovery_rejection_knn_boundary > 0.0
                    or alpha_discovery_rejection_boundary > 0.0
                    or alpha_discovery_rejection_consistency > 0.0
                    or alpha_discovery_rejection_rank_consistency > 0.0
                    or alpha_discovery_objectosphere > 0.0
                )
            ):
                if (
                    (discovery_knn_selection_conditional
                     or discovery_single_view_candidate_gating)
                    and discovery_cross_view_gating
                ):
                    raise ValueError(
                        "single-view candidate selection is incompatible with "
                        "cross-view gating"
                    )
                if discovery_selection_model is None:
                    first_feature_selection = first_out
                    second_feature_selection = second_out
                else:
                    with torch.no_grad():
                        first_feature_selection = discovery_selection_model(first_view)
                        second_feature_selection = discovery_selection_model(second_view)
                if (
                    discovery_knn_selection_conditional
                    or discovery_single_view_candidate_gating
                ):
                    paired_feature_mask = select_single_view_discovery_candidates(
                        first_feature_selection,
                        candidate_space=discovery_feature_candidate_space,
                        ratio=discovery_select_ratio,
                        mode=discovery_select_mode,
                        prototypes=student.classifier.weight,
                        support_bank=(
                            rejection_knn_support
                            if discovery_feature_candidate_space == "rejection_support"
                            else discovery_knn_support
                        ),
                        k=discovery_knn_k,
                    )
                elif discovery_feature_candidate_space == "shared":
                    paired_feature_mask = select_discovery_candidates(
                        0.5 * (
                            first_feature_selection["logits"]
                            + second_feature_selection["logits"]
                        ),
                        0.5 * (
                            first_feature_selection["uncertainty"]
                            + second_feature_selection["uncertainty"]
                        ),
                        ratio=discovery_select_ratio,
                        mode=discovery_select_mode,
                        features=0.5 * (
                            first_feature_selection["features"]
                            + second_feature_selection["features"]
                        ),
                        prototypes=student.classifier.weight,
                    )
                elif discovery_feature_candidate_space == "rejection_support":
                    if rejection_knn_support is None:
                        raise ValueError(
                            "rejection-support candidate gating requires a known "
                            "rejection support bank"
                        )
                    paired_feature_mask = select_support_distance_candidates(
                        0.5
                        * (
                            first_feature_selection["rejection_features"]
                            + second_feature_selection["rejection_features"]
                        ),
                        rejection_knn_support,
                        ratio=discovery_select_ratio,
                        k=discovery_knn_k,
                    )
                elif discovery_feature_candidate_space in {
                    "shared_boundary",
                    "shared_boundary_consensus",
                    "shared_boundary_soft_consensus",
                }:
                    if discovery_knn_support is None:
                        raise ValueError(
                            "shared-boundary candidate gating requires a known "
                            "shared-feature support bank"
                        )
                    first_feature_candidate_score = support_boundary_candidate_scores(
                        first_feature_selection["features"],
                        discovery_knn_support,
                        k=discovery_knn_k,
                    )
                    second_feature_candidate_score = support_boundary_candidate_scores(
                        second_feature_selection["features"],
                        discovery_knn_support,
                        k=discovery_knn_k,
                    )
                    paired_feature_mask = select_support_boundary_candidates(
                        0.5
                        * (
                            first_feature_selection["features"]
                            + second_feature_selection["features"]
                        ),
                        discovery_knn_support,
                        ratio=discovery_select_ratio,
                        k=discovery_knn_k,
                    )
                    if discovery_feature_candidate_space == "shared_boundary_consensus":
                        consensus_mask = select_discovery_candidates(
                            0.5
                            * (
                                first_feature_selection["logits"]
                                + second_feature_selection["logits"]
                            ),
                            0.5
                            * (
                                first_feature_selection["uncertainty"]
                                + second_feature_selection["uncertainty"]
                            ),
                            ratio=discovery_select_ratio,
                            mode=discovery_select_mode,
                            features=0.5
                            * (
                                first_feature_selection["features"]
                                + second_feature_selection["features"]
                            ),
                            prototypes=student.classifier.weight,
                        )
                        paired_feature_mask = paired_feature_mask & consensus_mask
                else:
                    raise ValueError(
                        "Unsupported discovery feature candidate space: "
                        f"{discovery_feature_candidate_space}"
                    )
                if discovery_cross_view_gating:
                    if discovery_feature_candidate_space == "shared":
                        first_view_mask = select_discovery_candidates(
                            first_feature_selection["logits"],
                            first_feature_selection["uncertainty"],
                            ratio=discovery_select_ratio,
                            mode=discovery_select_mode,
                            features=first_feature_selection["features"],
                            prototypes=student.classifier.weight,
                        )
                        second_view_mask = select_discovery_candidates(
                            second_feature_selection["logits"],
                            second_feature_selection["uncertainty"],
                            ratio=discovery_select_ratio,
                            mode=discovery_select_mode,
                            features=second_feature_selection["features"],
                            prototypes=student.classifier.weight,
                        )
                    elif discovery_feature_candidate_space == "rejection_support":
                        first_view_mask = select_support_distance_candidates(
                            first_feature_selection["rejection_features"],
                            rejection_knn_support,
                            ratio=discovery_select_ratio,
                            k=discovery_knn_k,
                        )
                        second_view_mask = select_support_distance_candidates(
                            second_feature_selection["rejection_features"],
                            rejection_knn_support,
                            ratio=discovery_select_ratio,
                            k=discovery_knn_k,
                        )
                    elif discovery_feature_candidate_space in {
                        "shared_boundary",
                        "shared_boundary_soft_consensus",
                    }:
                        first_view_mask = select_support_boundary_candidates(
                            first_feature_selection["features"],
                            discovery_knn_support,
                            ratio=discovery_select_ratio,
                            k=discovery_knn_k,
                        )
                        second_view_mask = select_support_boundary_candidates(
                            second_feature_selection["features"],
                            discovery_knn_support,
                            ratio=discovery_select_ratio,
                            k=discovery_knn_k,
                        )
                    else:
                        first_view_mask = select_support_boundary_candidates(
                            first_feature_selection["features"],
                            discovery_knn_support,
                            ratio=discovery_select_ratio,
                            k=discovery_knn_k,
                        ) & select_discovery_candidates(
                            first_feature_selection["logits"],
                            first_feature_selection["uncertainty"],
                            ratio=discovery_select_ratio,
                            mode=discovery_select_mode,
                            features=first_feature_selection["features"],
                            prototypes=student.classifier.weight,
                        )
                        second_view_mask = select_support_boundary_candidates(
                            second_feature_selection["features"],
                            discovery_knn_support,
                            ratio=discovery_select_ratio,
                            k=discovery_knn_k,
                        ) & select_discovery_candidates(
                            second_feature_selection["logits"],
                            second_feature_selection["uncertainty"],
                            ratio=discovery_select_ratio,
                            mode=discovery_select_mode,
                            features=second_feature_selection["features"],
                            prototypes=student.classifier.weight,
                        )
                    paired_feature_mask = aggregate_cross_view_candidate_masks(
                        first_view_mask,
                        second_view_mask,
                        mode=discovery_cross_view_aggregation,
                        first_score=first_feature_candidate_score,
                        second_score=second_feature_candidate_score,
                    )
                if (
                    discovery_knn_selection_conditional
                    or alpha_discovery_rejection_boundary > 0.0
                ):
                    if discovery_selection_model is None:
                        known_selection_output = s_out
                    else:
                        with torch.no_grad():
                            known_selection_output = discovery_selection_model(images)
                    discovery_knn_known_selection_mask = (
                        select_single_view_discovery_candidates(
                            known_selection_output,
                            candidate_space=discovery_feature_candidate_space,
                            ratio=discovery_select_ratio,
                            mode=discovery_select_mode,
                            prototypes=student.classifier.weight,
                            support_bank=(
                                rejection_knn_support
                                if discovery_feature_candidate_space
                                == "rejection_support"
                                else discovery_knn_support
                            ),
                            k=discovery_knn_k,
                        )
                    )
                    discovery_knn_mixed_selection_rate = float(
                        paired_feature_mask.float().mean().item()
                    )
                    discovery_knn_known_selection_rate = float(
                        discovery_knn_known_selection_mask.float().mean().item()
                    )
                    discovery_knn_effective_prior = float(
                        selection_conditional_known_prior(
                            discovery_knn_known_prior,
                            discovery_knn_known_selection_rate,
                            discovery_knn_mixed_selection_rate,
                        ).item()
                    )
                    discovery_boundary_effective_prior = float(
                        selection_conditional_known_prior(
                            discovery_boundary_known_prior,
                            discovery_knn_known_selection_rate,
                            discovery_knn_mixed_selection_rate,
                        ).item()
                    )
                # Both augmentations represent the same unlabeled example. The
                # optional intersection gate trades recall for cleaner pseudo-unknowns.
                feature_candidate_masks = (paired_feature_mask, paired_feature_mask)
                feature_candidate_ratio = paired_feature_mask.float().mean().item()
                if alpha_discovery_rejection_consistency > 0.0:
                    if first_out.get("rejection_features") is None:
                        raise ValueError(
                            "rejection consistency requires --rejection-feature-dim > 0"
                        )
                    first_rejection_values = first_out["rejection_features"][
                        feature_candidate_masks[0]
                    ]
                    second_rejection_values = second_out["rejection_features"][
                        feature_candidate_masks[1]
                    ]
                    loss_discovery_rejection_consistency = discovery_consistency_loss(
                        first_rejection_values, second_rejection_values
                    )
                if alpha_discovery_rejection_rank_consistency > 0.0:
                    loss_discovery_rejection_rank_consistency = (
                        discovery_pairwise_rank_consistency_loss(
                            first_out["uncertainty"],
                            second_out["uncertainty"],
                            sample_mask=paired_feature_mask,
                            min_gap=discovery_rejection_rank_gap,
                            max_pairs=discovery_rejection_rank_max_pairs,
                        )
                    )
                if (
                    discovery_feature_candidate_space
                    == "shared_boundary_soft_consensus"
                ):
                    first_consensus_weights = compute_discovery_consensus_weights(
                        first_feature_selection["logits"],
                        first_feature_selection["uncertainty"],
                        floor=discovery_feature_candidate_soft_floor,
                    )
                    second_consensus_weights = compute_discovery_consensus_weights(
                        second_feature_selection["logits"],
                        second_feature_selection["uncertainty"],
                        floor=discovery_feature_candidate_soft_floor,
                    )
                    feature_candidate_weights = (
                        first_consensus_weights[paired_feature_mask],
                        second_consensus_weights[paired_feature_mask],
                    )
                    if paired_feature_mask.any():
                        feature_candidate_weight_mean = 0.5 * (
                            feature_candidate_weights[0].mean().item()
                            + feature_candidate_weights[1].mean().item()
                        )
                if discovery_is_known is not None:
                    # These labels are diagnostics only.  They are never passed
                    # to a loss, gate, threshold, or optimizer decision.
                    diagnostic_known = discovery_is_known.to(device).bool()
                    diagnostic_selected = paired_feature_mask.bool()
                    known_count = int(diagnostic_known.sum().item())
                    unknown_mask = ~diagnostic_known
                    unknown_count = int(unknown_mask.sum().item())
                    selected_count = int(diagnostic_selected.sum().item())
                    if selected_count > 0:
                        feature_candidate_known_fraction = float(
                            diagnostic_known[diagnostic_selected].float().mean().item()
                        )
                    if unknown_count > 0:
                        feature_candidate_unknown_recall = float(
                            diagnostic_selected[unknown_mask].float().mean().item()
                        )
                    if known_count > 0:
                        feature_candidate_known_selection_rate = float(
                            diagnostic_selected[diagnostic_known].float().mean().item()
                        )
                    if discovery_raw_labels is not None:
                        diagnostic_raw = discovery_raw_labels.to(device).long()
                        novel_rows = ~diagnostic_known
                        for raw_label in torch.unique(diagnostic_raw[novel_rows]).tolist():
                            class_rows = novel_rows & (diagnostic_raw == int(raw_label))
                            raw_key = str(int(raw_label))
                            feature_candidate_novel_total_by_raw_label[raw_key] = (
                                feature_candidate_novel_total_by_raw_label.get(raw_key, 0)
                                + int(class_rows.sum().item())
                            )
                            feature_candidate_novel_selected_by_raw_label[raw_key] = (
                                feature_candidate_novel_selected_by_raw_label.get(raw_key, 0)
                                + int((diagnostic_selected & class_rows).sum().item())
                            )
                if discovery_cross_view_gating:
                    intersection_count = int((first_view_mask & second_view_mask).sum().item())
                    union_count = int((first_view_mask | second_view_mask).sum().item())
                    if union_count > 0:
                        feature_candidate_view_agreement = float(
                            intersection_count / union_count
                        )
                if discovery_knn_soft_weighting and alpha_discovery_knn_boundary > 0.0:
                    first_soft_mask, first_soft_weights, _ = compute_discovery_candidate_weights(
                        first_feature_selection["logits"],
                        first_feature_selection["uncertainty"],
                        features=first_feature_selection["features"],
                        student_logits=first_out["logits"],
                        student_uncertainty=first_out["uncertainty"],
                        prototypes=student.classifier.weight,
                        ratio=discovery_select_ratio,
                        mode=discovery_select_mode,
                        neighbor_k=discovery_neighbor_k,
                        neighbor_temperature=discovery_neighbor_temperature,
                    )
                    second_soft_mask, second_soft_weights, _ = compute_discovery_candidate_weights(
                        second_feature_selection["logits"],
                        second_feature_selection["uncertainty"],
                        features=second_feature_selection["features"],
                        student_logits=second_out["logits"],
                        student_uncertainty=second_out["uncertainty"],
                        prototypes=student.classifier.weight,
                        ratio=discovery_select_ratio,
                        mode=discovery_select_mode,
                        neighbor_k=discovery_neighbor_k,
                        neighbor_temperature=discovery_neighbor_temperature,
                    )
                    # Keep the paired hard gate, while assigning zero weight to
                    # a view that does not independently support the candidate.
                    feature_candidate_weights = (
                        (first_soft_weights * first_soft_mask.float())[paired_feature_mask],
                        (second_soft_weights * second_soft_mask.float())[paired_feature_mask],
                    )
                    if feature_candidate_weights[0].numel():
                        feature_candidate_weight_mean = 0.5 * (
                            feature_candidate_weights[0].mean().item()
                            + feature_candidate_weights[1].mean().item()
                        )

            loss_discovery = weighted_discovery_view_loss(
                first_out["proj"],
                second_out["proj"],
                alpha=alpha_discovery,
                mode=discovery_loss_mode,
                temperature=discovery_temperature,
            )
            if alpha_discovery_unknown > 0.0:
                loss_discovery_unknown = 0.5 * (
                    discovery_unknown_loss(first_out["logits"], first_out["uncertainty"])
                    + discovery_unknown_loss(second_out["logits"], second_out["uncertainty"])
                )
            if alpha_discovery_energy > 0.0:
                loss_discovery_energy = 0.5 * (
                    energy_margin_loss(
                        s_out["logits"],
                        first_out["logits"],
                        margin=energy_margin,
                        temperature=energy_temperature,
                    )
                    + energy_margin_loss(
                        s_out["logits"],
                        second_out["logits"],
                        margin=energy_margin,
                        temperature=energy_temperature,
                    )
                )
            if alpha_discovery_energy_pu > 0.0:
                if discovery_pool_mode != "mixed":
                    raise ValueError(
                        "PU discovery energy requires discovery_pool_mode='mixed'"
                    )
                loss_discovery_energy_pu = 0.5 * (
                    pu_unknown_energy_margin_loss(
                        s_out["logits"],
                        first_out["logits"],
                        known_prior=discovery_energy_pu_known_prior,
                        margin=energy_margin,
                        temperature=energy_temperature,
                        risk_mode=discovery_energy_pu_risk,
                        softness=discovery_energy_pu_softness,
                    )
                    + pu_unknown_energy_margin_loss(
                        s_out["logits"],
                        second_out["logits"],
                        known_prior=discovery_energy_pu_known_prior,
                        margin=energy_margin,
                        temperature=energy_temperature,
                        risk_mode=discovery_energy_pu_risk,
                        softness=discovery_energy_pu_softness,
                    )
                )
            if alpha_discovery_uniform > 0.0:
                loss_discovery_uniform = 0.5 * (
                    outlier_exposure_uniform_loss(first_out["logits"])
                    + outlier_exposure_uniform_loss(second_out["logits"])
                )
            if alpha_discovery_feature_margin > 0.0:
                first_feature_values = first_out["features"]
                second_feature_values = second_out["features"]
                if feature_candidate_masks is not None:
                    first_feature_values = first_feature_values[feature_candidate_masks[0]]
                    second_feature_values = second_feature_values[feature_candidate_masks[1]]
                loss_discovery_feature_margin = 0.5 * (
                    unknown_feature_margin_loss(
                        first_feature_values,
                        student.classifier.weight,
                        similarity_margin=discovery_feature_margin,
                    )
                    + unknown_feature_margin_loss(
                        second_feature_values,
                        student.classifier.weight,
                        similarity_margin=discovery_feature_margin,
                    )
                )
            if alpha_discovery_rejection_feature_margin > 0.0:
                if s_out.get("rejection_logits") is None:
                    raise ValueError(
                        "rejection feature margin requires --rejection-feature-dim > 0"
                    )
                first_rejection_values = first_out["rejection_features"]
                second_rejection_values = second_out["rejection_features"]
                if discovery_pool_mode == "mixed":
                    # A mixed pool is unlabeled.  Use the current branch
                    # uncertainty as a detached soft candidate weight rather
                    # than treating every discovery sample as unknown.
                    first_rejection_weight = first_out["uncertainty"].detach()
                    second_rejection_weight = second_out["uncertainty"].detach()
                else:
                    first_rejection_weight = torch.ones(
                        first_rejection_values.size(0), device=first_rejection_values.device
                    )
                    second_rejection_weight = torch.ones(
                        second_rejection_values.size(0), device=second_rejection_values.device
                    )
                if feature_candidate_masks is not None:
                    first_rejection_values = first_rejection_values[feature_candidate_masks[0]]
                    second_rejection_values = second_rejection_values[feature_candidate_masks[1]]
                    first_rejection_weight = first_rejection_weight[feature_candidate_masks[0]]
                    second_rejection_weight = second_rejection_weight[feature_candidate_masks[1]]
                loss_discovery_rejection_feature_margin = 0.5 * (
                    unknown_feature_margin_loss(
                        first_rejection_values,
                        student.rejection_classifier.weight,
                        similarity_margin=discovery_rejection_feature_margin,
                        sample_weight=first_rejection_weight,
                    )
                    + unknown_feature_margin_loss(
                        second_rejection_values,
                        student.rejection_classifier.weight,
                        similarity_margin=discovery_rejection_feature_margin,
                        sample_weight=second_rejection_weight,
                    )
                )
            if alpha_discovery_rejection_feature_separation > 0.0:
                if s_out.get("rejection_logits") is None:
                    raise ValueError(
                        "rejection feature separation requires --rejection-feature-dim > 0"
                    )
                first_rejection_values = first_out["rejection_features"]
                second_rejection_values = second_out["rejection_features"]
                if discovery_pool_mode == "mixed":
                    first_rejection_weight = first_out["uncertainty"].detach()
                    second_rejection_weight = second_out["uncertainty"].detach()
                else:
                    first_rejection_weight = torch.ones(
                        first_rejection_values.size(0), device=first_rejection_values.device
                    )
                    second_rejection_weight = torch.ones(
                        second_rejection_values.size(0), device=second_rejection_values.device
                    )
                if feature_candidate_masks is not None:
                    first_rejection_values = first_rejection_values[feature_candidate_masks[0]]
                    second_rejection_values = second_rejection_values[feature_candidate_masks[1]]
                    first_rejection_weight = first_rejection_weight[feature_candidate_masks[0]]
                    second_rejection_weight = second_rejection_weight[feature_candidate_masks[1]]
                known_rejection = s_out["rejection_features"]
                loss_discovery_rejection_feature_separation = 0.5 * (
                    unknown_feature_separation_loss(
                        known_rejection,
                        first_rejection_values,
                        similarity_margin=discovery_rejection_feature_separation_margin,
                        temperature=discovery_rejection_feature_separation_temperature,
                        sample_weight=first_rejection_weight,
                    )
                    + unknown_feature_separation_loss(
                        known_rejection,
                        second_rejection_values,
                        similarity_margin=discovery_rejection_feature_separation_margin,
                        temperature=discovery_rejection_feature_separation_temperature,
                        sample_weight=second_rejection_weight,
                    )
                )
            if alpha_discovery_uncertainty_feature_margin > 0.0:
                if discovery_uncertainty_feature_margin_mode not in {
                    "soft_weighted",
                    "pu_corrected",
                }:
                    raise ValueError(
                        "Unsupported uncertainty feature-margin mode: "
                        f"{discovery_uncertainty_feature_margin_mode}"
                    )
                if (
                    discovery_uncertainty_feature_margin_mode == "pu_corrected"
                    and discovery_pool_mode != "mixed"
                ):
                    raise ValueError(
                        "pu_corrected uncertainty feature-margin requires a mixed discovery pool"
                    )
                # Do not assign hard novel labels to a mixed pool. The default
                # gate is the learned uncertainty head; MSP-based alternatives
                # are useful because the uncertainty head can be poorly
                # calibrated even when the classifier's confidence separates
                # known and novel samples better.
                def soft_novelty_weight(output):
                    uncertainty = output["uncertainty"].detach().clamp(0.0, 1.0)
                    msp = output["logits"].detach().softmax(dim=-1).amax(dim=-1)
                    confidence_novelty = (1.0 - msp).clamp(0.0, 1.0)
                    if discovery_feature_margin_weight_source == "uncertainty":
                        weight = uncertainty
                    elif discovery_feature_margin_weight_source == "msp":
                        weight = confidence_novelty
                    elif discovery_feature_margin_weight_source == "mean":
                        weight = 0.5 * (uncertainty + confidence_novelty)
                    elif discovery_feature_margin_weight_source == "max":
                        weight = torch.maximum(uncertainty, confidence_novelty)
                    elif discovery_feature_margin_weight_source == "product":
                        # A conservative agreement gate: both signals must
                        # indicate novelty to receive a large feature penalty.
                        weight = uncertainty * confidence_novelty
                    elif discovery_feature_margin_weight_source in {
                        "prototype_distance",
                        "distance_consensus",
                    }:
                        weight = compute_uncertainty_pu_unlabeled_weights(
                            output["logits"],
                            uncertainty,
                            features=output["features"],
                            prototypes=student.classifier.weight,
                            mode=discovery_feature_margin_weight_source,
                            temperature=0.5,
                            power=1.0,
                        )
                    elif discovery_feature_margin_weight_source == "cross_view_min_uncertainty":
                        other_output = (
                            second_out if output is first_out else first_out
                        )
                        weight = cross_view_min_uncertainty(
                            uncertainty,
                            other_output["uncertainty"].detach(),
                        )
                    elif discovery_feature_margin_weight_source.startswith("ema_"):
                        if discovery_selection_model is None:
                            raise ValueError(
                                "EMA feature-margin weight sources require an "
                                "EMA discovery selection model"
                            )
                        with torch.no_grad():
                            selection = discovery_selection_model(
                                output["_input_view"]
                            )
                        ema_uncertainty = selection["uncertainty"].detach().clamp(0.0, 1.0)
                        ema_msp_novelty = (
                            1.0 - selection["logits"].detach().softmax(dim=-1).amax(dim=-1)
                        ).clamp(0.0, 1.0)
                        if discovery_feature_margin_weight_source == "ema_uncertainty":
                            weight = ema_uncertainty
                        elif discovery_feature_margin_weight_source == "ema_msp":
                            weight = ema_msp_novelty
                        else:
                            weight = ema_uncertainty * ema_msp_novelty
                    else:
                        raise ValueError(
                            "Unsupported discovery feature-margin weight source: "
                            f"{discovery_feature_margin_weight_source}"
                        )
                    return power_novelty_weights(
                        weight, discovery_feature_margin_weight_power
                    )

                # The EMA branch needs the corresponding augmented view as
                # input, while the current-student branch uses the output.
                if discovery_feature_margin_weight_source.startswith("ema_"):
                    first_out["_input_view"] = first_view
                    second_out["_input_view"] = second_view
                first_soft_weight = soft_novelty_weight(first_out)
                second_soft_weight = soft_novelty_weight(second_out)
                discovery_uncertainty_feature_margin_weight_mean = 0.5 * (
                    first_soft_weight.mean().item()
                    + second_soft_weight.mean().item()
                )
                if discovery_uncertainty_feature_margin_mode == "soft_weighted":
                    loss_discovery_uncertainty_feature_margin = 0.5 * (
                        unknown_feature_margin_loss(
                            first_out["features"],
                            student.classifier.weight,
                            similarity_margin=discovery_uncertainty_feature_margin,
                            sample_weight=first_soft_weight,
                        )
                        + unknown_feature_margin_loss(
                            second_out["features"],
                            student.classifier.weight,
                            similarity_margin=discovery_uncertainty_feature_margin,
                            sample_weight=second_soft_weight,
                        )
                    )
                else:
                    loss_discovery_uncertainty_feature_margin = 0.5 * (
                        pu_unknown_feature_margin_loss(
                            s_out["features"],
                            first_out["features"],
                            student.classifier.weight,
                            known_prior=discovery_uncertainty_known_prior,
                            similarity_margin=discovery_uncertainty_feature_margin,
                        )
                        + pu_unknown_feature_margin_loss(
                            s_out["features"],
                            second_out["features"],
                            student.classifier.weight,
                            known_prior=discovery_uncertainty_known_prior,
                            similarity_margin=discovery_uncertainty_feature_margin,
                        )
                    )
            if alpha_discovery_objectosphere > 0.0:
                if discovery_pool_mode == "mixed" and feature_candidate_masks is None:
                    raise ValueError(
                        "mixed-pool Objectosphere requires "
                        "--discovery-feature-candidate-gating"
                    )
                first_objectosphere_unknown = first_out["features"]
                second_objectosphere_unknown = second_out["features"]
                if feature_candidate_masks is not None:
                    first_objectosphere_unknown = first_objectosphere_unknown[
                        feature_candidate_masks[0]
                    ]
                    second_objectosphere_unknown = second_objectosphere_unknown[
                        feature_candidate_masks[1]
                    ]
                loss_discovery_objectosphere = 0.5 * (
                    objectosphere_loss(
                        s_out["features"],
                        first_objectosphere_unknown,
                        known_radius=objectosphere_known_radius,
                        unknown_weight=objectosphere_unknown_weight,
                    )
                    + objectosphere_loss(
                        s_out["features"],
                        second_objectosphere_unknown,
                        known_radius=objectosphere_known_radius,
                        unknown_weight=objectosphere_unknown_weight,
                    )
                )
            if alpha_discovery_feature_separation > 0.0:
                first_feature_values = first_out["features"]
                second_feature_values = second_out["features"]
                if feature_candidate_masks is not None:
                    first_feature_values = first_feature_values[feature_candidate_masks[0]]
                    second_feature_values = second_feature_values[feature_candidate_masks[1]]
                loss_discovery_feature_separation = 0.5 * (
                    unknown_feature_separation_loss(
                        s_out["features"],
                        first_feature_values,
                        similarity_margin=discovery_feature_separation_margin,
                        temperature=discovery_feature_separation_temperature,
                    )
                    + unknown_feature_separation_loss(
                        s_out["features"],
                        second_feature_values,
                        similarity_margin=discovery_feature_separation_margin,
                        temperature=discovery_feature_separation_temperature,
                    )
                )
            if alpha_discovery_boundary > 0.0:
                if discovery_boundary_mode not in {"pure", "pu"}:
                    raise ValueError("discovery_boundary_mode must be 'pure' or 'pu'")
                if discovery_boundary_mode == "pu" and discovery_pool_mode != "mixed":
                    raise ValueError("PU boundary mode requires discovery_pool_mode='mixed'")
                first_feature_values = first_out["features"]
                second_feature_values = second_out["features"]
                if feature_candidate_masks is not None:
                    first_feature_values = first_feature_values[feature_candidate_masks[0]]
                    second_feature_values = second_feature_values[feature_candidate_masks[1]]
                if discovery_boundary_mode == "pu":
                    boundary_loss = pu_unknown_feature_boundary_loss
                    boundary_known_features = s_out["features"]
                    boundary_known_labels = labels
                    if (
                        discovery_knn_selection_conditional
                        and discovery_knn_known_selection_mask is not None
                    ):
                        boundary_known_features = boundary_known_features[
                            discovery_knn_known_selection_mask
                        ]
                        boundary_known_labels = boundary_known_labels[
                            discovery_knn_known_selection_mask
                        ]
                    boundary_kwargs = {
                        "known_prior": (
                            discovery_boundary_effective_prior
                            if discovery_knn_selection_conditional
                            else discovery_boundary_known_prior
                        ),
                        "risk_mode": discovery_boundary_pu_risk,
                        "softness": discovery_boundary_pu_softness,
                    }
                    loss_discovery_boundary = 0.5 * (
                        boundary_loss(
                            boundary_known_features, boundary_known_labels,
                            first_feature_values,
                            student.classifier.weight,
                            similarity_margin=discovery_boundary_margin,
                            prototype_weight=discovery_boundary_prototype_weight,
                            temperature=discovery_boundary_temperature,
                            **boundary_kwargs,
                        )
                        + boundary_loss(
                            boundary_known_features, boundary_known_labels,
                            second_feature_values,
                            student.classifier.weight,
                            similarity_margin=discovery_boundary_margin,
                            prototype_weight=discovery_boundary_prototype_weight,
                            temperature=discovery_boundary_temperature,
                            **boundary_kwargs,
                        )
                    )
                else:
                    loss_discovery_boundary = 0.5 * (
                        unknown_feature_boundary_loss(
                            s_out["features"], labels, first_feature_values,
                            student.classifier.weight,
                            similarity_margin=discovery_boundary_margin,
                            prototype_weight=discovery_boundary_prototype_weight,
                            temperature=discovery_boundary_temperature,
                        )
                        + unknown_feature_boundary_loss(
                            s_out["features"], labels, second_feature_values,
                            student.classifier.weight,
                            similarity_margin=discovery_boundary_margin,
                            prototype_weight=discovery_boundary_prototype_weight,
                            temperature=discovery_boundary_temperature,
                        )
                    )
            if alpha_discovery_knn_boundary > 0.0:
                if discovery_knn_support is None:
                    raise ValueError(
                        "kNN boundary loss requires an epoch-specific known support bank"
                    )
                first_knn_values = first_out["features"]
                second_knn_values = second_out["features"]
                if feature_candidate_masks is not None:
                    first_knn_values = first_knn_values[feature_candidate_masks[0]]
                    second_knn_values = second_knn_values[feature_candidate_masks[1]]
                first_knn_weights = None
                second_knn_weights = None
                if feature_candidate_weights is not None:
                    first_knn_weights, second_knn_weights = feature_candidate_weights
                if discovery_knn_boundary_objective not in {"outward", "signed_support"}:
                    raise ValueError(
                        "discovery_knn_boundary_objective must be 'outward' or "
                        "'signed_support'"
                    )
                if discovery_knn_boundary_objective == "signed_support":
                    if discovery_knn_risk not in {"hard_nnpu", "soft_nnpu"}:
                        raise ValueError(
                            "signed_support kNN boundary requires an NNPU risk"
                        )
                    knn_boundary = signed_pu_knn_support_boundary_loss
                    knn_kwargs = {
                        "known_features": (
                            s_out["features"][discovery_knn_known_selection_mask]
                            if discovery_knn_selection_conditional
                            and discovery_knn_known_selection_mask is not None
                            else s_out["features"]
                        ),
                        "known_labels": (
                            labels[discovery_knn_known_selection_mask]
                            if discovery_knn_selection_conditional
                            and discovery_knn_known_selection_mask is not None
                            else labels
                        ),
                        "known_prior": discovery_knn_effective_prior,
                        "risk_mode": discovery_knn_risk,
                        "softness": discovery_knn_softness,
                    }
                elif discovery_knn_risk in {"pure", "naive_mixed"}:
                    knn_boundary = knn_support_boundary_loss
                    knn_kwargs = {}
                else:
                    knn_boundary = pu_knn_support_boundary_loss
                    knn_kwargs = {
                        "known_features": (
                            s_out["features"][discovery_knn_known_selection_mask]
                            if discovery_knn_selection_conditional
                            and discovery_knn_known_selection_mask is not None
                            else s_out["features"]
                        ),
                        "known_prior": discovery_knn_effective_prior,
                        "risk_mode": discovery_knn_risk,
                        "softness": discovery_knn_softness,
                    }
                loss_discovery_knn_boundary = 0.5 * (
                    knn_boundary(
                        first_knn_values,
                        discovery_knn_support["features_by_class"],
                        discovery_knn_support["radii"],
                        k=discovery_knn_k,
                        margin=discovery_knn_margin,
                        sample_weights=first_knn_weights,
                        aggregation=discovery_knn_aggregation,
                        temperature=discovery_knn_temperature,
                        **knn_kwargs,
                    )
                    + knn_boundary(
                        second_knn_values,
                        discovery_knn_support["features_by_class"],
                        discovery_knn_support["radii"],
                        k=discovery_knn_k,
                        margin=discovery_knn_margin,
                        sample_weights=second_knn_weights,
                        aggregation=discovery_knn_aggregation,
                        temperature=discovery_knn_temperature,
                        **knn_kwargs,
                    )
                )
            if alpha_discovery_rejection_knn_boundary > 0.0:
                if rejection_knn_support is None:
                    raise ValueError(
                        "rejection kNN boundary loss requires an epoch-specific "
                        "known rejection support bank"
                    )
                if s_out.get("rejection_features") is None:
                    raise ValueError(
                        "rejection kNN boundary loss requires "
                        "--rejection-feature-dim > 0"
                    )
                first_rejection_knn_values = first_out["rejection_features"]
                second_rejection_knn_values = second_out["rejection_features"]
                if feature_candidate_masks is not None:
                    first_rejection_knn_values = first_rejection_knn_values[
                        feature_candidate_masks[0]
                    ]
                    second_rejection_knn_values = second_rejection_knn_values[
                        feature_candidate_masks[1]
                    ]
                first_rejection_knn_weights = None
                second_rejection_knn_weights = None
                if feature_candidate_weights is not None:
                    first_rejection_knn_weights, second_rejection_knn_weights = (
                        feature_candidate_weights
                    )
                if discovery_knn_boundary_objective not in {"outward", "signed_support"}:
                    raise ValueError(
                        "discovery_knn_boundary_objective must be 'outward' or "
                        "'signed_support'"
                    )
                if discovery_knn_boundary_objective == "signed_support":
                    if discovery_knn_risk not in {"hard_nnpu", "soft_nnpu"}:
                        raise ValueError(
                            "signed_support kNN boundary requires an NNPU risk"
                        )
                    rejection_knn_boundary = signed_pu_knn_support_boundary_loss
                    rejection_knn_kwargs = {
                        "known_features": (
                            s_out["rejection_features"][discovery_knn_known_selection_mask]
                            if discovery_knn_selection_conditional
                            and discovery_knn_known_selection_mask is not None
                            else s_out["rejection_features"]
                        ),
                        "known_labels": (
                            labels[discovery_knn_known_selection_mask]
                            if discovery_knn_selection_conditional
                            and discovery_knn_known_selection_mask is not None
                            else labels
                        ),
                        "known_prior": discovery_knn_effective_prior,
                        "risk_mode": discovery_knn_risk,
                        "softness": discovery_knn_softness,
                    }
                elif discovery_knn_risk in {"pure", "naive_mixed"}:
                    rejection_knn_boundary = knn_support_boundary_loss
                    rejection_knn_kwargs = {}
                else:
                    rejection_knn_boundary = pu_knn_support_boundary_loss
                    rejection_knn_kwargs = {
                        "known_features": (
                            s_out["rejection_features"][discovery_knn_known_selection_mask]
                            if discovery_knn_selection_conditional
                            and discovery_knn_known_selection_mask is not None
                            else s_out["rejection_features"]
                        ),
                        "known_prior": discovery_knn_effective_prior,
                        "risk_mode": discovery_knn_risk,
                        "softness": discovery_knn_softness,
                    }
                loss_discovery_rejection_knn_boundary = 0.5 * (
                    rejection_knn_boundary(
                        first_rejection_knn_values,
                        rejection_knn_support["features_by_class"],
                        rejection_knn_support["radii"],
                        k=discovery_knn_k,
                        margin=discovery_knn_margin,
                        sample_weights=first_rejection_knn_weights,
                        aggregation=discovery_knn_aggregation,
                        temperature=discovery_knn_temperature,
                        **rejection_knn_kwargs,
                    )
                    + rejection_knn_boundary(
                        second_rejection_knn_values,
                        rejection_knn_support["features_by_class"],
                        rejection_knn_support["radii"],
                        k=discovery_knn_k,
                        margin=discovery_knn_margin,
                        sample_weights=second_rejection_knn_weights,
                        aggregation=discovery_knn_aggregation,
                        temperature=discovery_knn_temperature,
                        **rejection_knn_kwargs,
                    )
                )
            if alpha_discovery_uncertainty_separation > 0.0:
                separation_loss = uncertainty_separation_loss if discovery_uncertainty_loss == "bce" else uncertainty_ranking_loss
                loss_discovery_uncertainty_separation = 0.5 * (
                    separation_loss(
                        s_out["uncertainty"],
                        first_out["uncertainty"],
                        **({"margin": discovery_uncertainty_margin} if discovery_uncertainty_loss == "ranking" else {}),
                    )
                    + separation_loss(
                        s_out["uncertainty"],
                        second_out["uncertainty"],
                        **({"margin": discovery_uncertainty_margin} if discovery_uncertainty_loss == "ranking" else {}),
                    )
                )
            if alpha_discovery_uncertainty_pu > 0.0:
                if not 0.0 < float(discovery_uncertainty_known_prior) < 1.0:
                    raise ValueError(
                        "discovery_uncertainty_known_prior must be in (0, 1)"
                    )
                known_pu_uncertainty, unlabeled_pu_uncertainty = (
                    uncertainty_pu_predictions(
                        student,
                        s_out,
                        (first_out, second_out),
                        detach_features=discovery_uncertainty_pu_detach_features,
                    )
                )
                unlabeled_uncertainty = 0.5 * (
                    unlabeled_pu_uncertainty[: first_out["uncertainty"].size(0)]
                    + unlabeled_pu_uncertainty[first_out["uncertainty"].size(0) :]
                )
                first_pu_weight = compute_uncertainty_pu_unlabeled_weights(
                    first_out["logits"],
                    first_out["uncertainty"],
                    features=first_out["features"],
                    prototypes=student.classifier.weight,
                    support_bank=discovery_knn_support,
                    mode=discovery_uncertainty_pu_weight_source,
                    temperature=discovery_uncertainty_pu_weight_temperature,
                    power=discovery_uncertainty_pu_weight_power,
                )
                second_pu_weight = compute_uncertainty_pu_unlabeled_weights(
                    second_out["logits"],
                    second_out["uncertainty"],
                    features=second_out["features"],
                    prototypes=student.classifier.weight,
                    support_bank=discovery_knn_support,
                    mode=discovery_uncertainty_pu_weight_source,
                    temperature=discovery_uncertainty_pu_weight_temperature,
                    power=discovery_uncertainty_pu_weight_power,
                )
                unlabeled_pu_weight = None
                if first_pu_weight is not None and second_pu_weight is not None:
                    unlabeled_pu_weight = 0.5 * (first_pu_weight + second_pu_weight)
                    discovery_uncertainty_pu_weight_mean = (
                        unlabeled_pu_weight.mean().item()
                    )
                loss_discovery_uncertainty_pu = nnpu_known_uncertainty_loss(
                    known_pu_uncertainty,
                    unlabeled_uncertainty,
                    known_prior=discovery_uncertainty_known_prior,
                    risk_mode=discovery_uncertainty_pu_risk,
                    unlabeled_weight=unlabeled_pu_weight,
                )
            if alpha_discovery_rejection_pu_feature_margin > 0.0:
                if s_out.get("rejection_logits") is None:
                    raise ValueError(
                        "PU rejection feature margin requires --rejection-feature-dim > 0"
                    )
                first_rejection = first_out["rejection_features"]
                second_rejection = second_out["rejection_features"]
                known_rejection = s_out["rejection_features"]
                loss_discovery_rejection_pu_feature_margin = 0.5 * (
                    pu_unknown_feature_margin_loss(
                        known_rejection,
                        first_rejection,
                        student.rejection_classifier.weight,
                        known_prior=discovery_uncertainty_known_prior,
                        similarity_margin=discovery_rejection_feature_margin,
                        risk_mode=discovery_rejection_pu_risk,
                        softness=discovery_rejection_pu_softness,
                    )
                    + pu_unknown_feature_margin_loss(
                        known_rejection,
                        second_rejection,
                        student.rejection_classifier.weight,
                        known_prior=discovery_uncertainty_known_prior,
                        similarity_margin=discovery_rejection_feature_margin,
                        risk_mode=discovery_rejection_pu_risk,
                        softness=discovery_rejection_pu_softness,
                    )
                )
            if alpha_discovery_rejection_boundary > 0.0:
                if s_out.get("rejection_logits") is None:
                    raise ValueError(
                        "rejection boundary requires --rejection-feature-dim > 0"
                    )
                if discovery_pool_mode != "mixed":
                    raise ValueError(
                        "rejection boundary requires discovery_pool_mode='mixed'"
                    )
                if discovery_boundary_mode != "pu":
                    raise ValueError(
                        "rejection boundary on a mixed pool requires "
                        "discovery_boundary_mode='pu'"
                    )
                first_rejection = first_out["rejection_features"]
                second_rejection = second_out["rejection_features"]
                boundary_known_features = s_out["rejection_features"]
                boundary_known_labels = labels
                boundary_known_prior = discovery_boundary_known_prior
                if feature_candidate_masks is not None:
                    if (
                        not discovery_knn_selection_conditional
                        or discovery_knn_known_selection_mask is None
                    ):
                        raise ValueError(
                            "PU rejection-boundary candidate gating requires "
                            "selection-conditional known selection and prior"
                        )
                    first_rejection = first_rejection[feature_candidate_masks[0]]
                    second_rejection = second_rejection[feature_candidate_masks[1]]
                    boundary_known_features = boundary_known_features[
                        discovery_knn_known_selection_mask
                    ]
                    boundary_known_labels = boundary_known_labels[
                        discovery_knn_known_selection_mask
                    ]
                    boundary_known_prior = discovery_boundary_effective_prior
                boundary_kwargs = {
                    "known_prior": boundary_known_prior,
                    "risk_mode": discovery_boundary_pu_risk,
                    "softness": discovery_boundary_pu_softness,
                }
                loss_discovery_rejection_boundary = 0.5 * (
                    pu_unknown_feature_boundary_loss(
                        boundary_known_features,
                        boundary_known_labels,
                        first_rejection,
                        student.rejection_classifier.weight,
                        similarity_margin=discovery_boundary_margin,
                        prototype_weight=discovery_boundary_prototype_weight,
                        temperature=discovery_boundary_temperature,
                        **boundary_kwargs,
                    )
                    + pu_unknown_feature_boundary_loss(
                        boundary_known_features,
                        boundary_known_labels,
                        second_rejection,
                        student.rejection_classifier.weight,
                        similarity_margin=discovery_boundary_margin,
                        prototype_weight=discovery_boundary_prototype_weight,
                        temperature=discovery_boundary_temperature,
                        **boundary_kwargs,
                    )
                )
            if alpha_discovery_selective_unknown > 0.0 or alpha_discovery_selective_energy > 0.0:
                if discovery_selection_model is None:
                    first_selection_out = first_out
                    second_selection_out = second_out
                else:
                    with torch.no_grad():
                        first_selection_out = discovery_selection_model(first_view)
                        second_selection_out = discovery_selection_model(second_view)
                first_mask = select_discovery_candidates(
                    first_selection_out["logits"],
                    first_selection_out["uncertainty"],
                    ratio=discovery_select_ratio,
                    mode=discovery_select_mode,
                    features=first_selection_out["features"],
                    prototypes=student.classifier.weight,
                )
                second_mask = select_discovery_candidates(
                    second_selection_out["logits"],
                    second_selection_out["uncertainty"],
                    ratio=discovery_select_ratio,
                    mode=discovery_select_mode,
                    features=second_selection_out["features"],
                    prototypes=student.classifier.weight,
                )
                discovery_raw_selected_ratio = 0.5 * (
                    first_mask.float().mean().item() + second_mask.float().mean().item()
                )
                if discovery_neighbor_filter:
                    first_mask, first_agreement = filter_discovery_candidates_by_neighbors(
                        first_mask,
                        first_selection_out["proj"],
                        k=discovery_neighbor_k,
                        min_votes=discovery_neighbor_min_votes,
                    )
                    second_mask, second_agreement = filter_discovery_candidates_by_neighbors(
                        second_mask,
                        second_selection_out["proj"],
                        k=discovery_neighbor_k,
                        min_votes=discovery_neighbor_min_votes,
                    )
                    discovery_neighbor_agreement = 0.5 * (first_agreement + second_agreement)
                first_weight = first_mask.float()
                second_weight = second_mask.float()
                if discovery_soft_weighting:
                    first_mask, first_weight, first_agreement = compute_discovery_candidate_weights(
                        first_selection_out["logits"],
                        first_selection_out["uncertainty"],
                        features=first_selection_out["proj"],
                        student_logits=first_out["logits"],
                        student_uncertainty=first_out["uncertainty"],
                        ratio=discovery_select_ratio,
                        mode=discovery_select_mode,
                        neighbor_k=discovery_neighbor_k,
                        neighbor_temperature=discovery_neighbor_temperature,
                    )
                    second_mask, second_weight, second_agreement = compute_discovery_candidate_weights(
                        second_selection_out["logits"],
                        second_selection_out["uncertainty"],
                        features=second_selection_out["proj"],
                        student_logits=second_out["logits"],
                        student_uncertainty=second_out["uncertainty"],
                        ratio=discovery_select_ratio,
                        mode=discovery_select_mode,
                        neighbor_k=discovery_neighbor_k,
                        neighbor_temperature=discovery_neighbor_temperature,
                    )
                    discovery_neighbor_agreement = 0.5 * (first_agreement + second_agreement)
                discovery_selected_ratio = 0.5 * (
                    first_mask.float().mean().item() + second_mask.float().mean().item()
                )
                selected_weights = torch.cat(
                    [first_weight[first_mask], second_weight[second_mask]], dim=0
                )
                discovery_weight_mean = selected_weights.mean().item() if selected_weights.numel() else 0.0
                if alpha_discovery_selective_unknown > 0.0:
                    loss_discovery_selective_unknown = 0.5 * (
                        discovery_unknown_loss(
                            first_out["logits"][first_mask],
                            first_out["uncertainty"][first_mask],
                            first_weight[first_mask] if discovery_soft_weighting else None,
                        )
                        + discovery_unknown_loss(
                            second_out["logits"][second_mask],
                            second_out["uncertainty"][second_mask],
                            second_weight[second_mask] if discovery_soft_weighting else None,
                        )
                    )
                if alpha_discovery_selective_energy > 0.0:
                    loss_discovery_selective_energy = 0.5 * (
                        (
                            weighted_energy_margin_loss(
                                s_out["logits"],
                                first_out["logits"][first_mask],
                                first_weight[first_mask],
                                margin=energy_margin,
                                temperature=energy_temperature,
                            )
                            if discovery_soft_weighting
                            else energy_margin_loss(
                                s_out["logits"],
                                first_out["logits"][first_mask],
                                margin=energy_margin,
                                temperature=energy_temperature,
                            )
                        )
                        + (
                            weighted_energy_margin_loss(
                                s_out["logits"],
                                second_out["logits"][second_mask],
                                second_weight[second_mask],
                                margin=energy_margin,
                                temperature=energy_temperature,
                            )
                            if discovery_soft_weighting
                            else energy_margin_loss(
                                s_out["logits"],
                                second_out["logits"][second_mask],
                                margin=energy_margin,
                                temperature=energy_temperature,
                            )
                        )
                    )
        loss = (
            loss_ce
            + alpha_unc * loss_unc
            + alpha_rejection_known_ce * loss_rejection_ce
            + alpha_rejection_episode_pseudonovel
            * loss_rejection_episode_pseudonovel
            + alpha_rejection_supcon * loss_rejection_supcon
            + alpha_rejection_superclass_supcon * loss_rejection_superclass_supcon
            + alpha_rejection_center * loss_rejection_center
            + alpha_rejection_decorrelation * loss_rejection_decorrelation
            + alpha_rejection_variance_floor * loss_rejection_variance_floor
            + alpha_kd * loss_kd
            + alpha_feat_kd * loss_feat_kd
            + alpha_centered_feat_kd * loss_centered_feat_kd
            + alpha_class_center_feat_kd * loss_class_center_feat_kd
            + alpha_class_holdout_proxy * loss_class_holdout_proxy
            + alpha_relational_kd * loss_relational_kd
            + alpha_classification_view_consistency
            * loss_classification_view_consistency
            + alpha_rejection_kd * loss_rejection_kd
            + alpha_rejection_feat_kd * loss_rejection_feat_kd
            + alpha_rejection_relational_kd * loss_rejection_relational_kd
            + alpha_rejection_confidence_relational_kd
            * loss_rejection_confidence_relational_kd
            + alpha_supcon * loss_supcon
            + alpha_raw_supcon * loss_raw_supcon
            + alpha_structure_supcon * loss_structure_supcon
            + alpha_proto * loss_proto
            + alpha_center * loss_center
            + alpha_radius * loss_radius
            + alpha_center_margin * loss_center_margin
            + alpha_proto_repulsion * loss_proto_repulsion
            + alpha_proxy * loss_proxy
            + alpha_pseudo * loss_pseudo
            + alpha_energy * loss_energy
            + alpha_vos * loss_vos
            + alpha_vos_rejection * loss_vos_rejection
            + alpha_discovery * loss_discovery
            + alpha_discovery_unknown * loss_discovery_unknown
            + alpha_discovery_energy * loss_discovery_energy
            + alpha_discovery_energy_pu * loss_discovery_energy_pu
            + alpha_discovery_uniform * loss_discovery_uniform
            + alpha_discovery_feature_consistency * loss_discovery_feature_consistency
            + alpha_discovery_rejection_consistency
            * loss_discovery_rejection_consistency
            + alpha_discovery_rejection_rank_consistency
            * loss_discovery_rejection_rank_consistency
            + alpha_discovery_projection_consistency * loss_discovery_projection_consistency
            + alpha_discovery_feature_margin * loss_discovery_feature_margin
            + alpha_discovery_rejection_feature_margin
            * loss_discovery_rejection_feature_margin
            + alpha_discovery_rejection_feature_separation
            * loss_discovery_rejection_feature_separation
            + alpha_discovery_uncertainty_feature_margin
            * loss_discovery_uncertainty_feature_margin
            + alpha_discovery_objectosphere * loss_discovery_objectosphere
            + alpha_discovery_feature_separation * loss_discovery_feature_separation
            + alpha_discovery_boundary * loss_discovery_boundary
            + alpha_discovery_knn_boundary * loss_discovery_knn_boundary
            + alpha_discovery_rejection_knn_boundary
            * loss_discovery_rejection_knn_boundary
            + alpha_discovery_uncertainty_separation * loss_discovery_uncertainty_separation
            + alpha_discovery_uncertainty_pu * loss_discovery_uncertainty_pu
            + alpha_discovery_rejection_pu_feature_margin
            * loss_discovery_rejection_pu_feature_margin
            + alpha_discovery_rejection_boundary * loss_discovery_rejection_boundary
            + alpha_discovery_selective_unknown * loss_discovery_selective_unknown
            + alpha_discovery_selective_energy * loss_discovery_selective_energy
            + alpha_discovery_known_consistency * loss_discovery_known_consistency
            + alpha_angular * loss_angular
            + alpha_proxy_anchor * loss_proxy_anchor
            + alpha_hard_proxy_margin * loss_hard_proxy_margin
            + alpha_reciprocal * loss_reciprocal
            + alpha_joint_discovery * loss_joint_discovery
            + alpha_joint_proto_repulsion * joint_proto_repulsion
            + alpha_joint_known_ce * loss_joint_known_ce
            + alpha_joint_known_consistency * loss_joint_known_consistency
            + alpha_joint_gate * joint_gate
            + alpha_joint_novel_margin * loss_joint_novel_margin
            + alpha_outlier_uniform * loss_outlier_uniform
            + alpha_outlier_energy * loss_outlier_energy
            + alpha_outlier_uncertainty * loss_outlier_uncertainty
            + alpha_outlier_feature_margin * loss_outlier_feature_margin
            + alpha_outlier_rejection_feature_margin
            * loss_outlier_rejection_feature_margin
            + alpha_outlier_rejection_uniform * loss_outlier_rejection_uniform
        )
        rejection_known_objective = (
            alpha_unc * loss_unc
            + alpha_rejection_known_ce * loss_rejection_ce
            + alpha_rejection_supcon * loss_rejection_supcon
            + alpha_rejection_superclass_supcon * loss_rejection_superclass_supcon
            + alpha_rejection_center * loss_rejection_center
            + alpha_rejection_decorrelation * loss_rejection_decorrelation
            + alpha_rejection_variance_floor * loss_rejection_variance_floor
        )
        rejection_auxiliary_objectives = {
            "episode_pseudonovel": (
                alpha_rejection_episode_pseudonovel * loss_rejection_episode_pseudonovel
            ),
            "kd": alpha_rejection_kd * loss_rejection_kd,
            "feat_kd": alpha_rejection_feat_kd * loss_rejection_feat_kd,
            "relational_kd": alpha_rejection_relational_kd * loss_rejection_relational_kd,
            "confidence_relational_kd": (
                alpha_rejection_confidence_relational_kd
                * loss_rejection_confidence_relational_kd
            ),
            "discovery_pu_margin": (
                alpha_discovery_rejection_pu_feature_margin
                * loss_discovery_rejection_pu_feature_margin
            ),
            "discovery_boundary": (
                alpha_discovery_rejection_boundary * loss_discovery_rejection_boundary
            ),
            "discovery_margin": (
                alpha_discovery_rejection_feature_margin
                * loss_discovery_rejection_feature_margin
            ),
            "discovery_separation": (
                alpha_discovery_rejection_feature_separation
                * loss_discovery_rejection_feature_separation
            ),
            "discovery_knn": (
                alpha_discovery_rejection_knn_boundary
                * loss_discovery_rejection_knn_boundary
            ),
            "uncertainty_margin": (
                alpha_discovery_uncertainty_feature_margin
                * loss_discovery_uncertainty_feature_margin
            ),
            "uncertainty_separation": (
                alpha_discovery_uncertainty_separation
                * loss_discovery_uncertainty_separation
            ),
            "uncertainty_pu": alpha_discovery_uncertainty_pu * loss_discovery_uncertainty_pu,
            "outlier_margin": (
                alpha_outlier_rejection_feature_margin
                * loss_outlier_rejection_feature_margin
            ),
            "outlier_uncertainty": alpha_outlier_uncertainty * loss_outlier_uncertainty,
            "outlier_uniform": (
                alpha_outlier_rejection_uniform * loss_outlier_rejection_uniform
            ),
            "vos_rejection": alpha_vos_rejection * loss_vos_rejection,
        }
        rejection_auxiliary_weights = {
            "episode_pseudonovel": alpha_rejection_episode_pseudonovel,
            "kd": alpha_rejection_kd,
            "feat_kd": alpha_rejection_feat_kd,
            "relational_kd": alpha_rejection_relational_kd,
            "confidence_relational_kd": alpha_rejection_confidence_relational_kd,
            "discovery_pu_margin": alpha_discovery_rejection_pu_feature_margin,
            "discovery_boundary": alpha_discovery_rejection_boundary,
            "discovery_margin": alpha_discovery_rejection_feature_margin,
            "discovery_separation": alpha_discovery_rejection_feature_separation,
            "discovery_knn": alpha_discovery_rejection_knn_boundary,
            "uncertainty_margin": alpha_discovery_uncertainty_feature_margin,
            "uncertainty_separation": alpha_discovery_uncertainty_separation,
            "uncertainty_pu": alpha_discovery_uncertainty_pu,
            "outlier_margin": alpha_outlier_rejection_feature_margin,
            "outlier_uncertainty": alpha_outlier_uncertainty,
            "outlier_uniform": alpha_outlier_rejection_uniform,
            "vos_rejection": alpha_vos_rejection,
        }
        rejection_auxiliary_objective = sum(
            rejection_auxiliary_objectives.values(),
            loss.new_zeros(()),
        )
        if audit_loss_gradients:
            gradient_diagnostics = compute_encoder_gradient_diagnostics(
                {
                    "ce": loss_ce,
                    "kd": loss_kd,
                    "centered_feat_kd_term": (
                        alpha_centered_feat_kd * loss_centered_feat_kd
                    ),
                    "class_center_feat_kd_term": (
                        alpha_class_center_feat_kd * loss_class_center_feat_kd
                    ),
                    "class_holdout_proxy_term": (
                        alpha_class_holdout_proxy * loss_class_holdout_proxy
                    ),
                    "classification_view_consistency_term": (
                        alpha_classification_view_consistency
                        * loss_classification_view_consistency
                    ),
                    # Record the coefficient-scaled relation term so the
                    # audit reflects the gradient that actually contributes
                    # to the optimizer objective, not only its raw loss.
                    "relational_kd_term": alpha_relational_kd * loss_relational_kd,
                    "supcon": loss_supcon,
                    "unc": loss_unc,
                    "discovery_uncertainty_pu": loss_discovery_uncertainty_pu,
                    "discovery_feature_margin": loss_discovery_feature_margin,
                    "discovery_uncertainty_feature_margin": (
                        loss_discovery_uncertainty_feature_margin
                    ),
                    # The shared-feature kNN boundary term was previously
                    # omitted from the encoder audit.  Its scalar loss being
                    # non-zero is not enough to establish that it changes
                    # the representation: record its actual encoder gradient
                    # norm and conflicts with the main objectives.
                    "discovery_knn_boundary": loss_discovery_knn_boundary,
                    "discovery_boundary": loss_discovery_boundary,
                    # VOS uses real-known logits as one side of its energy
                    # margin, so it can update the encoder even when virtual
                    # source features are detached. The isolated term below
                    # measures only gradients through synthesized features.
                    "vos_total_term": alpha_vos * loss_vos,
                    "vos_virtual_source_path": (
                        alpha_vos * loss_vos_virtual_path
                    ),
                },
                encoder_parameters,
            )
            classifier_gradient_diagnostics = compute_parameter_gradient_diagnostics(
                {"vos_total_term": alpha_vos * loss_vos},
                classifier_parameters,
                prefix="classifier",
            )
            # Audit the actual independent rejection branch separately.  These
            # are weighted loss contributions, so a disabled coefficient is
            # reported as zero rather than being mistaken for active training.
            rejection_gradient_diagnostics = compute_parameter_gradient_diagnostics(
                {
                    "known_uncertainty_term": alpha_unc * loss_unc,
                    "known_ce_term": alpha_rejection_known_ce * loss_rejection_ce,
                    "episode_pseudonovel_term": (
                        alpha_rejection_episode_pseudonovel
                        * loss_rejection_episode_pseudonovel
                    ),
                    "supcon_term": alpha_rejection_supcon * loss_rejection_supcon,
                    "center_term": alpha_rejection_center * loss_rejection_center,
                    "decorrelation_term": (
                        alpha_rejection_decorrelation * loss_rejection_decorrelation
                    ),
                    "variance_floor_term": (
                        alpha_rejection_variance_floor * loss_rejection_variance_floor
                    ),
                    "kd_term": alpha_rejection_kd * loss_rejection_kd,
                    "feat_kd_term": alpha_rejection_feat_kd * loss_rejection_feat_kd,
                    "relational_kd_term": (
                        alpha_rejection_relational_kd * loss_rejection_relational_kd
                    ),
                    "confidence_relational_kd_term": (
                        alpha_rejection_confidence_relational_kd
                        * loss_rejection_confidence_relational_kd
                    ),
                    "discovery_consistency_term": (
                        alpha_discovery_rejection_consistency
                        * loss_discovery_rejection_consistency
                    ),
                    "discovery_score_consistency_term": (
                        alpha_discovery_rejection_score_consistency
                        * loss_discovery_rejection_score_consistency
                    ),
                    "discovery_rank_consistency_term": (
                        alpha_discovery_rejection_rank_consistency
                        * loss_discovery_rejection_rank_consistency
                    ),
                    "discovery_margin_term": (
                        alpha_discovery_rejection_feature_margin
                        * loss_discovery_rejection_feature_margin
                    ),
                    "discovery_separation_term": (
                        alpha_discovery_rejection_feature_separation
                        * loss_discovery_rejection_feature_separation
                    ),
                    "discovery_knn_term": (
                        alpha_discovery_rejection_knn_boundary
                        * loss_discovery_rejection_knn_boundary
                    ),
                    "discovery_pu_margin_term": (
                        alpha_discovery_rejection_pu_feature_margin
                        * loss_discovery_rejection_pu_feature_margin
                    ),
                    "discovery_uncertainty_margin_term": (
                        alpha_discovery_uncertainty_feature_margin
                        * loss_discovery_uncertainty_feature_margin
                    ),
                    "discovery_uncertainty_separation_term": (
                        alpha_discovery_uncertainty_separation
                        * loss_discovery_uncertainty_separation
                    ),
                    "discovery_uncertainty_pu_term": (
                        alpha_discovery_uncertainty_pu
                        * loss_discovery_uncertainty_pu
                    ),
                    "discovery_boundary_term": (
                        alpha_discovery_rejection_boundary
                        * loss_discovery_rejection_boundary
                    ),
                    "outlier_margin_term": (
                        alpha_outlier_rejection_feature_margin
                        * loss_outlier_rejection_feature_margin
                    ),
                    "outlier_uncertainty_term": (
                        alpha_outlier_uncertainty * loss_outlier_uncertainty
                    ),
                    "outlier_uniform_term": (
                        alpha_outlier_rejection_uniform
                        * loss_outlier_rejection_uniform
                    ),
                    "vos_rejection_term": alpha_vos_rejection * loss_vos_rejection,
                },
                rejection_parameters,
                prefix="rejection",
                pair_names=(
                    ("known_uncertainty_term", "known_ce_term"),
                    ("known_ce_term", "episode_pseudonovel_term"),
                    ("known_uncertainty_term", "discovery_uncertainty_pu_term"),
                    ("known_uncertainty_term", "outlier_uncertainty_term"),
                    ("known_ce_term", "kd_term"),
                    ("known_ce_term", "discovery_knn_term"),
                    ("known_ce_term", "discovery_pu_margin_term"),
                    ("known_ce_term", "discovery_boundary_term"),
                    ("known_ce_term", "outlier_margin_term"),
                    ("known_ce_term", "outlier_uniform_term"),
                    ("discovery_uncertainty_pu_term", "outlier_uncertainty_term"),
                    ("discovery_uncertainty_pu_term", "discovery_boundary_term"),
                    ("discovery_boundary_term", "outlier_margin_term"),
                    ("discovery_boundary_term", "outlier_uniform_term"),
                ),
            )
            structure_gradient_diagnostics = compute_parameter_gradient_diagnostics(
                {
                    "structure_supcon_term": (
                        alpha_structure_supcon * loss_structure_supcon
                    )
                },
                structure_parameters,
                prefix="structure",
            )
            gradient_diagnostics.update(rejection_gradient_diagnostics)
            gradient_diagnostics.update(structure_gradient_diagnostics)
            gradient_diagnostics.update(classifier_gradient_diagnostics)
            gradient_audit_batches += 1
            for name, value in gradient_diagnostics.items():
                gradient_audit_sums[name] = gradient_audit_sums.get(name, 0.0) + value
        if audit_ce_encoder_gradient_first_batch and ce_encoder_gradient_norm_first_batch is None:
            first_batch_encoder_parameters = list(student.encoder.parameters())
            first_batch_gradient = compute_parameter_gradient_diagnostics(
                {"ce": loss_ce}, first_batch_encoder_parameters
            )
            ce_encoder_gradient_norm_first_batch = first_batch_gradient["grad_norm_ce"]
        classifier_before_step = (
            [parameter.detach().clone() for parameter in classifier_parameters]
            if audit_loss_gradients
            else None
        )
        optimizer.zero_grad()
        if rejection_gradient_conflict_mode != "off" and rejection_parameters:
            rejection_gradient_conflict_total_batches += 1
            reference_gradients = _parameter_gradients_or_zeros(
                rejection_known_objective, rejection_parameters
            )
            if rejection_gradient_conflict_mode == "project_auxiliary_componentwise":
                rejection_gradient_componentwise_total_batches += 1
                active_auxiliary_objectives = {
                    name: objective
                    for name, objective in rejection_auxiliary_objectives.items()
                    if rejection_auxiliary_weights[name] != 0.0
                    and objective.requires_grad
                }
                rejection_gradient_componentwise_active_terms_sum += len(
                    active_auxiliary_objectives
                )
                auxiliary_gradients = {
                    name: _parameter_gradients_or_zeros(objective, rejection_parameters)
                    for name, objective in active_auxiliary_objectives.items()
                }
                projected_gradients, component_stats = (
                    project_auxiliary_gradients_componentwise_against_reference(
                        reference_gradients,
                        auxiliary_gradients,
                        rejection_parameters,
                    )
                )
                conflict_count = 0
                projection_sum = 0.0
                for name, details in component_stats.items():
                    rejection_gradient_componentwise_seen_batches[name] = (
                        rejection_gradient_componentwise_seen_batches.get(name, 0) + 1
                    )
                    rejection_gradient_componentwise_conflict_counts[name] = (
                        rejection_gradient_componentwise_conflict_counts.get(name, 0)
                        + int(details["conflict"])
                    )
                    rejection_gradient_componentwise_projection_sums[name] = (
                        rejection_gradient_componentwise_projection_sums.get(name, 0.0)
                        + float(details["projection_fraction"])
                    )
                    conflict_count += int(details["conflict"])
                    projection_sum += float(details["projection_fraction"])
                rejection_gradient_conflict_batches += int(conflict_count > 0)
                rejection_gradient_conflict_projection_sum += projection_sum / max(
                    len(component_stats), 1
                )
            else:
                auxiliary_gradients = _parameter_gradients_or_zeros(
                    rejection_auxiliary_objective, rejection_parameters
                )
                projected_gradients, conflict_stats = (
                    project_auxiliary_gradient_against_reference(
                        reference_gradients,
                        auxiliary_gradients,
                        rejection_parameters,
                    )
                )
                rejection_gradient_conflict_batches += int(conflict_stats["conflict"])
                rejection_gradient_conflict_projection_sum += float(
                    conflict_stats["projection_fraction"]
                )
            (loss - rejection_known_objective - rejection_auxiliary_objective).backward()
            for parameter, reference, auxiliary in zip(
                rejection_parameters, reference_gradients, projected_gradients
            ):
                reference = reference if reference is not None else torch.zeros_like(parameter)
                gradient = reference.detach() + auxiliary.detach()
                if parameter.grad is None:
                    parameter.grad = gradient.clone()
                else:
                    parameter.grad.add_(gradient)
        else:
            loss.backward()
        optimizer.step()
        if classifier_before_step is not None:
            update_sq = sum(
                (parameter.detach() - before).float().square().sum()
                for parameter, before in zip(classifier_parameters, classifier_before_step)
            )
            student_classifier_update_meter.update(
                float(update_sq.sqrt().item()), images.size(0)
            )
        if (
            joint_pseudo_target_model is not None
            and joint_pseudo_target_novel_head is not None
        ):
            update_ema_model(
                joint_pseudo_target_model,
                student,
                decay=joint_pseudo_target_decay,
            )
            update_ema_model(
                joint_pseudo_target_novel_head,
                novel_head,
                decay=joint_pseudo_target_decay,
            )
        if (
            novel_head is not None
            and alpha_joint_discovery > 0.0
            and (alpha_joint_memory_neighbor > 0.0 or joint_global_assignment)
            and first_novel_logits is not None
        ):
            with torch.no_grad():
                memory_features_batch = 0.5 * (
                    first_features.detach() + second_features.detach()
                )
                memory_known_first = (
                    first_known_logits.detach()
                    if (
                        joint_space == "unified"
                        and not joint_mixed_residual
                        and not joint_novel_mass
                        and first_known_logits is not None
                    )
                    else None
                )
                memory_known_second = (
                    second_known_logits.detach()
                    if (
                        joint_space == "unified"
                        and not joint_mixed_residual
                        and not joint_novel_mass
                        and second_known_logits is not None
                    )
                    else None
                )
                first_memory_logits = combine_known_novel_logits(
                    memory_known_first,
                    first_novel_logits.detach(),
                    known_temperature=joint_known_temperature,
                )
                second_memory_logits = combine_known_novel_logits(
                    memory_known_second,
                    second_novel_logits.detach(),
                    known_temperature=joint_known_temperature,
                )
                memory_logits_batch = 0.5 * (
                    first_memory_logits + second_memory_logits
                )
                if joint_sample_weights is not None:
                    keep = joint_sample_weights.detach() > 0.05
                    memory_features_batch = memory_features_batch[keep]
                    memory_logits_batch = memory_logits_batch[keep]
                if memory_features_batch.numel() > 0:
                    if joint_memory_features is None:
                        joint_memory_features = memory_features_batch
                        joint_memory_logits = memory_logits_batch
                    else:
                        joint_memory_features = torch.cat(
                            [joint_memory_features, memory_features_batch], dim=0
                        )[-max(int(joint_memory_size), 1):]
                        joint_memory_logits = torch.cat(
                            [joint_memory_logits, memory_logits_batch], dim=0
                        )[-max(int(joint_memory_size), 1):]
                    joint_memory_bank["features"] = joint_memory_features
                    joint_memory_bank["logits"] = joint_memory_logits
        if discovery_selection_model is not None and discovery_selection_model_updates_ema:
            update_ema_model(discovery_selection_model, student, decay=discovery_ema_decay)
        ce_meter.update(loss_ce.item(), images.size(0))
        kd_meter.update(loss_kd.item(), images.size(0))
        kd_target_meter.update(loss_kd_target.item(), images.size(0))
        kd_non_target_meter.update(loss_kd_non_target.item(), images.size(0))
        kd_non_target_weighted_meter.update(
            loss_kd_non_target_weighted.item(), images.size(0)
        )
        kd_weight_mean_meter.update(diagnostic_kd_weights.mean().item(), images.size(0))
        kd_weight_std_meter.update(
            diagnostic_kd_weights.std(unbiased=False).item(), images.size(0)
        )
        kd_weight_ess_meter.update(kd_weight_ess_fraction.item(), images.size(0))
        kd_selective_active_fraction_meter.update(
            selective_active_fraction.item(), images.size(0)
        )
        kd_target_repair_mean_meter.update(
            kd_target_repair_mean.item(), images.size(0)
        )
        kd_error_repair_active_fraction_meter.update(
            kd_error_repair_active_fraction.item(), images.size(0)
        )
        kd_error_repair_mean_meter.update(
            kd_error_repair_mean.item(), images.size(0)
        )
        kd_confidence_target_repair_mean_meter.update(
            kd_confidence_target_repair_mean.item(), images.size(0)
        )
        feat_kd_meter.update(loss_feat_kd.item(), images.size(0))
        centered_feat_kd_meter.update(loss_centered_feat_kd.item(), images.size(0))
        centered_feat_kd_active_fraction_meter.update(
            centered_feat_kd_active_fraction, images.size(0)
        )
        class_center_feat_kd_meter.update(
            loss_class_center_feat_kd.item(), images.size(0)
        )
        class_center_feat_kd_active_fraction_meter.update(
            class_center_feat_kd_active_fraction, images.size(0)
        )
        class_holdout_proxy_meter.update(loss_class_holdout_proxy.item(), images.size(0))
        class_holdout_proxy_active_fraction_meter.update(
            class_holdout_proxy_active_fraction, images.size(0)
        )
        classification_view_consistency_meter.update(
            loss_classification_view_consistency.item(), images.size(0)
        )
        relational_kd_meter.update(loss_relational_kd.item(), images.size(0))
        unc_meter.update(loss_unc.item(), images.size(0))
        rejection_ce_meter.update(loss_rejection_ce.item(), images.size(0))
        rejection_episode_pseudonovel_meter.update(
            loss_rejection_episode_pseudonovel.item(), images.size(0)
        )
        rejection_episode_pseudonovel_fraction_meter.update(
            float(episode_pseudo_novel_mask.float().mean().item()), images.size(0)
        )
        rejection_supcon_meter.update(loss_rejection_supcon.item(), images.size(0))
        rejection_superclass_supcon_meter.update(
            loss_rejection_superclass_supcon.item(), images.size(0)
        )
        rejection_center_meter.update(loss_rejection_center.item(), images.size(0))
        rejection_decorrelation_meter.update(
            loss_rejection_decorrelation.item(), images.size(0)
        )
        rejection_variance_floor_meter.update(
            loss_rejection_variance_floor.item(), images.size(0)
        )
        rejection_kd_meter.update(loss_rejection_kd.item(), images.size(0))
        rejection_feat_kd_meter.update(loss_rejection_feat_kd.item(), images.size(0))
        rejection_relational_kd_meter.update(
            loss_rejection_relational_kd.item(), images.size(0)
        )
        rejection_confidence_relational_kd_meter.update(
            loss_rejection_confidence_relational_kd.item(), images.size(0)
        )
        rejection_confidence_relational_kd_gate_meter.update(
            rejection_confidence_relational_kd_gate.item(), images.size(0)
        )
        sc_meter.update(loss_supcon.item(), images.size(0))
        raw_sc_meter.update(loss_raw_supcon.item(), images.size(0))
        structure_supcon_meter.update(
            loss_structure_supcon.item(), images.size(0)
        )
        proto_meter.update(loss_proto.item(), images.size(0))
        center_meter.update(loss_center.item(), images.size(0))
        radius_meter.update(loss_radius.item(), images.size(0))
        center_margin_meter.update(loss_center_margin.item(), images.size(0))
        proto_repulsion_meter.update(loss_proto_repulsion.item(), images.size(0))
        proxy_meter.update(loss_proxy.item(), images.size(0))
        pseudo_meter.update(loss_pseudo.item(), images.size(0))
        energy_meter.update(loss_energy.item(), images.size(0))
        vos_meter.update(loss_vos.item(), images.size(0))
        vos_rejection_meter.update(loss_vos_rejection.item(), images.size(0))
        discovery_meter.update(loss_discovery.item(), images.size(0))
        discovery_unknown_meter.update(loss_discovery_unknown.item(), images.size(0))
        discovery_energy_meter.update(loss_discovery_energy.item(), images.size(0))
        discovery_energy_pu_meter.update(loss_discovery_energy_pu.item(), images.size(0))
        discovery_uniform_meter.update(loss_discovery_uniform.item(), images.size(0))
        discovery_feature_margin_meter.update(loss_discovery_feature_margin.item(), images.size(0))
        discovery_rejection_feature_margin_meter.update(
            loss_discovery_rejection_feature_margin.item(), images.size(0)
        )
        discovery_rejection_feature_separation_meter.update(
            loss_discovery_rejection_feature_separation.item(), images.size(0)
        )
        discovery_feature_consistency_meter.update(
            loss_discovery_feature_consistency.item(), images.size(0)
        )
        discovery_rejection_consistency_meter.update(
            loss_discovery_rejection_consistency.item(), images.size(0)
        )
        discovery_rejection_score_consistency_meter.update(
            loss_discovery_rejection_score_consistency.item(), images.size(0)
        )
        discovery_rejection_rank_consistency_meter.update(
            loss_discovery_rejection_rank_consistency.item(), images.size(0)
        )
        discovery_projection_consistency_meter.update(
            loss_discovery_projection_consistency.item(), images.size(0)
        )
        discovery_uncertainty_feature_margin_meter.update(
            loss_discovery_uncertainty_feature_margin.item(), images.size(0)
        )
        discovery_uncertainty_feature_margin_weight_meter.update(
            discovery_uncertainty_feature_margin_weight_mean, images.size(0)
        )
        discovery_objectosphere_meter.update(loss_discovery_objectosphere.item(), images.size(0))
        discovery_feature_separation_meter.update(loss_discovery_feature_separation.item(), images.size(0))
        discovery_boundary_meter.update(loss_discovery_boundary.item(), images.size(0))
        discovery_knn_boundary_meter.update(
            loss_discovery_knn_boundary.item(), images.size(0)
        )
        discovery_rejection_knn_boundary_meter.update(
            loss_discovery_rejection_knn_boundary.item(), images.size(0)
        )
        discovery_uncertainty_separation_meter.update(
            loss_discovery_uncertainty_separation.item(), images.size(0)
        )
        discovery_uncertainty_pu_meter.update(
            loss_discovery_uncertainty_pu.item(), images.size(0)
        )
        discovery_uncertainty_pu_weight_meter.update(
            discovery_uncertainty_pu_weight_mean, images.size(0)
        )
        discovery_rejection_pu_feature_margin_meter.update(
            loss_discovery_rejection_pu_feature_margin.item(), images.size(0)
        )
        discovery_rejection_boundary_meter.update(
            loss_discovery_rejection_boundary.item(), images.size(0)
        )
        discovery_selective_unknown_meter.update(loss_discovery_selective_unknown.item(), images.size(0))
        discovery_selective_energy_meter.update(loss_discovery_selective_energy.item(), images.size(0))
        angular_meter.update(loss_angular.item(), images.size(0))
        proxy_anchor_meter.update(loss_proxy_anchor.item(), images.size(0))
        hard_proxy_margin_meter.update(loss_hard_proxy_margin.item(), images.size(0))
        reciprocal_meter.update(loss_reciprocal.item(), images.size(0))
        discovery_selected_meter.update(discovery_selected_ratio, images.size(0))
        discovery_raw_selected_meter.update(discovery_raw_selected_ratio, images.size(0))
        discovery_neighbor_agreement_meter.update(discovery_neighbor_agreement, images.size(0))
        discovery_weight_mean_meter.update(discovery_weight_mean, images.size(0))
        discovery_known_consistency_meter.update(
            loss_discovery_known_consistency.item(), images.size(0)
        )
        discovery_known_anchor_ratio_meter.update(
            discovery_known_anchor_ratio, images.size(0)
        )
        discovery_known_anchor_known_fraction_meter.update(
            anchor_known_fraction if alpha_discovery_known_consistency > 0.0 else 0.0,
            images.size(0),
        )
        feature_candidate_ratio_meter.update(feature_candidate_ratio, images.size(0))
        feature_candidate_weight_mean_meter.update(
            feature_candidate_weight_mean, images.size(0)
        )
        feature_candidate_known_fraction_meter.update(
            feature_candidate_known_fraction, images.size(0)
        )
        feature_candidate_unknown_recall_meter.update(
            feature_candidate_unknown_recall, images.size(0)
        )
        feature_candidate_known_selection_rate_meter.update(
            feature_candidate_known_selection_rate, images.size(0)
        )
        feature_candidate_view_agreement_meter.update(
            feature_candidate_view_agreement, images.size(0)
        )
        discovery_knn_mixed_selection_rate_meter.update(
            discovery_knn_mixed_selection_rate, images.size(0)
        )
        discovery_knn_known_selection_rate_meter.update(
            discovery_knn_known_selection_rate, images.size(0)
        )
        discovery_knn_effective_prior_meter.update(
            discovery_knn_effective_prior, images.size(0)
        )
        discovery_boundary_effective_prior_meter.update(
            discovery_boundary_effective_prior, images.size(0)
        )
        joint_meter.update(loss_joint_discovery.item(), images.size(0))
        joint_consistency_meter.update(joint_consistency.item(), images.size(0))
        joint_balance_meter.update(joint_balance.item(), images.size(0))
        joint_information_meter.update(joint_information.item(), images.size(0))
        joint_neighbor_meter.update(joint_neighbor.item(), images.size(0))
        joint_memory_neighbor_meter.update(
            joint_memory_neighbor.item(), images.size(0)
        )
        joint_pseudo_meter.update(joint_pseudo.item(), images.size(0))
        joint_assignment_entropy_meter.update(
            joint_assignment_entropy.item(), images.size(0)
        )
        joint_assignment_max_probability_meter.update(
            joint_assignment_max_probability.item(), images.size(0)
        )
        joint_assignment_active_classes_meter.update(
            joint_assignment_active_classes.item(), images.size(0)
        )
        joint_global_assignment_entropy_meter.update(
            joint_global_assignment_entropy.item(), images.size(0)
        )
        joint_global_assignment_max_probability_meter.update(
            joint_global_assignment_max_probability.item(), images.size(0)
        )
        joint_global_assignment_active_classes_meter.update(
            joint_global_assignment_active_classes.item(), images.size(0)
        )
        joint_gate_meter.update(joint_gate.item(), images.size(0))
        joint_proto_repulsion_meter.update(joint_proto_repulsion.item(), images.size(0))
        joint_known_ce_meter.update(loss_joint_known_ce.item(), images.size(0))
        joint_candidate_meter.update(joint_candidate_ratio_value, images.size(0))
        joint_known_consistency_meter.update(
            loss_joint_known_consistency.item(), images.size(0)
        )
        joint_residual_weight_meter.update(joint_residual_weight_value, images.size(0))
        joint_novel_mass_weight_meter.update(joint_novel_mass_weight_value, images.size(0))
        joint_novel_margin_meter.update(joint_novel_margin_value, images.size(0))
        joint_novel_neighbor_support_meter.update(
            joint_novel_neighbor_support_value, images.size(0)
        )
        outlier_uniform_meter.update(loss_outlier_uniform.item(), images.size(0))
        outlier_energy_meter.update(loss_outlier_energy.item(), images.size(0))
        outlier_uncertainty_meter.update(loss_outlier_uncertainty.item(), images.size(0))
        outlier_feature_margin_meter.update(loss_outlier_feature_margin.item(), images.size(0))
        outlier_rejection_feature_margin_meter.update(
            loss_outlier_rejection_feature_margin.item(), images.size(0)
        )
        outlier_rejection_uniform_meter.update(
            loss_outlier_rejection_uniform.item(), images.size(0)
        )
    stats = {
        "ce": ce_meter.avg,
        "kd": kd_meter.avg,
        "kd_target": kd_target_meter.avg,
        "kd_non_target": kd_non_target_meter.avg,
        "kd_non_target_weighted": kd_non_target_weighted_meter.avg,
        "kd_uncertainty_weight_applied": bool(
            kd_mode in {"uncertainty", "uncertainty_decoupled"}
        ),
        "kd_quality_weight_applied": bool(kd_mode == "quality_aware"),
        "kd_target_repair_applied": bool(kd_mode == "uncertainty_target_repair"),
        "kd_error_repair_applied": bool(kd_mode in {"teacher_error_repair", "uncertainty_error_repair"}),
        "kd_selective_applied": bool(kd_mode == "selective"),
        "kd_selective_active_fraction": kd_selective_active_fraction_meter.avg,
        "kd_target_repair_mean": kd_target_repair_mean_meter.avg,
        "kd_error_repair_active_fraction": kd_error_repair_active_fraction_meter.avg,
        "kd_error_repair_mean": kd_error_repair_mean_meter.avg,
        "kd_confidence_target_repair_applied": bool(kd_mode == "confidence_target_repair"),
        "kd_confidence_target_repair_mean": kd_confidence_target_repair_mean_meter.avg,
        "kd_quality_floor": float(kd_quality_floor),
        "kd_quality_power": float(kd_quality_power),
        "kd_quality_weight_mode": str(kd_quality_weight_mode),
        "kd_weight_mean": kd_weight_mean_meter.avg,
        "kd_weight_std": kd_weight_std_meter.avg,
        "kd_weight_ess_fraction": kd_weight_ess_meter.avg,
        "feat_kd": feat_kd_meter.avg,
        "centered_feat_kd": centered_feat_kd_meter.avg,
        "centered_feat_kd_active_fraction": centered_feat_kd_active_fraction_meter.avg,
        "class_center_feat_kd": class_center_feat_kd_meter.avg,
        "class_center_feat_kd_active_fraction": class_center_feat_kd_active_fraction_meter.avg,
        "class_holdout_proxy": class_holdout_proxy_meter.avg,
        "class_holdout_proxy_active_fraction": class_holdout_proxy_active_fraction_meter.avg,
        "classification_view_consistency": classification_view_consistency_meter.avg,
        "classification_view_consistency_applied": bool(
            alpha_classification_view_consistency > 0.0
        ),
        "paired_classification_views": bool(paired_classification_views),
        "relational_kd": relational_kd_meter.avg,
        "unc": unc_meter.avg,
        "rejection_ce": rejection_ce_meter.avg,
        "rejection_episode_pseudonovel": rejection_episode_pseudonovel_meter.avg,
        "rejection_episode_pseudonovel_fraction": (
            rejection_episode_pseudonovel_fraction_meter.avg
        ),
        "rejection_supcon": rejection_supcon_meter.avg,
        "rejection_superclass_supcon": rejection_superclass_supcon_meter.avg,
        "rejection_center": rejection_center_meter.avg,
        "rejection_decorrelation": rejection_decorrelation_meter.avg,
        "rejection_variance_floor": rejection_variance_floor_meter.avg,
        "rejection_kd": rejection_kd_meter.avg,
        "rejection_feat_kd": rejection_feat_kd_meter.avg,
        "rejection_relational_kd": rejection_relational_kd_meter.avg,
        "rejection_confidence_relational_kd": rejection_confidence_relational_kd_meter.avg,
        "rejection_confidence_relational_kd_gate_fraction": rejection_confidence_relational_kd_gate_meter.avg,
        "supcon": sc_meter.avg,
        "raw_supcon": raw_sc_meter.avg,
        "structure_supcon": structure_supcon_meter.avg,
        "proto": proto_meter.avg,
        "center": center_meter.avg,
        "radius": radius_meter.avg,
        "center_margin": center_margin_meter.avg,
        "proto_repulsion": proto_repulsion_meter.avg,
        "proxy": proxy_meter.avg,
        "pseudo": pseudo_meter.avg,
        "energy": energy_meter.avg,
        "vos": vos_meter.avg,
        "vos_rejection": vos_rejection_meter.avg,
        "discovery": discovery_meter.avg,
        "discovery_unknown": discovery_unknown_meter.avg,
        "discovery_energy": discovery_energy_meter.avg,
        "discovery_energy_pu": discovery_energy_pu_meter.avg,
        "discovery_uniform": discovery_uniform_meter.avg,
        "discovery_feature_margin": discovery_feature_margin_meter.avg,
        "discovery_rejection_feature_margin": discovery_rejection_feature_margin_meter.avg,
        "discovery_rejection_feature_separation": discovery_rejection_feature_separation_meter.avg,
        "discovery_feature_consistency": discovery_feature_consistency_meter.avg,
        "discovery_rejection_consistency": discovery_rejection_consistency_meter.avg,
        "discovery_rejection_score_consistency": (
            discovery_rejection_score_consistency_meter.avg
        ),
        "discovery_rejection_rank_consistency": (
            discovery_rejection_rank_consistency_meter.avg
        ),
        "discovery_projection_consistency": discovery_projection_consistency_meter.avg,
        "discovery_uncertainty_feature_margin": discovery_uncertainty_feature_margin_meter.avg,
        "discovery_uncertainty_feature_margin_weight_mean": (
            discovery_uncertainty_feature_margin_weight_meter.avg
        ),
        "discovery_objectosphere": discovery_objectosphere_meter.avg,
        "discovery_feature_separation": discovery_feature_separation_meter.avg,
        "discovery_boundary": discovery_boundary_meter.avg,
        "discovery_knn_boundary": discovery_knn_boundary_meter.avg,
        "discovery_rejection_knn_boundary": (
            discovery_rejection_knn_boundary_meter.avg
        ),
        "discovery_uncertainty_separation": discovery_uncertainty_separation_meter.avg,
        "discovery_uncertainty_pu": discovery_uncertainty_pu_meter.avg,
        "discovery_uncertainty_pu_weight_mean": (
            discovery_uncertainty_pu_weight_meter.avg
        ),
        "discovery_rejection_pu_feature_margin": (
            discovery_rejection_pu_feature_margin_meter.avg
        ),
        "discovery_rejection_boundary": discovery_rejection_boundary_meter.avg,
        "discovery_selective_unknown": discovery_selective_unknown_meter.avg,
        "discovery_selective_energy": discovery_selective_energy_meter.avg,
        "angular": angular_meter.avg,
        "angular_active_ratio": angular_active_meter.avg,
        "proxy_anchor": proxy_anchor_meter.avg,
        "hard_proxy_margin": hard_proxy_margin_meter.avg,
        "reciprocal": reciprocal_meter.avg,
        "discovery_selected_ratio": discovery_selected_meter.avg,
        "discovery_raw_selected_ratio": discovery_raw_selected_meter.avg,
        "discovery_neighbor_agreement": discovery_neighbor_agreement_meter.avg,
        "discovery_weight_mean": discovery_weight_mean_meter.avg,
        "discovery_known_consistency": discovery_known_consistency_meter.avg,
        "discovery_known_anchor_ratio": discovery_known_anchor_ratio_meter.avg,
        "discovery_known_anchor_known_fraction": (
            discovery_known_anchor_known_fraction_meter.avg
            if allow_discovery_label_diagnostics
            else None
        ),
        "feature_candidate_ratio": feature_candidate_ratio_meter.avg,
        "feature_candidate_weight_mean": feature_candidate_weight_mean_meter.avg,
        "feature_candidate_known_fraction": (
            feature_candidate_known_fraction_meter.avg
            if allow_discovery_label_diagnostics
            else None
        ),
        "feature_candidate_unknown_recall": (
            feature_candidate_unknown_recall_meter.avg
            if allow_discovery_label_diagnostics
            else None
        ),
        "feature_candidate_known_selection_rate": (
            feature_candidate_known_selection_rate_meter.avg
            if allow_discovery_label_diagnostics
            else None
        ),
        "feature_candidate_novel_recall_by_raw_label": {
            raw_label: {
                "selected": int(feature_candidate_novel_selected_by_raw_label[raw_label]),
                "total": int(feature_candidate_novel_total_by_raw_label[raw_label]),
                "recall": float(
                    feature_candidate_novel_selected_by_raw_label[raw_label]
                    / max(feature_candidate_novel_total_by_raw_label[raw_label], 1)
                ),
            }
            for raw_label in sorted(feature_candidate_novel_total_by_raw_label, key=int)
        } if allow_discovery_label_diagnostics else None,
        "feature_candidate_novel_recall_summary": {
            "classes": int(len(feature_candidate_novel_total_by_raw_label)),
            "min": float(
                min(
                    (
                        feature_candidate_novel_selected_by_raw_label[key]
                        / max(feature_candidate_novel_total_by_raw_label[key], 1)
                    )
                    for key in feature_candidate_novel_total_by_raw_label
                )
            )
            if feature_candidate_novel_total_by_raw_label
            else 0.0,
            "median": float(
                np.median(
                    [
                        feature_candidate_novel_selected_by_raw_label[key]
                        / max(feature_candidate_novel_total_by_raw_label[key], 1)
                        for key in feature_candidate_novel_total_by_raw_label
                    ]
                )
            )
            if feature_candidate_novel_total_by_raw_label
            else 0.0,
            "zero_recall_classes": int(
                sum(
                    feature_candidate_novel_selected_by_raw_label[key] == 0
                    for key in feature_candidate_novel_total_by_raw_label
                )
            ),
        } if allow_discovery_label_diagnostics else None,
        "discovery_label_diagnostics_enabled": bool(allow_discovery_label_diagnostics),
        "feature_candidate_view_agreement": (
            feature_candidate_view_agreement_meter.avg
        ),
        "discovery_knn_mixed_selection_rate": (
            discovery_knn_mixed_selection_rate_meter.avg
        ),
        "discovery_knn_known_selection_rate": (
            discovery_knn_known_selection_rate_meter.avg
        ),
        "discovery_knn_effective_prior": (
            discovery_knn_effective_prior_meter.avg
        ),
        "discovery_boundary_effective_prior": (
            discovery_boundary_effective_prior_meter.avg
        ),
        "joint_discovery": joint_meter.avg,
        "joint_consistency": joint_consistency_meter.avg,
        "joint_balance": joint_balance_meter.avg,
        "joint_information": joint_information_meter.avg,
        "joint_neighbor": joint_neighbor_meter.avg,
        "joint_memory_neighbor": joint_memory_neighbor_meter.avg,
        "joint_pseudo": joint_pseudo_meter.avg,
        "joint_assignment_entropy": joint_assignment_entropy_meter.avg,
        "joint_assignment_max_probability": joint_assignment_max_probability_meter.avg,
        "joint_assignment_active_classes": joint_assignment_active_classes_meter.avg,
        "joint_global_assignment_entropy": joint_global_assignment_entropy_meter.avg,
        "joint_global_assignment_max_probability": joint_global_assignment_max_probability_meter.avg,
        "joint_global_assignment_active_classes": joint_global_assignment_active_classes_meter.avg,
        "joint_gate": joint_gate_meter.avg,
        "joint_proto_repulsion": joint_proto_repulsion_meter.avg,
        "joint_known_ce": joint_known_ce_meter.avg,
        "joint_candidate_ratio": joint_candidate_meter.avg,
        "joint_known_consistency": joint_known_consistency_meter.avg,
        "joint_residual_weight": joint_residual_weight_meter.avg,
        "joint_novel_mass_weight": joint_novel_mass_weight_meter.avg,
        "joint_novel_weight_min": joint_novel_weight_min_meter.avg,
        "joint_novel_margin": joint_novel_margin_meter.avg,
        "joint_novel_neighbor_support": joint_novel_neighbor_support_meter.avg,
        "outlier_uniform": outlier_uniform_meter.avg,
        "outlier_energy": outlier_energy_meter.avg,
        "outlier_uncertainty": outlier_uncertainty_meter.avg,
        "outlier_feature_margin": outlier_feature_margin_meter.avg,
        "outlier_rejection_feature_margin": outlier_rejection_feature_margin_meter.avg,
        "outlier_rejection_uniform": outlier_rejection_uniform_meter.avg,
    }
    if audit_loss_gradients:
        stats["gradient_audit_batches"] = gradient_audit_batches
        stats["student_classifier_update_norm"] = student_classifier_update_meter.avg
        for name, total in gradient_audit_sums.items():
            stats[f"gradient_audit_{name}"] = total / max(gradient_audit_batches, 1)
    if audit_ce_encoder_gradient_first_batch:
        stats["ce_encoder_gradient_norm_first_batch"] = float(
            ce_encoder_gradient_norm_first_batch or 0.0
        )
    stats["rejection_gradient_conflict_mode"] = rejection_gradient_conflict_mode
    stats["rejection_gradient_conflict_rate"] = (
        rejection_gradient_conflict_batches / max(rejection_gradient_conflict_total_batches, 1)
        if rejection_gradient_conflict_mode != "off"
        else 0.0
    )
    stats["rejection_gradient_conflict_projection_fraction"] = (
        rejection_gradient_conflict_projection_sum / max(rejection_gradient_conflict_total_batches, 1)
        if rejection_gradient_conflict_mode != "off"
        else 0.0
    )
    if rejection_gradient_conflict_mode == "project_auxiliary_componentwise":
        stats["rejection_gradient_componentwise_active_terms_per_batch"] = (
            rejection_gradient_componentwise_active_terms_sum
            / max(rejection_gradient_componentwise_total_batches, 1)
        )
        for name in sorted(rejection_gradient_componentwise_conflict_counts):
            safe_name = name.replace("-", "_")
            stats[f"rejection_gradient_componentwise_{safe_name}_conflict_rate"] = (
                rejection_gradient_componentwise_conflict_counts[name]
                / max(rejection_gradient_componentwise_seen_batches[name], 1)
            )
            stats[
                f"rejection_gradient_componentwise_{safe_name}_projection_fraction"
            ] = (
                rejection_gradient_componentwise_projection_sums[name]
                / max(rejection_gradient_componentwise_seen_batches[name], 1)
            )
    return stats


@torch.no_grad()
def evaluate_classification(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for batch in tqdm(loader, desc="eval-cls", leave=False):
        images, labels, raw_labels, is_known, _ = batch
        images = images.to(device)
        labels = labels.to(device)
        out = model(images)
        pred = out["logits"].argmax(dim=-1)
        mask = labels >= 0
        if mask.any():
            correct += (pred[mask] == labels[mask]).sum().item()
            total += mask.sum().item()
    return {"known_acc": correct / max(total, 1)}


@torch.no_grad()
def evaluate_representation_geometry(model, loader, device, num_classes: int):
    """Measure known-only feature geometry without using unknown labels.

    The values are diagnostics for checkpoint selection, not an open-set
    benchmark.  Class centers are computed from the validation features, then
    each sample is compared with its own center and each class center with its
    nearest *other* class center.
    """
    was_training = model.training
    model.eval()
    feature_chunks = []
    raw_feature_chunks = []
    label_chunks = []
    try:
        for batch in loader:
            images, labels = batch[0].to(device), batch[1].to(device)
            outputs = model(images)
            valid = (labels >= 0) & (labels < int(num_classes))
            if valid.any():
                raw_features = outputs["features"][valid].float()
                raw_feature_chunks.append(raw_features.cpu())
                feature_chunks.append(F.normalize(raw_features, dim=-1).cpu())
                label_chunks.append(labels[valid].cpu())
    finally:
        model.train(was_training)

    if not feature_chunks:
        return {
            "geometry_samples": 0,
            "feature_finite": False,
            "feature_raw_norm_mean": float("nan"),
            "feature_raw_norm_max": float("nan"),
            "feature_across_sample_std_mean": float("nan"),
            "feature_is_collapsed": True,
            "feature_within_mean": float("nan"),
            "feature_within_q95": float("nan"),
            "nearest_center_distance": float("nan"),
            "center_margin": float("nan"),
        }

    raw_features = torch.cat(raw_feature_chunks, dim=0)
    feature_finite = bool(torch.isfinite(raw_features).all())
    raw_norms = torch.linalg.vector_norm(raw_features, dim=1)
    feature_raw_norm_mean = float(raw_norms.mean())
    feature_raw_norm_max = float(raw_norms.max())
    feature_across_sample_std_mean = float(
        raw_features.std(dim=0, unbiased=False).mean()
    )
    feature_is_collapsed = (
        not feature_finite
        or feature_raw_norm_max <= 1e-8
        or feature_across_sample_std_mean <= 1e-8
    )
    features = torch.cat(feature_chunks, dim=0).numpy()
    labels = torch.cat(label_chunks, dim=0).numpy()
    centers = []
    within_distances = []
    for cls in range(int(num_classes)):
        class_features = features[labels == cls]
        if len(class_features) == 0:
            centers.append(np.zeros(features.shape[1], dtype=np.float32))
            continue
        center = class_features.mean(axis=0)
        center /= max(float(np.linalg.norm(center)), 1e-6)
        centers.append(center)
        within_distances.extend((1.0 - class_features @ center).tolist())

    centers = np.asarray(centers, dtype=np.float32)
    center_similarities = centers @ centers.T
    np.fill_diagonal(center_similarities, -np.inf)
    available_classes = np.flatnonzero(np.isfinite(center_similarities).any(axis=1))
    if len(available_classes) < 2:
        nearest_center_distance = float("nan")
    else:
        nearest_center_distance = float(
            np.mean(1.0 - np.max(center_similarities[available_classes], axis=1))
        )
    within_mean = float(np.mean(within_distances)) if within_distances else float("nan")
    within_q95 = float(np.quantile(within_distances, 0.95)) if within_distances else float("nan")
    return {
        "geometry_samples": int(len(features)),
        "feature_finite": feature_finite,
        "feature_raw_norm_mean": feature_raw_norm_mean,
        "feature_raw_norm_max": feature_raw_norm_max,
        "feature_across_sample_std_mean": feature_across_sample_std_mean,
        "feature_is_collapsed": bool(feature_is_collapsed),
        "feature_within_mean": within_mean,
        "feature_within_q95": within_q95,
        "nearest_center_distance": nearest_center_distance,
        "center_margin": float(nearest_center_distance - within_mean)
        if np.isfinite(nearest_center_distance) and np.isfinite(within_mean)
        else float("nan"),
    }


@torch.no_grad()
def collect_prototypes(model, loader, device, num_classes: int):
    model.eval()
    sums = None
    counts = torch.zeros(num_classes, device=device)
    for batch in tqdm(loader, desc="collect-proto", leave=False):
        images, labels, raw_labels, is_known, _ = batch
        images = images.to(device)
        labels = labels.to(device)
        out = model(images)
        feat = out["features"]
        if sums is None:
            sums = torch.zeros(num_classes, feat.size(1), device=device)
        for c in range(num_classes):
            mask = labels == c
            if mask.any():
                sums[c] += feat[mask].sum(dim=0)
                counts[c] += mask.sum()
    counts = counts.clamp_min(1.0).unsqueeze(1)
    return sums / counts


@torch.no_grad()
def collect_classwise_knn_support(
    model,
    loader,
    device,
    num_classes: int,
    k: int = 5,
    quantile: float = 0.95,
    feature_key: str = "features",
):
    """Build an epoch-specific class-wise known-feature support bank.

    Per-class radii are quantiles of leave-one-out mean-k-neighbor cosine
    distances computed only from labeled known training examples.
    ``feature_key`` can select the shared classification representation or the
    independent rejection representation.  The latter keeps rejection-side
    geometry separate from the classifier geometry.
    """
    if int(k) <= 0:
        raise ValueError("k must be positive")
    if not 0.5 <= float(quantile) < 1.0:
        raise ValueError("quantile must be in [0.5, 1.0)")
    if feature_key not in {"features", "rejection_features"}:
        raise ValueError(
            "feature_key must be 'features' or 'rejection_features'"
        )
    was_training = model.training
    model.eval()
    feature_chunks = [[] for _ in range(int(num_classes))]
    # Building an evaluation-only bank must not perturb the training RNG.
    # Otherwise a paired A/B run changes augmentation and minibatch randomness
    # merely because a support-based weighting source was enabled.
    rng_devices = []
    if device.type == "cuda":
        rng_devices = [
            device.index if device.index is not None else torch.cuda.current_device()
        ]
    try:
        with torch.random.fork_rng(devices=rng_devices):
            for batch in tqdm(loader, desc="known-knn-bank", leave=False):
                images, labels = batch[0].to(device), batch[1].to(device)
                output = model(images)
                if output.get(feature_key) is None:
                    raise ValueError(
                        f"model output does not contain {feature_key}; "
                        "enable an independent rejection representation"
                    )
                features = F.normalize(output[feature_key].float(), dim=-1)
                valid = (labels >= 0) & (labels < int(num_classes))
                for cls in torch.unique(labels[valid]).tolist():
                    mask = labels == int(cls)
                    feature_chunks[int(cls)].append(features[mask].detach())
    finally:
        model.train(was_training)

    banks = []
    radii = torch.zeros(int(num_classes), dtype=torch.float32, device=device)
    counts = torch.zeros(int(num_classes), dtype=torch.long)
    for cls, chunks in enumerate(feature_chunks):
        if not chunks:
            banks.append(torch.empty(0, 0, dtype=torch.float32, device=device))
            continue
        bank = F.normalize(torch.cat(chunks, dim=0), dim=-1)
        banks.append(bank.detach())
        counts[cls] = bank.size(0)
        if bank.size(0) <= 1:
            radii[cls] = 0.0
            continue
        similarities = bank @ bank.T
        similarities.fill_diagonal_(float("-inf"))
        neighbor_count = min(int(k), bank.size(0) - 1)
        distances = 1.0 - similarities.topk(neighbor_count, dim=-1).values.mean(dim=-1)
        radii[cls] = torch.quantile(distances.clamp_min(0.0), float(quantile))
    if not counts.any():
        raise ValueError("Known training loader produced no class features")
    return {
        "features_by_class": banks,
        "radii": radii,
        "counts": counts,
        "k": int(k),
        "quantile": float(quantile),
    }


@torch.no_grad()
def known_anchor_support_mask(
    features: torch.Tensor,
    predicted_labels: torch.Tensor,
    support_bank: dict,
    multiplier: float = 1.0,
    use_prototype: bool = True,
    use_knn: bool = True,
) -> torch.Tensor:
    """Return a conservative known-support mask for pseudo known anchors.

    The bank is built only from labelled known training images.  A candidate
    must lie inside the class-conditional support radius of its target class.
    ``use_prototype`` checks distance to the class centroid, while ``use_knn``
    checks the mean distance to the closest known neighbours.  Requiring both
    is intentionally stricter than a confidence-only pseudo-label rule and is
    designed to reduce unknown samples entering the known-consistency loss.
    """
    features = F.normalize(features.float(), dim=-1)
    labels = predicted_labels.long().reshape(-1)
    if features.size(0) != labels.size(0):
        raise ValueError("features and predicted_labels must have matching lengths")
    if not float(multiplier) > 0.0:
        raise ValueError("support multiplier must be positive")
    result = torch.zeros(labels.size(0), dtype=torch.bool, device=features.device)
    radii = support_bank["radii"].to(features.device).float()
    banks = support_bank["features_by_class"]
    k = max(int(support_bank.get("k", 1)), 1)
    for cls in torch.unique(labels).tolist():
        cls = int(cls)
        if cls < 0 or cls >= len(banks) or banks[cls].numel() == 0:
            continue
        mask = labels == cls
        bank = F.normalize(banks[cls].to(features.device).float(), dim=-1)
        distances = 1.0 - features[mask] @ bank.T
        radius = radii[cls].clamp_min(1e-4) * float(multiplier)
        accepted = torch.ones(mask.sum(), dtype=torch.bool, device=features.device)
        if use_prototype:
            prototype = F.normalize(bank.mean(dim=0, keepdim=True), dim=-1)
            prototype_distance = 1.0 - features[mask] @ prototype.T
            accepted = accepted & (prototype_distance[:, 0] <= radius)
        if use_knn:
            neighbor_count = min(k, bank.size(0))
            knn_distance = (-distances).topk(neighbor_count, dim=-1).values.neg().mean(dim=-1)
            accepted = accepted & (knn_distance <= radius)
        result[mask] = accepted
    return result


def _odin_batch_score(
    model,
    images: torch.Tensor,
    epsilon: float = 0.0,
    temperature: float = 1000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ODIN-style confidence score after temperature scaling and input perturbation."""
    temperature = max(float(temperature), 1e-6)
    images = images.detach().clone().requires_grad_(True)
    logits = model(images, stochastic=False)["logits"] / temperature
    pseudo_labels = logits.argmax(dim=-1)
    loss = F.cross_entropy(logits, pseudo_labels)
    grad = torch.autograd.grad(loss, images, retain_graph=False, create_graph=False)[0]
    perturbed = images - float(epsilon) * grad.sign()
    with torch.no_grad():
        odin_logits = model(perturbed, stochastic=False)["logits"] / temperature
        odin_probs = odin_logits.softmax(dim=-1)
        odin_msp = 1.0 - odin_probs.max(dim=-1).values
    return odin_msp.detach(), odin_logits.detach()


def extract_outputs(
    model,
    loader,
    device,
    mc_samples: int = 8,
    odin_epsilon: float = 0.0,
    odin_temperature: float = 1000.0,
    react_clip_value: float | None = None,
):
    model.eval()
    all_logits = []
    all_probs = []
    all_entropy = []
    all_expected_entropy = []
    all_epistemic = []
    all_aleatoric = []
    all_head_uncertainty = []
    all_feature_norm = []
    all_features = []
    all_prototype_similarity = []
    all_rejection_features = []
    all_rejection_logits = []
    all_projections = []
    all_structure_features = []
    all_odin_msp = []
    all_odin_logits = []
    all_react_energy = []
    all_labels = []
    all_raw = []
    all_known = []
    all_source_indices = []
    for batch in tqdm(loader, desc="extract", leave=False):
        images, labels, raw_labels, is_known, source_index = batch
        images = images.to(device)
        with torch.no_grad():
            mc = model.mc_predict(images, mc_samples=mc_samples)
            out = model(images)
        all_logits.append(mc["mean_logits"].cpu())
        all_probs.append(mc["mean_probs"].cpu())
        all_entropy.append(mc["predictive_entropy"].cpu())
        all_expected_entropy.append(mc["expected_entropy"].cpu())
        all_epistemic.append(mc["epistemic"].cpu())
        all_aleatoric.append(mc["aleatoric"].cpu())
        all_head_uncertainty.append(mc["head_uncertainty"].cpu())
        all_features.append(out["features"].cpu())
        structure_features = out.get("structure_features")
        if structure_features is None:
            structure_features = out["features"]
        all_structure_features.append(structure_features.cpu())
        normalized_features = F.normalize(out["features"].detach(), dim=-1)
        normalized_prototypes = F.normalize(model.classifier.weight.detach(), dim=-1)
        all_prototype_similarity.append(
            (normalized_features @ normalized_prototypes.T).detach().cpu()
        )
        all_rejection_features.append(
            out.get("rejection_features", out["features"]).cpu()
        )
        if out.get("rejection_logits") is not None:
            all_rejection_logits.append(out["rejection_logits"].cpu())
        all_feature_norm.append(out["features"].norm(dim=-1).cpu())
        all_projections.append(out["proj"].cpu())
        if react_clip_value is not None:
            clipped_features = out["features"].clamp(max=float(react_clip_value))
            react_logits = F.linear(
                clipped_features,
                model.classifier.weight,
                model.classifier.bias,
            )
            all_react_energy.append(-torch.logsumexp(react_logits, dim=-1).detach().cpu())
        if odin_epsilon > 0.0:
            odin_msp, odin_logits = _odin_batch_score(
                model,
                images,
                epsilon=odin_epsilon,
                temperature=odin_temperature,
            )
            all_odin_msp.append(odin_msp.cpu())
            all_odin_logits.append(odin_logits.cpu())
        all_labels.append(labels)
        all_raw.append(raw_labels)
        all_known.append(is_known)
        all_source_indices.append(source_index)
    outputs = {
        "logits": torch.cat(all_logits).numpy(),
        "probs": torch.cat(all_probs).numpy(),
        "entropy": torch.cat(all_entropy).numpy(),
        "expected_entropy": torch.cat(all_expected_entropy).numpy(),
        "epistemic": torch.cat(all_epistemic).numpy(),
        "aleatoric": torch.cat(all_aleatoric).numpy(),
        "head_uncertainty": torch.cat(all_head_uncertainty).numpy(),
        "feature_norm": torch.cat(all_feature_norm).numpy(),
        "features": torch.cat(all_features).numpy(),
        "structure_features": torch.cat(all_structure_features).numpy(),
        "prototype_similarity": torch.cat(all_prototype_similarity).numpy(),
        "rejection_features": torch.cat(all_rejection_features).numpy(),
        "projections": torch.cat(all_projections).numpy(),
        "labels": torch.cat(all_labels).numpy(),
        "raw_labels": torch.cat(all_raw).numpy(),
        "is_known": torch.cat(all_known).numpy(),
        "source_index": torch.cat(all_source_indices).numpy(),
    }
    if all_odin_msp:
        outputs["odin_msp"] = torch.cat(all_odin_msp).numpy()
        outputs["odin_logits"] = torch.cat(all_odin_logits).numpy()
    if all_rejection_logits:
        outputs["rejection_logits"] = torch.cat(all_rejection_logits).numpy()
    if all_react_energy:
        outputs["react_energy"] = torch.cat(all_react_energy).numpy()
    return outputs


def build_rejector_features(
    outputs: Dict[str, np.ndarray],
    feature_mode: str = "embedding",
) -> np.ndarray:
    """Construct the representation used by the optional binary rejector."""
    features = np.asarray(outputs["features"], dtype=np.float32)
    features = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-6, None)
    if feature_mode == "embedding":
        return features
    if feature_mode == "rejection_embedding":
        rejection = np.asarray(outputs["rejection_features"], dtype=np.float32)
        return rejection / np.clip(np.linalg.norm(rejection, axis=1, keepdims=True), 1e-6, None)
    rejection_augmented = feature_mode in {
        "rejection_uncertainty_augmented",
        "rejection_support_uncertainty_augmented",
        "rejection_support_augmented",
        "rejection_balanced_support_augmented",
        "rejection_logit_augmented",
        "rejection_support_logit_augmented",
    }
    rejection_balanced = feature_mode == "rejection_balanced_support_augmented"
    rejection_logit_augmented = feature_mode in {
        "rejection_logit_augmented",
        "rejection_support_logit_augmented",
    }
    if feature_mode not in {
        "augmented",
        "support_augmented",
        "predicted_support_augmented",
        "uncertainty_augmented",
        "support_uncertainty_augmented",
        "rejection_uncertainty_augmented",
        "rejection_support_uncertainty_augmented",
        "rejection_support_augmented",
        "rejection_balanced_support_augmented",
        "rejection_logit_augmented",
        "rejection_support_logit_augmented",
        "prototype_augmented",
        "prototype_support_augmented",
    }:
        raise ValueError(f"Unsupported rejector feature mode: {feature_mode}")
    logits = np.asarray(outputs["logits"], dtype=np.float32)
    probs = np.asarray(outputs["probs"], dtype=np.float32)
    entropy = np.asarray(outputs["entropy"], dtype=np.float32).reshape(-1, 1)
    max_prob = probs.max(axis=1, keepdims=True)
    sorted_probs = np.sort(probs, axis=1)
    margin = (sorted_probs[:, -1] - sorted_probs[:, -2]).reshape(-1, 1)
    uncertainty = np.asarray(outputs["head_uncertainty"], dtype=np.float32).reshape(-1, 1)
    # The raw class-logit block has one coordinate per known class.  In a
    # concatenated rejector representation it can dominate the learned
    # rejection embedding simply because it has many coordinates and a
    # different scale.  The balanced diagnostic normalizes this block per
    # sample before the downstream StandardScaler, so the comparison tests
    # representation geometry rather than feature-count/scale effects.
    logit_block = logits
    if rejection_balanced:
        logit_block = logits / np.clip(
            np.linalg.norm(logits, axis=1, keepdims=True), 1e-6, None
        )
    summary = np.concatenate([logit_block, entropy, max_prob, margin, uncertainty], axis=1)
    if rejection_logit_augmented:
        if "rejection_logits" not in outputs:
            raise ValueError(
                "rejection_logit_augmented requires rejection_logits in extracted outputs"
            )
        rejection_logits = np.asarray(outputs["rejection_logits"], dtype=np.float32)
        shifted_rejection_logits = rejection_logits - rejection_logits.max(
            axis=1, keepdims=True
        )
        rejection_exp = np.exp(shifted_rejection_logits)
        rejection_probs = rejection_exp / np.clip(
            rejection_exp.sum(axis=1, keepdims=True), 1e-8, None
        )
        rejection_entropy = -np.sum(
            rejection_probs * np.log(np.clip(rejection_probs, 1e-8, None)), axis=1, keepdims=True
        )
        rejection_max_prob = rejection_probs.max(axis=1, keepdims=True)
        rejection_sorted_probs = np.sort(rejection_probs, axis=1)
        rejection_margin = (
            rejection_sorted_probs[:, -1] - rejection_sorted_probs[:, -2]
        ).reshape(-1, 1)
        summary = np.concatenate(
            [summary, rejection_logits, rejection_entropy, rejection_max_prob, rejection_margin],
            axis=1,
        )
    if feature_mode in {"prototype_augmented", "prototype_support_augmented"}:
        if "prototype_similarity" not in outputs:
            raise ValueError(
                "prototype_augmented requires prototype_similarity in extracted outputs"
            )
        prototype_similarity = np.asarray(
            outputs["prototype_similarity"], dtype=np.float32
        )
        if prototype_similarity.ndim != 2 or prototype_similarity.shape[0] != len(features):
            raise ValueError("prototype_similarity must be a 2-D array aligned with features")
        summary = np.concatenate([summary, prototype_similarity], axis=1)
    if feature_mode in {
        "uncertainty_augmented",
        "support_uncertainty_augmented",
        "rejection_uncertainty_augmented",
        "rejection_support_uncertainty_augmented",
    }:
        # MC-dropout signals are intentionally kept separate from the learned
        # uncertainty head.  The former estimates epistemic uncertainty while
        # the latter is an auxiliary aleatoric/confidence signal.  Using both
        # lets the rejector test the uncertainty decomposition directly.
        epistemic = np.asarray(outputs.get("epistemic", np.zeros(len(features))), dtype=np.float32).reshape(-1, 1)
        expected_entropy = np.asarray(
            outputs.get("expected_entropy", entropy[:, 0]), dtype=np.float32
        ).reshape(-1, 1)
        aleatoric = np.asarray(
            outputs.get("aleatoric", uncertainty[:, 0]), dtype=np.float32
        ).reshape(-1, 1)
        summary = np.concatenate(
            [summary, epistemic, expected_entropy, aleatoric], axis=1
        )
    if feature_mode in {
        "support_augmented",
        "predicted_support_augmented",
        "support_uncertainty_augmented",
        "rejection_support_uncertainty_augmented",
        "rejection_support_augmented",
        "rejection_balanced_support_augmented",
        "rejection_support_logit_augmented",
        "prototype_support_augmented",
    }:
        if "known_support_score" not in outputs:
            raise ValueError("support_augmented requires known_support_score")
        support_score = np.asarray(outputs["known_support_score"], dtype=np.float32).reshape(-1, 1)
        summary = np.concatenate([summary, support_score], axis=1)
        if feature_mode == "predicted_support_augmented":
            if "predicted_support_score" not in outputs:
                raise ValueError("predicted_support_augmented requires predicted_support_score")
            predicted_support_score = np.asarray(
                outputs["predicted_support_score"], dtype=np.float32
            ).reshape(-1, 1)
            summary = np.concatenate([summary, predicted_support_score], axis=1)
    base_features = features
    if rejection_augmented:
        rejection = np.asarray(outputs["rejection_features"], dtype=np.float32)
        if rejection.ndim != 2 or rejection.shape[0] != len(features):
            raise ValueError("rejection_features must be a 2-D array aligned with features")
        base_features = rejection / np.clip(
            np.linalg.norm(rejection, axis=1, keepdims=True), 1e-6, None
        )
    return np.concatenate([base_features, summary], axis=1)


def rejection_feature_input_keys(feature_mode: str = "embedding") -> tuple[str, ...]:
    """Return the model-output arrays required to rebuild rejector features.

    The returned keys deliberately exclude derived support scores.  A support
    model is persisted separately and ``attach_known_support_score`` rebuilds
    those scores from the frozen feature representation and boundary.
    """
    mode = str(feature_mode)
    supported = {
        "embedding",
        "rejection_embedding",
        "augmented",
        "support_augmented",
        "predicted_support_augmented",
        "uncertainty_augmented",
        "support_uncertainty_augmented",
        "rejection_uncertainty_augmented",
        "rejection_support_uncertainty_augmented",
        "rejection_support_augmented",
        "rejection_balanced_support_augmented",
        "rejection_logit_augmented",
        "rejection_support_logit_augmented",
        "prototype_augmented",
        "prototype_support_augmented",
    }
    if mode not in supported:
        raise ValueError(f"Unsupported rejector feature mode: {mode}")

    keys = ["features"]
    if mode == "rejection_embedding" or mode.startswith("rejection_"):
        keys.append("rejection_features")
    if mode != "embedding" and mode != "rejection_embedding":
        keys.extend(["logits", "probs", "entropy", "head_uncertainty"])
    if mode in {
        "uncertainty_augmented",
        "support_uncertainty_augmented",
        "rejection_uncertainty_augmented",
        "rejection_support_uncertainty_augmented",
    }:
        keys.extend(["epistemic", "expected_entropy", "aleatoric"])
    if mode in {"rejection_logit_augmented", "rejection_support_logit_augmented"}:
        keys.append("rejection_logits")
    if mode in {"prototype_augmented", "prototype_support_augmented"}:
        keys.append("prototype_similarity")
    return tuple(dict.fromkeys(keys))


def fit_feature_rejector(
    known_outputs: Dict[str, np.ndarray],
    unknown_outputs: Dict[str, np.ndarray],
    max_samples: int | None = None,
    seed: int = 42,
    feature_mode: str = "embedding",
    model_type: str = "logistic",
):
    """Fit a frozen-feature known/unknown rejector for controlled ablations."""
    known_features = build_rejector_features(known_outputs, feature_mode=feature_mode)
    unknown_features = build_rejector_features(unknown_outputs, feature_mode=feature_mode)
    if known_features.ndim != 2 or unknown_features.ndim != 2:
        raise ValueError("rejector features must be 2-D")
    if known_features.shape[1] != unknown_features.shape[1]:
        raise ValueError("known and unknown rejector features must have matching dimensions")
    rng = np.random.default_rng(int(seed))

    def sample_rows(values):
        if max_samples is None or len(values) <= max_samples:
            return values
        return values[rng.choice(len(values), size=max_samples, replace=False)]

    known_features = sample_rows(known_features)
    unknown_features = sample_rows(unknown_features)
    features = np.concatenate([known_features, unknown_features], axis=0)
    labels = np.concatenate(
        [np.zeros(len(known_features), dtype=np.int64), np.ones(len(unknown_features), dtype=np.int64)]
    )
    if model_type not in {"logistic", "mlp"}:
        raise ValueError(f"Unsupported rejector model type: {model_type}")
    if model_type == "mlp":
        rejector = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                alpha=1e-4,
                batch_size=128,
                learning_rate_init=1e-3,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=int(seed),
            ),
        )
    elif feature_mode in {
        "augmented",
        "support_augmented",
        "predicted_support_augmented",
        "uncertainty_augmented",
        "support_uncertainty_augmented",
        "rejection_uncertainty_augmented",
        "rejection_support_uncertainty_augmented",
        "rejection_support_augmented",
        "rejection_balanced_support_augmented",
        "rejection_logit_augmented",
        "rejection_support_logit_augmented",
    }:
        rejector = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                solver="lbfgs",
                random_state=int(seed),
            ),
        )
    else:
        rejector = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=int(seed),
        )
    rejector.fit(features, labels)
    return rejector


class ClassHoldoutRejectorEnsemble:
    """Aggregate rejectors trained on known-class holdout surrogate tasks.

    Each fold treats one labeled known class as a temporary surrogate unknown
    and all remaining known classes as known.  No discovery-pool samples are
    used for fitting.  The fixed mean over fold scores makes the training
    protocol deterministic and avoids selecting a fold with test information.
    """

    def __init__(self, rejectors, holdout_classes, feature_mode="embedding"):
        self.rejectors_ = tuple(rejectors)
        self.holdout_classes_ = np.asarray(holdout_classes, dtype=np.int64)
        self.classes_ = self.holdout_classes_.copy()
        self.feature_mode_ = str(feature_mode)
        self.aggregation_ = "mean"

    def decision_function(self, values):
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2:
            raise ValueError("rejector features must be a 2-D array")
        if not self.rejectors_:
            raise ValueError("class-holdout ensemble has no fitted rejectors")
        fold_scores = []
        for rejector in self.rejectors_:
            if hasattr(rejector, "decision_function"):
                score = rejector.decision_function(values)
            else:
                probability = rejector.predict_proba(values)[:, 1]
                probability = np.clip(probability, 1e-6, 1.0 - 1e-6)
                score = np.log(probability) - np.log1p(-probability)
            fold_scores.append(np.asarray(score, dtype=np.float64).reshape(-1))
        return np.mean(np.stack(fold_scores, axis=0), axis=0)

    def predict_proba(self, values):
        score = self.decision_function(values)
        probability = 1.0 / (1.0 + np.exp(-np.clip(score, -40.0, 40.0)))
        return np.stack([1.0 - probability, probability], axis=1)

    def score_outputs(self, outputs, feature_mode=None):
        requested_mode = self.feature_mode_ if feature_mode is None else str(feature_mode)
        if requested_mode != self.feature_mode_:
            raise ValueError(
                "class-holdout rejector was fitted with "
                f"feature_mode={self.feature_mode_!r}, got {requested_mode!r}"
            )
        features = build_rejector_features(outputs, feature_mode=self.feature_mode_)
        return self.decision_function(features)


def fit_class_holdout_rejector_ensemble(
    known_outputs: Dict[str, np.ndarray],
    max_samples: int | None = None,
    seed: int = 42,
    feature_mode: str = "embedding",
    model_type: str = "logistic",
    max_classes: int = 0,
):
    """Fit a known-only ensemble using leave-one-class-out surrogate unknowns.

    This creates a supervised proxy for the missing hard-unknown boundary:
    one known class is held out as the positive (unknown) side in each fold,
    while the remaining known classes form the known side.  Discovery and test
    samples are intentionally absent from this function's inputs.
    """
    if feature_mode != "embedding":
        raise ValueError(
            "class-holdout rejector currently supports feature_mode='embedding' only"
        )
    if model_type != "logistic":
        raise ValueError(
            "class-holdout rejector currently supports model_type='logistic' only"
        )
    if "features" not in known_outputs or "labels" not in known_outputs:
        raise ValueError("class-holdout fitting requires known features and labels")
    features = np.asarray(known_outputs["features"], dtype=np.float32)
    labels = np.asarray(known_outputs["labels"], dtype=np.int64).reshape(-1)
    if features.ndim != 2 or len(features) == 0:
        raise ValueError("known outputs must contain a non-empty 2-D feature array")
    if labels.shape != (len(features),) or np.any(labels < 0):
        raise ValueError("class-holdout fitting requires one valid known label per feature")
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("class-holdout rejector requires at least two known classes")
    if max_classes < 0:
        raise ValueError("max_classes must be non-negative")
    if max_classes:
        if max_classes < 2:
            raise ValueError("max_classes must be at least two when specified")
        classes = classes[: int(max_classes)]

    fold_rejectors = []
    for fold_index, holdout_class in enumerate(classes):
        unknown_mask = labels == holdout_class
        known_mask = ~unknown_mask
        fold_known = {
            "features": features[known_mask],
            "labels": labels[known_mask],
        }
        fold_unknown = {"features": features[unknown_mask]}
        if len(fold_known["features"]) == 0 or len(fold_unknown["features"]) == 0:
            raise ValueError(f"empty class-holdout fold for class {int(holdout_class)}")
        fold_rejectors.append(
            fit_feature_rejector(
                fold_known,
                fold_unknown,
                max_samples=max_samples,
                seed=int(seed) + fold_index,
                feature_mode=feature_mode,
                model_type=model_type,
            )
        )
    return ClassHoldoutRejectorEnsemble(
        fold_rejectors,
        classes,
        feature_mode=feature_mode,
    )


def fit_virtual_outlier_rejector(
    known_outputs: Dict[str, np.ndarray],
    max_samples: int = 5000,
    seed: int = 42,
):
    """Fit a known-only rejector with class-boundary virtual outliers.

    This is a feature-space auxiliary experiment inspired by virtual-outlier
    methods such as VOS/NPOS. It does not use unknown labels or an unknown
    discovery pool. Pairs of different known classes are mixed on the unit
    sphere to create hard negatives near the known decision boundaries.
    """
    features = np.asarray(known_outputs["features"], dtype=np.float32)
    labels = np.asarray(known_outputs.get("labels"), dtype=np.int64)
    if features.ndim != 2 or len(features) == 0:
        raise ValueError("known outputs must contain a non-empty 2-D feature array")
    if labels.shape != (len(features),):
        raise ValueError("known outputs labels must match the feature count")
    if np.any(labels < 0):
        raise ValueError("virtual outlier synthesis requires known class labels")

    rng = np.random.default_rng(int(seed))
    normalized = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-6, None)
    groups = [np.flatnonzero(labels == cls) for cls in np.unique(labels)]
    groups = [group for group in groups if len(group) > 0]
    if len(groups) < 2:
        raise ValueError("virtual outlier synthesis requires at least two known classes")
    count = min(int(max_samples), len(normalized))
    left = np.empty(count, dtype=np.int64)
    right = np.empty(count, dtype=np.int64)
    for index in range(count):
        first_group, second_group = rng.choice(len(groups), size=2, replace=False)
        left[index] = rng.choice(groups[first_group])
        right[index] = rng.choice(groups[second_group])

    first = normalized[left]
    second = normalized[right]
    midpoint = first + second
    midpoint /= np.clip(np.linalg.norm(midpoint, axis=1, keepdims=True), 1e-6, None)
    extrapolated = 1.5 * first - 0.5 * second
    extrapolated /= np.clip(np.linalg.norm(extrapolated, axis=1, keepdims=True), 1e-6, None)
    virtual = np.concatenate([midpoint, extrapolated], axis=0).astype(np.float32)
    known = normalized.astype(np.float32)
    train_features = np.concatenate([known, virtual], axis=0)
    train_labels = np.concatenate(
        [np.zeros(len(known), dtype=np.int64), np.ones(len(virtual), dtype=np.int64)]
    )
    rejector = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=int(seed),
        ),
    )
    rejector.fit(train_features, train_labels)
    return rejector


def fit_known_support_rejector(
    known_outputs: Dict[str, np.ndarray],
    quantile: float = 0.95,
):
    """Fit a known-only class-conditional support boundary."""
    features = np.asarray(known_outputs["features"], dtype=np.float32)
    labels = np.asarray(known_outputs.get("labels"), dtype=np.int64)
    if features.ndim != 2 or len(features) == 0:
        raise ValueError("known outputs must contain a non-empty 2-D feature array")
    if labels.shape != (len(features),) or np.any(labels < 0):
        raise ValueError("known support fitting requires one valid label per feature")
    quantile = float(quantile)
    if not 0.5 <= quantile < 1.0:
        raise ValueError("support quantile must be in [0.5, 1.0)")

    normalized = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-6, None)
    classes = np.unique(labels)
    centers = []
    radii = []
    all_distances = []
    for cls in classes:
        class_features = normalized[labels == cls]
        center = class_features.mean(axis=0)
        center /= np.clip(np.linalg.norm(center), 1e-6, None)
        distances = 1.0 - class_features @ center
        centers.append(center)
        radii.append(float(np.quantile(distances, quantile)))
        all_distances.append(distances)
    fallback = float(np.quantile(np.concatenate(all_distances), quantile))
    radii = np.maximum(np.asarray(radii, dtype=np.float32), max(fallback * 0.25, 1e-3))
    return {
        "classes": np.asarray(classes, dtype=np.int64),
        "centers": np.asarray(centers, dtype=np.float32),
        "radii": radii,
        "quantile": quantile,
    }


def attach_known_support_score(
    outputs: Dict[str, np.ndarray], support_model: Dict[str, np.ndarray]
) -> None:
    """Attach a higher-is-more-unknown class-conditional support score."""
    features = np.asarray(outputs["features"], dtype=np.float32)
    features = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-6, None)
    centers = np.asarray(support_model["centers"], dtype=np.float32)
    centers = centers / np.clip(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6, None)
    radii = np.asarray(support_model["radii"], dtype=np.float32)
    distances = 1.0 - features @ centers.T
    normalized_distances = distances / np.clip(radii[None, :], 1e-6, None)
    outputs["known_support_score"] = normalized_distances.min(axis=1).astype(np.float64)
    if "logits" in outputs:
        logits = np.asarray(outputs["logits"], dtype=np.float32)
        if logits.ndim != 2 or logits.shape[1] != len(centers):
            raise ValueError("support centers must align with classifier logits")
        predicted_class = logits.argmax(axis=1)
        outputs["predicted_support_score"] = normalized_distances[
            np.arange(len(normalized_distances)), predicted_class
        ].astype(np.float64)


def fit_known_conformal_support_rejector(
    known_outputs: Dict[str, np.ndarray],
    calibration_outputs: Dict[str, np.ndarray],
    quantile: float = 0.95,
):
    """Fit a class-conditional empirical tail model on known validation data."""
    support_model = fit_known_support_rejector(known_outputs, quantile=quantile)
    calibration_features = np.asarray(calibration_outputs["features"], dtype=np.float32)
    calibration_features = calibration_features / np.clip(
        np.linalg.norm(calibration_features, axis=1, keepdims=True), 1e-6, None
    )
    centers = np.asarray(support_model["centers"], dtype=np.float32)
    centers = centers / np.clip(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6, None)
    radii = np.asarray(support_model["radii"], dtype=np.float32)
    distances = 1.0 - calibration_features @ centers.T
    normalized_distances = distances / np.clip(radii[None, :], 1e-6, None)
    nearest_class = normalized_distances.argmin(axis=1)
    calibration_scores = normalized_distances[
        np.arange(len(normalized_distances)), nearest_class
    ]
    pooled = np.sort(calibration_scores.astype(np.float64))
    if len(pooled) == 0:
        raise ValueError("conformal support calibration requires non-empty known validation data")
    per_class = {}
    for class_index in range(len(centers)):
        values = calibration_scores[nearest_class == class_index]
        if len(values):
            per_class[class_index] = np.sort(values.astype(np.float64))
    return {
        **support_model,
        "calibration_scores": per_class,
        "pooled_calibration_scores": pooled,
    }


def attach_known_conformal_support_score(
    outputs: Dict[str, np.ndarray], conformal_model: Dict[str, np.ndarray]
) -> None:
    """Attach an empirical class-conditional conformal unknown score."""
    features = np.asarray(outputs["features"], dtype=np.float32)
    features = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-6, None)
    centers = np.asarray(conformal_model["centers"], dtype=np.float32)
    centers = centers / np.clip(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6, None)
    radii = np.asarray(conformal_model["radii"], dtype=np.float32)
    distances = 1.0 - features @ centers.T
    normalized_distances = distances / np.clip(radii[None, :], 1e-6, None)
    nearest_class = normalized_distances.argmin(axis=1)
    nonconformity = normalized_distances[
        np.arange(len(normalized_distances)), nearest_class
    ]
    pooled = np.asarray(conformal_model["pooled_calibration_scores"], dtype=np.float64)
    per_class = conformal_model["calibration_scores"]
    p_values = np.empty(len(nonconformity), dtype=np.float64)
    for index, (class_index, score) in enumerate(zip(nearest_class, nonconformity)):
        calibration = np.asarray(per_class.get(int(class_index), pooled), dtype=np.float64)
        p_values[index] = (1.0 + np.count_nonzero(calibration >= float(score))) / (len(calibration) + 1.0)
    outputs["known_conformal_score"] = (-np.log(np.clip(p_values, 1e-12, 1.0))).astype(np.float64)


def fit_pu_feature_rejector(
    known_outputs: Dict[str, np.ndarray],
    unlabeled_outputs: Dict[str, np.ndarray],
    max_samples: int | None = None,
    iterations: int = 4,
    seed: int = 42,
    feature_mode: str = "embedding",
):
    """Fit a soft positive-unlabeled feature rejector.

    Known features are the reliable in-distribution class. The discovery pool
    is treated as unlabeled: it contributes to the unknown class only through
    a continuously updated probability weight, rather than a hard unknown
    label. This reduces the damage caused by known samples contaminating a
    mixed discovery pool.
    """
    known_features = build_rejector_features(known_outputs, feature_mode=feature_mode)
    unlabeled_features = build_rejector_features(unlabeled_outputs, feature_mode=feature_mode)
    if known_features.ndim != 2 or unlabeled_features.ndim != 2:
        raise ValueError("rejector features must be 2-D")
    if known_features.shape[1] != unlabeled_features.shape[1]:
        raise ValueError("known and unlabeled rejector features must have matching dimensions")
    rng = np.random.default_rng(int(seed))

    def sample_rows(values):
        if max_samples is None or len(values) <= max_samples:
            return values
        return values[rng.choice(len(values), size=max_samples, replace=False)]

    known_features = sample_rows(known_features)
    unlabeled_features = sample_rows(unlabeled_features)
    known_features = known_features / np.clip(
        np.linalg.norm(known_features, axis=1, keepdims=True), 1e-6, None
    )
    unlabeled_features = unlabeled_features / np.clip(
        np.linalg.norm(unlabeled_features, axis=1, keepdims=True), 1e-6, None
    )
    features = np.concatenate([known_features, unlabeled_features], axis=0)
    labels = np.concatenate(
        [np.zeros(len(known_features), dtype=np.int64), np.ones(len(unlabeled_features), dtype=np.int64)]
    )
    unlabeled_weight = np.ones(len(unlabeled_features), dtype=np.float64)
    rejector = None
    for _ in range(max(1, int(iterations))):
        sample_weight = np.concatenate(
            [np.ones(len(known_features), dtype=np.float64), unlabeled_weight]
        )
        if feature_mode in {
            "augmented",
            "support_augmented",
            "predicted_support_augmented",
            "uncertainty_augmented",
            "support_uncertainty_augmented",
            "rejection_uncertainty_augmented",
            "rejection_support_uncertainty_augmented",
            "rejection_support_augmented",
            "rejection_balanced_support_augmented",
            "rejection_logit_augmented",
            "rejection_support_logit_augmented",
        }:
            rejector = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=int(seed),
                ),
            )
        else:
            rejector = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                solver="lbfgs",
                random_state=int(seed),
            )
        rejector.fit(features, labels, sample_weight=sample_weight)
        probabilities = rejector.predict_proba(unlabeled_features)[:, 1]
        # Keep a small floor so the model does not discard an entire region of
        # the unlabeled pool after one unstable iteration.
        updated = np.clip(probabilities, 0.05, 1.0)
        unlabeled_weight = 0.5 * unlabeled_weight + 0.5 * updated
    return rejector


class NnPUFeatureRejector:
    """Linear unknown-score model fitted with a non-negative PU risk.

    The positive distribution is the known training set.  The discovery pool
    remains unlabeled and is treated as a mixture of known and unknown data;
    ``known_prior`` is the estimated known fraction in that mixture.  This is
    a controlled mixed-pool baseline, not a claim that the deployment prior is
    known exactly.
    """

    def __init__(self, mean, scale, weight, bias):
        self.mean_ = np.asarray(mean, dtype=np.float32)
        self.scale_ = np.asarray(scale, dtype=np.float32)
        self.weight_ = np.asarray(weight, dtype=np.float32)
        self.bias_ = float(bias)

    def _transform(self, values):
        values = np.asarray(values, dtype=np.float32)
        return (values - self.mean_) / self.scale_

    def decision_function(self, values):
        transformed = self._transform(values)
        return transformed @ self.weight_ + self.bias_

    def predict_proba(self, values):
        scores = self.decision_function(values)
        probability = 1.0 / (1.0 + np.exp(-np.clip(scores, -40.0, 40.0)))
        return np.stack([1.0 - probability, probability], axis=1)


class NnPUMlpFeatureRejector:
    """Small nonlinear nnPU rejector with the same fitted feature scaling."""

    def __init__(self, mean, scale, network):
        self.mean_ = np.asarray(mean, dtype=np.float32)
        self.scale_ = np.asarray(scale, dtype=np.float32)
        self.network_ = network.eval()

    def decision_function(self, values):
        values = np.asarray(values, dtype=np.float32)
        transformed = (values - self.mean_) / self.scale_
        with torch.no_grad():
            scores = self.network_(torch.from_numpy(transformed)).reshape(-1)
        return scores.cpu().numpy()

    def predict_proba(self, values):
        scores = self.decision_function(values)
        probability = 1.0 / (1.0 + np.exp(-np.clip(scores, -40.0, 40.0)))
        return np.stack([1.0 - probability, probability], axis=1)


def nnpu_binary_risk(
    known_logits: torch.Tensor,
    unlabeled_logits: torch.Tensor,
    known_prior: float,
    risk_mode: str = "nu_corrected",
    unlabeled_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the binary known-negative / unknown-positive nnPU risk.

    ``known_prior`` is the known fraction in the unlabeled pool.  In the
    corrected mode the positive-class risk is
    ``E_U[l(unknown)] - pi_K E_K[l(unknown)]``.  Keeping this algebra in a
    small public helper makes the PU convention directly testable and avoids
    silently swapping the two known-sample terms in the training loop.
    """
    prior = float(known_prior)
    if not 0.0 < prior < 1.0:
        raise ValueError("known_prior must be in (0, 1) for nnPU")
    if risk_mode not in {"legacy", "nu_corrected"}:
        raise ValueError("risk_mode must be 'legacy' or 'nu_corrected'")
    known_zero = torch.zeros_like(known_logits)
    known_one = torch.ones_like(known_logits)
    unlabeled_one = torch.ones_like(unlabeled_logits)
    # The score is higher for unknown samples, so known examples are reliable
    # negatives (target 0) and the mixed pool is the unlabeled positive pool.
    known_negative_loss = F.binary_cross_entropy_with_logits(
        known_logits, known_zero
    )
    known_positive_loss = F.binary_cross_entropy_with_logits(
        known_logits, known_one
    )
    unlabeled_loss = F.binary_cross_entropy_with_logits(
        unlabeled_logits, unlabeled_one, reduction="none"
    )
    if unlabeled_weight is None:
        unlabeled_positive_loss = unlabeled_loss.mean()
    else:
        weight = unlabeled_weight.reshape(-1).to(unlabeled_loss).clamp_min(0.0)
        if weight.numel() != unlabeled_loss.numel():
            raise ValueError("unlabeled_weight must match unlabeled_logits")
        denominator = weight.sum()
        if denominator <= 0:
            unlabeled_positive_loss = unlabeled_loss.sum() * 0.0
        else:
            # Normalize by the sum of weights so a weighted arm is compared
            # at the same empirical-risk scale as the unweighted baseline.
            unlabeled_positive_loss = (unlabeled_loss * weight).sum() / denominator
    if risk_mode == "legacy":
        positive_risk = (
            unlabeled_positive_loss - prior * known_positive_loss
        ) / max(1.0 - prior, 1e-6)
        return prior * known_negative_loss + torch.relu(positive_risk)
    # Standard non-negative PU decomposition.  The positive-risk correction
    # subtracts the positive-label loss on known samples; the supervised term
    # remains the negative-label loss on known samples.
    positive_risk = unlabeled_positive_loss - prior * known_positive_loss
    return prior * known_negative_loss + torch.relu(positive_risk)


def fit_nnpu_feature_rejector(
    known_outputs: Dict[str, np.ndarray],
    unlabeled_outputs: Dict[str, np.ndarray],
    known_prior: float = 0.2,
    max_samples: int | None = None,
    iterations: int = 300,
    lr: float = 0.05,
    weight_decay: float = 1e-4,
    seed: int = 42,
    feature_mode: str = "embedding",
    risk_mode: str = "legacy",
    model_type: str = "linear",
    stratified_known: bool = False,
    score_margin_weight: float = 0.0,
    score_margin: float = 0.5,
    unlabeled_sample_weight: np.ndarray | None = None,
):
    """Fit a mixed-pool rejector with a non-negative NU/PU-style risk.

    ``legacy`` preserves the historical implementation. ``nu_corrected``
    uses the standard non-negative PU decomposition for reliable known
    negatives and an unknown-positive score. The corrected mode removes the
    historical ``1 - known_prior`` rescaling while keeping the class terms in
    their mathematically correct roles.
    """
    prior = float(known_prior)
    if not 0.0 < prior < 1.0:
        raise ValueError("known_prior must be in (0, 1) for nnPU")
    if risk_mode not in {"legacy", "nu_corrected"}:
        raise ValueError("risk_mode must be 'legacy' or 'nu_corrected'")
    if model_type not in {"linear", "mlp"}:
        raise ValueError("model_type must be 'linear' or 'mlp'")
    if float(score_margin_weight) < 0.0:
        raise ValueError("score_margin_weight must be non-negative")
    if float(score_margin) < 0.0:
        raise ValueError("score_margin must be non-negative")
    known = build_rejector_features(known_outputs, feature_mode=feature_mode)
    unlabeled = build_rejector_features(unlabeled_outputs, feature_mode=feature_mode)
    if known.ndim != 2 or unlabeled.ndim != 2 or known.shape[1] != unlabeled.shape[1]:
        raise ValueError("known and unlabeled rejector features must be matching 2-D arrays")
    if len(known) == 0 or len(unlabeled) == 0:
        raise ValueError("nnPU requires non-empty known and unlabeled features")
    rng = np.random.default_rng(int(seed))
    if unlabeled_sample_weight is None:
        unlabeled_weight = np.ones(len(unlabeled), dtype=np.float32)
    else:
        unlabeled_weight = np.asarray(unlabeled_sample_weight, dtype=np.float32)
        if unlabeled_weight.shape != (len(unlabeled),):
            raise ValueError("unlabeled_sample_weight must align with unlabeled outputs")
        if not np.isfinite(unlabeled_weight).all() or (unlabeled_weight < 0).any():
            raise ValueError("unlabeled_sample_weight must be finite and non-negative")
        if float(unlabeled_weight.sum()) <= 0.0:
            raise ValueError("unlabeled_sample_weight must have positive total weight")

    def sample_rows(values, weights=None):
        if max_samples is None or len(values) <= max_samples:
            return values, weights
        indices = rng.choice(len(values), size=max_samples, replace=False)
        return values[indices], None if weights is None else weights[indices]

    if stratified_known and max_samples is not None and len(known) > max_samples:
        labels = np.asarray(known_outputs.get("labels"), dtype=np.int64)
        if labels.shape != (len(known),):
            raise ValueError("stratified known rejector sampling requires aligned known labels")
        classes = np.unique(labels)
        base_count, remainder = divmod(int(max_samples), len(classes))
        selected = []
        for class_position, class_index in enumerate(classes):
            class_rows = np.flatnonzero(labels == class_index)
            count = base_count + (1 if class_position < remainder else 0)
            count = min(count, len(class_rows))
            selected.append(
                rng.choice(class_rows, size=count, replace=False)
            )
        known = known[np.concatenate(selected)]
    else:
        known, _ = sample_rows(known)
    unlabeled, unlabeled_weight = sample_rows(unlabeled, unlabeled_weight)
    known = known.astype(np.float32, copy=False)
    unlabeled = unlabeled.astype(np.float32, copy=False)
    unlabeled_weight = unlabeled_weight.astype(np.float32, copy=False)
    positive_mean = float(unlabeled_weight.mean())
    if not np.isfinite(positive_mean) or positive_mean <= 0.0:
        raise ValueError("unlabeled_sample_weight must have a positive finite mean")
    unlabeled_weight = unlabeled_weight / positive_mean
    combined = np.concatenate([known, unlabeled], axis=0)
    mean = combined.mean(axis=0)
    scale = combined.std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    known = (known - mean) / scale
    unlabeled = (unlabeled - mean) / scale

    torch.manual_seed(int(seed))
    known_tensor = torch.from_numpy(known)
    unlabeled_tensor = torch.from_numpy(unlabeled)
    unlabeled_weight_tensor = torch.from_numpy(unlabeled_weight)
    if model_type == "linear":
        weight = torch.zeros(known.shape[1], requires_grad=True)
        bias = torch.zeros((), requires_grad=True)

        def predict(values):
            return values @ weight + bias

        parameters = [weight, bias]
        network = None
    else:
        network = torch.nn.Sequential(
            torch.nn.Linear(known.shape[1], 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )
        network.train()

        def predict(values):
            return network(values).reshape(-1)

        parameters = list(network.parameters())
    optimizer = torch.optim.Adam(
        parameters, lr=float(lr), weight_decay=float(weight_decay)
    )
    for _ in range(max(1, int(iterations))):
        known_logits = predict(known_tensor)
        unlabeled_logits = predict(unlabeled_tensor)
        loss = nnpu_binary_risk(
            known_logits,
            unlabeled_logits,
            prior,
            risk_mode=risk_mode,
            unlabeled_weight=unlabeled_weight_tensor,
        )
        if float(score_margin_weight) > 0.0:
            mean_score_gap = unlabeled_logits.mean() - known_logits.mean()
            loss = loss + float(score_margin_weight) * torch.relu(
                float(score_margin) - mean_score_gap
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if model_type == "mlp":
        return NnPUMlpFeatureRejector(mean, scale, network.cpu())
    return NnPUFeatureRejector(
        mean, scale, weight.detach().cpu().numpy(), bias.detach().cpu().item()
    )


def attach_feature_rejector_score(
    outputs: Dict[str, np.ndarray], rejector, feature_mode: str = "embedding"
) -> None:
    """Attach a higher-is-more-unknown decision score to extracted outputs."""
    if hasattr(rejector, "score_outputs"):
        score = rejector.score_outputs(outputs, feature_mode=feature_mode)
        outputs["feature_rejector_score"] = np.asarray(score).astype(np.float64)
        return
    features = build_rejector_features(outputs, feature_mode=feature_mode)
    if hasattr(rejector, "decision_function"):
        score = rejector.decision_function(features)
    else:
        probability = rejector.predict_proba(features)[:, 1]
        probability = np.clip(probability, 1e-6, 1.0 - 1e-6)
        score = np.log(probability) - np.log1p(-probability)
    outputs["feature_rejector_score"] = np.asarray(score).astype(np.float64)


@torch.no_grad()
def collect_activation_clip_value(model, loader, device, percentile: float) -> float:
    """Estimate a ReAct activation cap from known training features only."""
    values = []
    for batch in tqdm(loader, desc="react-stats", leave=False):
        images = batch[0].to(device)
        features = model(images)["features"].detach().flatten().cpu()
        values.append(features)
    if not values:
        return float("inf")
    joined = torch.cat(values).numpy()
    return float(np.percentile(joined, float(np.clip(percentile, 0.0, 100.0))))


@torch.no_grad()
def collect_knn_feature_bank(
    model,
    loader,
    device,
    max_samples: int = 0,
    seed: int = 0,
    feature_key: str = "features",
    support_k: int = 10,
    support_quantile: float = 0.95,
):
    """Collect normalized known-training vectors for KNN-OOD."""
    model.eval()
    bank = []
    bank_labels = []
    for batch in tqdm(loader, desc="knn-bank", leave=False):
        images, labels, *_ = batch
        known = labels >= 0
        if not torch.any(known):
            continue
        images = images[known].to(device)
        if feature_key not in {"features", "proj", "rejection_features"}:
            raise ValueError(
                "KNN feature_key must be 'features', 'rejection_features', or 'proj'."
            )
        bank.append(F.normalize(model(images)[feature_key], dim=-1).cpu())
        bank_labels.append(labels[known].detach().cpu().long())
    if not bank:
        raise ValueError("KNN-OOD requires at least one known training feature.")
    bank = torch.cat(bank, dim=0)
    labels = torch.cat(bank_labels, dim=0)
    if max_samples > 0 and len(bank) > max_samples:
        generator = torch.Generator().manual_seed(int(seed))
        indices = torch.randperm(len(bank), generator=generator)[:max_samples]
        bank = bank[indices]
        labels = labels[indices]
    features = bank.numpy()
    label_array = labels.numpy()
    return {
        "features": features,
        "labels": label_array,
        "class_support_radii": estimate_classwise_knn_radii(
            features,
            label_array,
            k=support_k,
            quantile=support_quantile,
        ),
    }


def estimate_classwise_knn_radii(
    features: np.ndarray,
    labels: np.ndarray,
    k: int = 10,
    quantile: float = 0.95,
) -> np.ndarray:
    """Estimate per-class cosine support radii from leave-one-out train kNN.

    Each training vector is excluded from its own neighborhood. Classes with
    fewer than two bank samples use the pooled known-class radius as fallback.
    """
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError("kNN radius features and labels must be aligned 2-D/1-D arrays")
    if not 0.5 <= float(quantile) < 1.0:
        raise ValueError("kNN support quantile must be in [0.5, 1.0)")
    if int(k) <= 0:
        raise ValueError("kNN radius neighbor count must be positive")
    if not len(features):
        raise ValueError("cannot estimate kNN radii from an empty feature bank")
    features = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-8, None)
    unique_labels = np.unique(labels)
    all_loo_distances = []
    class_distances = {}
    for class_index in unique_labels:
        class_features = features[labels == class_index]
        if len(class_features) < 2:
            continue
        similarities = class_features @ class_features.T
        np.fill_diagonal(similarities, -np.inf)
        neighbor_count = min(int(k), len(class_features) - 1)
        nearest = np.partition(similarities, -neighbor_count, axis=1)[:, -neighbor_count:]
        loo_distances = 1.0 - nearest.mean(axis=1)
        class_distances[int(class_index)] = loo_distances
        all_loo_distances.append(loo_distances)
    if not all_loo_distances:
        raise ValueError("at least one class needs two samples to estimate kNN support")
    pooled_radius = float(np.quantile(np.concatenate(all_loo_distances), quantile))
    radii = np.full(int(labels.max()) + 1, pooled_radius, dtype=np.float32)
    for class_index, loo_distances in class_distances.items():
        radii[class_index] = float(np.quantile(loo_distances, quantile))
    return np.clip(radii, 1e-6, None)


def attach_knn_distances(
    outputs: Dict[str, np.ndarray],
    feature_bank: np.ndarray,
    k: int = 10,
    feature_key: str = "features",
):
    """Attach mean cosine distance to the k nearest known-training features."""
    output_key = {
        "features": "features",
        "proj": "projections",
        "rejection_features": "rejection_features",
    }.get(feature_key)
    if output_key is None or output_key not in outputs:
        raise ValueError("KNN-OOD requires matching extracted features or projections.")
    if k <= 0:
        raise ValueError("KNN-OOD k must be positive.")
    bank_labels = None
    if isinstance(feature_bank, dict):
        bank_labels = np.asarray(feature_bank["labels"], dtype=np.int64)
        bank = np.array(feature_bank["features"], dtype=np.float32, copy=True)
        if len(bank_labels) != len(bank):
            raise ValueError("KNN feature bank labels must match its feature count.")
    else:  # Backwards compatibility for callers with an unlabeled feature bank.
        bank = np.array(feature_bank, dtype=np.float32, copy=True)
    bank /= np.clip(np.linalg.norm(bank, axis=1, keepdims=True), 1e-8, None)
    queries = np.array(outputs[output_key], dtype=np.float32, copy=True)
    queries /= np.clip(np.linalg.norm(queries, axis=1, keepdims=True), 1e-8, None)
    neighbor_count = min(int(k), len(bank))
    distances = np.empty(len(queries), dtype=np.float32)
    support = np.empty(len(queries), dtype=np.float32) if bank_labels is not None else None
    predicted_class_distance = (
        np.empty(len(queries), dtype=np.float32)
        if bank_labels is not None and "logits" in outputs
        else None
    )
    predicted_class_relative_distance = (
        np.empty(len(queries), dtype=np.float32)
        if bank_labels is not None
        and predicted_class_distance is not None
        and isinstance(feature_bank, dict)
        and "class_support_radii" in feature_bank
        else None
    )
    # Unlike the predicted-class distance, this statistic checks every known
    # class support region. It is useful when an unknown sample is confidently
    # assigned to the wrong known class.
    min_class_distance = (
        np.full(len(queries), np.inf, dtype=np.float32)
        if bank_labels is not None
        else None
    )
    min_class_relative_distance = (
        np.full(len(queries), np.inf, dtype=np.float32)
        if (
            bank_labels is not None
            and isinstance(feature_bank, dict)
            and "class_support_radii" in feature_bank
        )
        else None
    )
    predicted_classes = (
        np.asarray(outputs["logits"]).argmax(axis=1)
        if predicted_class_distance is not None
        else None
    )
    predicted_class_support = (
        np.empty(len(queries), dtype=np.float32)
        if bank_labels is not None and predicted_classes is not None
        else None
    )
    batch_size = 256
    for start in range(0, len(queries), batch_size):
        similarities = queries[start : start + batch_size] @ bank.T
        nearest_indices = np.argpartition(similarities, -neighbor_count, axis=1)[:, -neighbor_count:]
        nearest = np.take_along_axis(similarities, nearest_indices, axis=1)
        distances[start : start + batch_size] = 1.0 - nearest.mean(axis=1)
        if bank_labels is not None:
            neighbor_labels = bank_labels[nearest_indices]
            # Similarity-weighted class votes reduce sensitivity to a single
            # accidental neighbor while retaining the known class identity.
            weights = np.exp((nearest - nearest.max(axis=1, keepdims=True)) / 0.07)
            class_support = np.zeros((len(nearest), int(bank_labels.max()) + 1), dtype=np.float32)
            rows = np.arange(len(nearest))[:, None]
            np.add.at(class_support, (rows, neighbor_labels), weights)
            support[start : start + batch_size] = class_support.max(axis=1) / np.clip(
                weights.sum(axis=1), 1e-12, None
            )
            if predicted_class_support is not None:
                predicted_class_support[start : start + len(nearest)] = (
                    weights
                    * (neighbor_labels == predicted_classes[start : start + len(nearest), None])
                ).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-12, None)
            if predicted_class_distance is not None:
                batch_predictions = predicted_classes[start : start + batch_size]
                for class_index in np.unique(batch_predictions):
                    rows = np.flatnonzero(batch_predictions == class_index)
                    class_bank = bank[bank_labels == class_index]
                    if len(class_bank) == 0:
                        predicted_class_distance[start + rows] = distances[start + rows]
                        if predicted_class_relative_distance is not None:
                            radii = np.asarray(feature_bank["class_support_radii"], dtype=float)
                            predicted_class_relative_distance[start + rows] = (
                                distances[start + rows] / max(float(np.median(radii)), 1e-6)
                            )
                        continue
                    class_similarities = queries[start + rows] @ class_bank.T
                    class_k = min(int(k), len(class_bank))
                    class_neighbors = np.partition(
                        class_similarities, -class_k, axis=1
                    )[:, -class_k:]
                    predicted_class_distance[start + rows] = 1.0 - class_neighbors.mean(axis=1)
                    if predicted_class_relative_distance is not None:
                        radii = np.asarray(feature_bank["class_support_radii"], dtype=float)
                        radius = radii[class_index] if class_index < len(radii) else np.median(radii)
                        predicted_class_relative_distance[start + rows] = (
                            predicted_class_distance[start + rows] / max(float(radius), 1e-6)
                        )
            if min_class_distance is not None:
                # Compute the closest class-conditional support, rather than
                # trusting the classifier's predicted class.
                radii = (
                    np.asarray(feature_bank["class_support_radii"], dtype=float)
                    if min_class_relative_distance is not None
                    else None
                )
                for class_index in np.unique(bank_labels):
                    class_bank = bank[bank_labels == class_index]
                    if len(class_bank) == 0:
                        continue
                    class_similarities = queries[start : start + len(nearest)] @ class_bank.T
                    class_k = min(int(k), len(class_bank))
                    class_neighbors = np.partition(
                        class_similarities, -class_k, axis=1
                    )[:, -class_k:]
                    class_distance = 1.0 - class_neighbors.mean(axis=1)
                    min_class_distance[start : start + len(nearest)] = np.minimum(
                        min_class_distance[start : start + len(nearest)], class_distance
                    )
                    if min_class_relative_distance is not None:
                        radius = float(radii[class_index]) if class_index < len(radii) else float(np.median(radii))
                        min_class_relative_distance[start : start + len(nearest)] = np.minimum(
                            min_class_relative_distance[start : start + len(nearest)],
                            class_distance / max(radius, 1e-6),
                        )
    outputs["knn_distance"] = distances
    if support is not None:
        outputs["knn_class_support"] = support
    if predicted_class_distance is not None:
        outputs["knn_predicted_class_distance"] = predicted_class_distance
    if predicted_class_support is not None:
        outputs["knn_predicted_class_support"] = predicted_class_support
    if predicted_class_relative_distance is not None:
        outputs["knn_predicted_class_relative_distance"] = predicted_class_relative_distance
    if min_class_distance is not None:
        outputs["knn_min_class_distance"] = min_class_distance
    if min_class_relative_distance is not None:
        outputs["knn_min_class_relative_distance"] = min_class_relative_distance
    return outputs


@torch.no_grad()
def collect_vim_stats(model, loader, device, rank: int = 64):
    """Fit a VIM-style known feature principal subspace from train data only."""
    model.eval()
    features = []
    for batch in tqdm(loader, desc="vim-stats", leave=False):
        images, labels, *_ = batch
        known = labels >= 0
        if not torch.any(known):
            continue
        images = images[known].to(device)
        features.append(model(images)["features"].cpu())
    if not features:
        raise ValueError("VIM requires at least one known training feature.")
    features = torch.cat(features, dim=0).numpy().astype(np.float32)
    center = features.mean(axis=0)
    centered = features - center
    max_rank = min(centered.shape[0] - 1, centered.shape[1])
    rank = max(1, min(int(rank), max_rank))
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    components = vh[:rank].astype(np.float32)
    return {"center": center.astype(np.float32), "components": components}


def attach_vim_residual(outputs: Dict[str, np.ndarray], vim_stats: Dict[str, np.ndarray]):
    """Attach distance from the known-training principal feature subspace."""
    features = np.asarray(outputs["features"], dtype=np.float32)
    center = np.asarray(vim_stats["center"], dtype=np.float32)
    components = np.asarray(vim_stats["components"], dtype=np.float32)
    centered = features - center
    projected = centered @ components.T @ components
    outputs["vim_residual"] = np.linalg.norm(centered - projected, axis=1)
    return outputs


def calibration_diagnostics(probabilities: np.ndarray, labels: np.ndarray, num_bins: int = 15) -> dict:
    """Compute ECE-style reliability bins on labeled known-validation samples."""
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    valid = labels >= 0
    probabilities = probabilities[valid]
    labels = labels[valid]
    if len(labels) == 0:
        return {"ece": float("nan"), "accuracy": float("nan"), "bins": []}

    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    bins = []
    ece = 0.0
    for index in range(num_bins):
        upper_inclusive = index == num_bins - 1
        mask = (confidence >= edges[index]) & (
            (confidence <= edges[index + 1]) if upper_inclusive else (confidence < edges[index + 1])
        )
        count = int(mask.sum())
        mean_confidence = float(confidence[mask].mean()) if count else None
        accuracy = float(correct[mask].mean()) if count else None
        if count:
            ece += count / len(labels) * abs(mean_confidence - accuracy)
        bins.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )
    return {"ece": float(ece), "accuracy": float(correct.mean()), "bins": bins}


def uncertainty_error_diagnostics(outputs: Dict[str, np.ndarray]) -> dict:
    """Measure whether the auxiliary uncertainty head tracks known-class errors."""
    labels = np.asarray(outputs["labels"], dtype=int)
    valid = labels >= 0
    if int(valid.sum()) < 2:
        return {"error_rate": float("nan"), "correlation": float("nan")}
    errors = (np.asarray(outputs["logits"])[valid].argmax(axis=1) != labels[valid]).astype(float)
    uncertainty = np.asarray(outputs["head_uncertainty"], dtype=float)[valid]
    if np.std(errors) == 0 or np.std(uncertainty) == 0:
        correlation = float("nan")
    else:
        correlation = float(np.corrcoef(errors, uncertainty)[0, 1])
    return {"error_rate": float(errors.mean()), "correlation": correlation}


def fit_temperature(outputs: Dict[str, np.ndarray]) -> float:
    """Fit a scalar temperature on known-validation logits."""
    labels = torch.as_tensor(outputs["labels"], dtype=torch.long)
    logits = torch.as_tensor(outputs["logits"], dtype=torch.float32)
    valid = labels >= 0
    if int(valid.sum()) < 2:
        return 1.0

    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = torch.nn.functional.cross_entropy(logits[valid] / temperature, labels[valid])
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().detach().clamp(0.05, 20.0).item())


def apply_temperature(outputs: Dict[str, np.ndarray], temperature: float) -> Dict[str, np.ndarray]:
    """Return calibrated logits/probabilities without shifting logits used by Energy."""
    calibrated = dict(outputs)
    scaled_logits = np.asarray(outputs["logits"], dtype=float) / max(float(temperature), 1e-6)
    stable_logits = scaled_logits - scaled_logits.max(axis=1, keepdims=True)
    probs = np.exp(stable_logits)
    probs /= probs.sum(axis=1, keepdims=True)
    calibrated["logits"] = scaled_logits
    calibrated["probs"] = probs
    calibrated["entropy"] = -(probs * np.log(np.clip(probs, 1e-8, None))).sum(axis=1)
    return calibrated


def compute_prototype_distance(features: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    feat = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-8, None)
    proto = prototypes / np.clip(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-8, None)
    sim = feat @ proto.T
    return 1.0 - sim.max(axis=1)


def collect_diagonal_gaussian_stats(
    model, loader, device, num_classes: int, include_shared_covariance: bool = True
):
    """Collect class means plus diagonal and shared-covariance statistics."""
    model.eval()
    features_by_class = [[] for _ in range(num_classes)]
    with torch.no_grad():
        for batch in loader:
            images, labels, *_ = batch
            images = images.to(device)
            features = model(images)["features"].cpu().numpy()
            labels = labels.numpy()
            for feat, label in zip(features, labels):
                if 0 <= int(label) < num_classes:
                    features_by_class[int(label)].append(feat)
    means = []
    variances = []
    global_features = np.concatenate(
        [np.asarray(items) for items in features_by_class if items], axis=0
    )
    global_var = np.var(global_features, axis=0) + 1e-2
    for items in features_by_class:
        values = np.asarray(items)
        if len(values) < 2:
            means.append(np.zeros(global_features.shape[1], dtype=np.float32))
            variances.append(global_var)
        else:
            means.append(values.mean(axis=0))
            variances.append(np.var(values, axis=0) + 1e-2)
    means = np.asarray(means, dtype=np.float32)
    variances = np.asarray(variances, dtype=np.float32)

    # OpenMax-style EVT calibration: fit a Weibull model to the largest
    # distances of each known class from its mean activation vector. This is
    # used only when ``score_mode=openmax`` and does not alter training.
    weibull_shapes = []
    weibull_scales = []
    weibull_locations = []
    for class_index, items in enumerate(features_by_class):
        values = np.asarray(items, dtype=np.float32)
        if len(values) < 2:
            distances = np.array([1.0, 1.0], dtype=np.float64)
        else:
            distances = np.linalg.norm(values - means[class_index], axis=1).astype(np.float64)
        tail_size = min(len(distances), max(5, int(np.ceil(0.2 * len(distances)))))
        tail = np.sort(distances)[-tail_size:]
        tail = np.clip(tail, 1e-6, None)
        try:
            shape, location, scale = weibull_min.fit(tail, floc=0.0)
            if not np.isfinite(shape) or not np.isfinite(scale) or scale <= 0.0:
                raise ValueError("invalid Weibull fit")
        except Exception:
            shape, location, scale = 1.0, 0.0, float(max(np.mean(tail), 1e-3))
        weibull_shapes.append(float(shape))
        weibull_locations.append(float(location))
        weibull_scales.append(float(scale))

    centered = []
    for class_index, items in enumerate(features_by_class):
        if items:
            centered.append(np.asarray(items, dtype=np.float32) - means[class_index])
    centered_features = np.concatenate(centered, axis=0) if centered else global_features - global_features.mean(axis=0)
    feature_dim = centered_features.shape[1]
    precision = None
    shrinkage = 0.1
    if include_shared_covariance:
        if len(centered_features) <= 1:
            covariance = np.diag(global_var)
        else:
            covariance = (centered_features.T @ centered_features) / max(len(centered_features) - 1, 1)
        diagonal = np.diag(np.diag(covariance))
        covariance = (1.0 - shrinkage) * covariance + shrinkage * diagonal
        covariance = covariance + np.eye(feature_dim, dtype=np.float32) * 1e-3
        with threadpool_limits(limits=1):
            precision = np.linalg.pinv(covariance).astype(np.float32)
    # Use the law of total variance with equal class priors to estimate the
    # background distribution diagonally. This avoids a second dense inverse
    # and is appropriate for the class-balanced CIFAR protocol.
    global_mean = means.mean(axis=0).astype(np.float32)
    global_variances = (
        np.mean(variances + (means - global_mean[None, :]) ** 2, axis=0) + 1e-2
    ).astype(np.float32)
    result = {
        "means": means,
        "variances": variances,
        "global_mean": global_mean,
        "global_variances": global_variances,
        "weibull_shapes": np.asarray(weibull_shapes, dtype=np.float32),
        "weibull_locations": np.asarray(weibull_locations, dtype=np.float32),
        "weibull_scales": np.asarray(weibull_scales, dtype=np.float32),
    }
    if precision is not None:
        result["precision"] = precision
    return result


def compute_mahalanobis_distance(
    features: np.ndarray,
    gaussian_stats: Dict[str, np.ndarray],
    covariance: str = "auto",
    chunk_size: int = 512,
) -> np.ndarray:
    distances = compute_mahalanobis_class_distances(
        features,
        gaussian_stats,
        covariance=covariance,
        chunk_size=chunk_size,
    )
    return distances.min(axis=1) if len(distances) else np.empty(0, dtype=float)


def compute_mahalanobis_class_distances(
    features: np.ndarray,
    gaussian_stats: Dict[str, np.ndarray],
    covariance: str = "auto",
    chunk_size: int = 512,
) -> np.ndarray:
    """Return one Mahalanobis distance per sample and known class.

    Keeping the class dimension is useful for class-conditional calibration:
    a distance of 2.0 can be normal for one class and highly atypical for
    another.  Computation remains chunked to avoid materialising the full
    sample-by-class-by-feature tensor.
    """
    features = np.asarray(features)
    means = np.asarray(gaussian_stats["means"])
    if features.ndim != 2 or means.ndim != 2:
        raise ValueError("features and gaussian means must be 2-D arrays")
    if features.shape[1] != means.shape[1]:
        raise ValueError("feature dimension does not match Gaussian means")
    chunk_size = max(1, int(chunk_size))
    use_shared = covariance == "shared" or (covariance == "auto" and "precision" in gaussian_stats)
    distance_chunks = []
    if use_shared:
        if "precision" not in gaussian_stats:
            raise ValueError("shared Mahalanobis score requires gaussian_stats['precision']")
        precision = np.asarray(gaussian_stats["precision"], dtype=float)
        # Expand (x - mu_c)^T P (x - mu_c) before applying the class
        # dimension.  The direct einsum over [sample, class, feature,
        # feature] is mathematically correct but needlessly costs O(N*C*D^2)
        # and becomes impractical for full CIFAR-100 feature extraction.
        transformed = np.asarray(features, dtype=float) @ precision
        quadratic_x = np.sum(transformed * np.asarray(features, dtype=float), axis=1)[:, None]
        transformed_means = np.asarray(means, dtype=float) @ precision
        cross = transformed @ np.asarray(means, dtype=float).T
        quadratic_means = np.sum(transformed_means * np.asarray(means, dtype=float), axis=1)[None, :]
        distances = (quadratic_x - 2.0 * cross + quadratic_means) / max(features.shape[1], 1)
        return np.maximum(distances, 0.0)
    else:
        variances = np.asarray(gaussian_stats["variances"])
        for start in range(0, len(features), chunk_size):
            feat = features[start : start + chunk_size, None, :]
            diff = feat - means[None, :, :]
            distances = (diff**2 / np.clip(variances[None, :, :], 1e-6, None)).mean(axis=-1)
            distance_chunks.append(distances)
    return np.concatenate(distance_chunks, axis=0) if distance_chunks else np.empty((0, len(means)), dtype=float)


def compute_predicted_classwise_mahalanobis(
    outputs: Dict[str, np.ndarray],
    gaussian_stats: Dict[str, np.ndarray],
    covariance: str = "auto",
) -> np.ndarray:
    """Distance to the class selected by the known classifier.

    Unlike the usual minimum-over-classes distance, this preserves the
    classifier's decision boundary.  The resulting distance can then be
    standardised with statistics for the corresponding predicted class.
    """
    distances = compute_mahalanobis_class_distances(
        outputs["features"], gaussian_stats, covariance=covariance
    )
    if len(distances) == 0:
        return np.empty(0, dtype=float)
    predicted = np.asarray(outputs["logits"]).argmax(axis=1)
    predicted = np.clip(predicted, 0, distances.shape[1] - 1)
    return distances[np.arange(len(distances)), predicted]


def compute_relative_mahalanobis_distance(
    features: np.ndarray,
    gaussian_stats: Dict[str, np.ndarray],
) -> np.ndarray:
    """Class-conditional Mahalanobis distance relative to the global feature density.

    This follows the relative-Mahalanobis idea: subtract the distance to a
    background/global feature distribution, reducing the bias toward regions
    that are globally low-density but not specifically associated with any
    known class.
    """
    required = ("means", "variances")
    if any(key not in gaussian_stats for key in required):
        raise ValueError("relative Mahalanobis requires class and global Gaussian statistics")
    features = np.asarray(features, dtype=float)
    if "precision" in gaussian_stats:
        class_distance = compute_mahalanobis_distance(features, gaussian_stats, covariance="shared")
    else:
        class_distance = compute_mahalanobis_distance(features, gaussian_stats, covariance="diag")
    means = np.asarray(gaussian_stats["means"], dtype=float)
    variances = np.asarray(gaussian_stats["variances"], dtype=float)
    global_mean = np.asarray(
        gaussian_stats.get("global_mean", means.mean(axis=0)), dtype=float
    )
    global_variances = gaussian_stats.get("global_variances")
    if global_variances is None:
        global_variances = np.mean(
            variances + (means - global_mean[None, :]) ** 2, axis=0
        ) + 1e-2
    centered = features - global_mean[None, :]
    background_distance = np.mean(
        (centered**2) / np.clip(np.asarray(global_variances, dtype=float)[None, :], 1e-6, None),
        axis=1,
    )
    return class_distance - background_distance


def compute_gaussian_nll(features: np.ndarray, gaussian_stats: Dict[str, np.ndarray]) -> np.ndarray:
    """Class-conditional diagonal Gaussian negative log-likelihood.

    This is a DDU-style density score: unlike plain Mahalanobis distance it
    also includes each class covariance's log-volume term.
    """
    feat = np.asarray(features, dtype=float)[:, None, :]
    means = np.asarray(gaussian_stats["means"], dtype=float)[None, :, :]
    variances = np.clip(np.asarray(gaussian_stats["variances"], dtype=float)[None, :, :], 1e-6, None)
    nll = 0.5 * (((feat - means) ** 2) / variances + np.log(2.0 * np.pi * variances))
    return nll.mean(axis=-1).min(axis=1)


def compute_openmax_score(features: np.ndarray, gaussian_stats: Dict[str, np.ndarray]) -> np.ndarray:
    """Compute an OpenMax-style EVT distance score.

    A sample is considered unknown when it is in the fitted tail for every
    known class. The minimum classwise Weibull CDF is therefore used: a close
    class keeps the score low, while a sample far from all class centers gets
    a high score.
    """
    required = ("means", "weibull_shapes", "weibull_locations", "weibull_scales")
    if any(key not in gaussian_stats for key in required):
        raise ValueError("openmax requires Weibull statistics from known training features")
    feat = np.asarray(features, dtype=float)[:, None, :]
    means = np.asarray(gaussian_stats["means"], dtype=float)[None, :, :]
    distances = np.linalg.norm(feat - means, axis=-1)
    shapes = np.clip(np.asarray(gaussian_stats["weibull_shapes"], dtype=float), 1e-3, None)
    locations = np.asarray(gaussian_stats["weibull_locations"], dtype=float)
    scales = np.clip(np.asarray(gaussian_stats["weibull_scales"], dtype=float), 1e-6, None)
    cdf = weibull_min.cdf(distances, shapes[None, :], loc=locations[None, :], scale=scales[None, :])
    return np.clip(np.nanmin(cdf, axis=1), 0.0, 1.0)


def compute_reciprocal_score(features: np.ndarray, reciprocal_points: np.ndarray) -> np.ndarray:
    """Score attraction to learned ARPL-inspired reciprocal points."""
    feat = np.asarray(features, dtype=float)
    points = np.asarray(reciprocal_points, dtype=float)
    if feat.ndim != 2 or points.ndim != 2 or feat.shape[1] != points.shape[1]:
        raise ValueError("features and reciprocal_points must be 2-D with matching dimensions")
    feat = feat / np.clip(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8, None)
    points = points / np.clip(np.linalg.norm(points, axis=1, keepdims=True), 1e-8, None)
    return (feat @ points.T).max(axis=1)


def compute_hierarchical_entropy(
    logits: np.ndarray,
    known_class_coarse_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Measure uncertainty inside the predicted CIFAR-100 coarse category.

    ``logits`` contains only the known fine-class columns.  The coarse class
    is selected by aggregating its fine-class logits with log-sum-exp, then a
    second softmax is applied only to the known fine classes inside that
    coarse class.  This isolates ambiguity among semantically related known
    classes instead of mixing it with uncertainty across unrelated classes.

    Returns the raw local entropy and the predicted coarse-class ids.
    """
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 2:
        raise ValueError("logits must be a 2-D array")
    coarse_ids = np.asarray(list(known_class_coarse_ids), dtype=int)
    if coarse_ids.ndim != 1 or len(coarse_ids) != logits.shape[1]:
        raise ValueError(
            "known_class_coarse_ids must contain one coarse id for every logit column"
        )
    if len(coarse_ids) == 0:
        raise ValueError("known_class_coarse_ids must not be empty")
    groups = {}
    for class_index, coarse_id in enumerate(coarse_ids.tolist()):
        groups.setdefault(int(coarse_id), []).append(class_index)
    if any(len(indices) == 0 for indices in groups.values()):
        raise ValueError("each coarse class must contain at least one known fine class")

    coarse_keys = sorted(groups)
    coarse_logits = np.stack(
        [np.logaddexp.reduce(logits[:, groups[coarse_id]], axis=1) for coarse_id in coarse_keys],
        axis=1,
    )
    predicted_coarse_index = np.argmax(coarse_logits, axis=1)
    predicted_coarse = np.asarray(
        [coarse_keys[int(index)] for index in predicted_coarse_index], dtype=int
    )

    entropy = np.empty(logits.shape[0], dtype=float)
    for coarse_index, coarse_id in enumerate(coarse_keys):
        sample_mask = predicted_coarse_index == coarse_index
        if not np.any(sample_mask):
            continue
        local_logits = logits[np.ix_(sample_mask, groups[coarse_id])]
        local_logits = local_logits - np.max(local_logits, axis=1, keepdims=True)
        local_probs = np.exp(local_logits)
        local_probs /= np.sum(local_probs, axis=1, keepdims=True)
        local_entropy = -np.sum(
            local_probs * np.log(np.clip(local_probs, 1e-12, None)), axis=1
        )
        entropy[sample_mask] = local_entropy
    return entropy, predicted_coarse


def compute_open_score(
    outputs: Dict[str, np.ndarray],
    prototypes: np.ndarray | None = None,
    weights=(0.5, 0.3, 0.2),
    score_mode: str = "full",
    normalization: Dict[str, Dict[str, float]] | None = None,
    gaussian_stats: Dict[str, np.ndarray] | None = None,
    fusion_base_score: str = "normalized_entropy_min_class_knn",
    fusion_rejector_weight: float = 0.5,
    uncertainty_score_weight: float = 0.5,
    known_class_coarse_ids: Sequence[int] | None = None,
):
    entropy = outputs["entropy"]
    epistemic = outputs["epistemic"]
    aleatoric = outputs["aleatoric"]
    proto_dist = None
    if prototypes is not None:
        proto_dist = compute_prototype_distance(outputs["features"], prototypes)
    mahalanobis = None
    mahalanobis_mode = "auto"
    if score_mode.endswith("_diag"):
        mahalanobis_mode = "diag"
    elif score_mode.endswith("_shared"):
        mahalanobis_mode = "shared"
    mahalanobis_score_modes = {
        "mahalanobis",
        "mahalanobis_diag",
        "mahalanobis_shared",
        "entropy_mahalanobis",
        "entropy_mahalanobis_diag",
        "entropy_mahalanobis_shared",
        "normalized_entropy_mahalanobis",
        "normalized_entropy_mahalanobis_diag",
        "normalized_entropy_mahalanobis_shared",
        "normalized_entropy_mahalanobis_knn",
        "classwise_mahalanobis",
        "normalized_entropy_classwise_mahalanobis",
        "relative_mahalanobis",
        "normalized_entropy_relative_mahalanobis",
        "normalized_entropy_proto_relative_mahalanobis",
    }
    if gaussian_stats is not None and score_mode in mahalanobis_score_modes:
        if score_mode in {
            "relative_mahalanobis",
            "normalized_entropy_relative_mahalanobis",
            "normalized_entropy_proto_relative_mahalanobis",
        }:
            mahalanobis = compute_relative_mahalanobis_distance(
                outputs["features"], gaussian_stats
            )
        elif score_mode in {"classwise_mahalanobis", "normalized_entropy_classwise_mahalanobis"}:
            mahalanobis = compute_predicted_classwise_mahalanobis(
                outputs, gaussian_stats, covariance=mahalanobis_mode
            )
        else:
            mahalanobis = compute_mahalanobis_distance(
                outputs["features"], gaussian_stats, covariance=mahalanobis_mode
            )
    gaussian_nll = None
    gaussian_nll_score_modes = {"gaussian_nll", "normalized_entropy_gaussian_nll"}
    if gaussian_stats is not None and score_mode in gaussian_nll_score_modes:
        gaussian_nll = compute_gaussian_nll(outputs["features"], gaussian_stats)
    openmax_score = None
    if gaussian_stats is not None and score_mode == "openmax":
        openmax_score = compute_openmax_score(outputs["features"], gaussian_stats)
    reciprocal_score = None
    if gaussian_stats is not None and score_mode == "reciprocal":
        if "reciprocal_points" not in gaussian_stats:
            raise ValueError("reciprocal score requires a checkpoint trained with reciprocal points")
        reciprocal_score = compute_reciprocal_score(
            outputs["features"], gaussian_stats["reciprocal_points"]
        )

    if score_mode == "full":
        score = weights[0] * entropy + weights[1] * epistemic + weights[2] * aleatoric
        if proto_dist is not None:
            score = score + proto_dist
    elif score_mode == "normalized_full":
        if normalization is None:
            raise ValueError("normalized_full requires known-validation normalization")

        def zscore(values, key):
            if key not in normalization:
                raise ValueError(f"normalized_full requires normalization for {key}")
            stats = normalization[key]
            return (values - stats["mean"]) / max(float(stats["std"]), 1e-6)

        score = (
            weights[0] * zscore(entropy, "entropy")
            + weights[1] * zscore(epistemic, "epistemic")
            + weights[2] * zscore(aleatoric, "aleatoric")
        )
        if proto_dist is not None:
            score = score + zscore(proto_dist, "proto_dist")
    elif score_mode == "max_softmax":
        score = 1.0 - outputs["probs"].max(axis=1)
    elif score_mode == "max_logit":
        score = -np.asarray(outputs["logits"], dtype=float).max(axis=1)
    elif score_mode == "logit_margin":
        logits = np.asarray(outputs["logits"], dtype=float)
        top2 = np.sort(np.partition(logits, -2, axis=1)[:, -2:], axis=1)
        score = -(top2[:, 1] - top2[:, 0])
    elif score_mode == "novel_msp":
        if "novel_probs" not in outputs:
            raise ValueError("novel_msp score requires --novel-head-ckpt")
        score = outputs["novel_probs"].max(axis=1)
    elif score_mode == "novel_entropy":
        if "novel_probs" not in outputs:
            raise ValueError("novel_entropy score requires --novel-head-ckpt")
        probs = np.asarray(outputs["novel_probs"], dtype=float)
        entropy = -(probs * np.log(np.clip(probs, 1e-8, None))).sum(axis=1)
        score = 1.0 - entropy / np.log(max(probs.shape[1], 2))
    elif score_mode == "unified_novel_mass":
        if "unified_novel_mass" not in outputs:
            raise ValueError("unified_novel_mass requires --novel-head-ckpt")
        score = np.asarray(outputs["unified_novel_mass"], dtype=float)
    elif score_mode == "classwise_unified_novel_mass":
        if "unified_novel_mass" not in outputs:
            raise ValueError("classwise_unified_novel_mass requires --novel-head-ckpt")
        if normalization is None or "unified_novel_mass_classwise" not in normalization:
            raise ValueError(
                "classwise_unified_novel_mass requires known-validation classwise statistics"
            )
        raw_score = np.asarray(outputs["unified_novel_mass"], dtype=float)
        predicted_class = np.asarray(outputs["logits"]).argmax(axis=1)
        class_stats = normalization["unified_novel_mass_classwise"]
        means = np.asarray(class_stats["mean"], dtype=float)
        stds = np.asarray(class_stats["std"], dtype=float)
        predicted_class = np.clip(predicted_class, 0, len(means) - 1)
        score = (raw_score - means[predicted_class]) / np.maximum(stds[predicted_class], 1e-6)
    elif score_mode == "normalized_unified_novel_mass_entropy":
        if "unified_novel_mass" not in outputs or normalization is None:
            raise ValueError(
                "normalized_unified_novel_mass_entropy requires a joint novel head "
                "and known-validation normalization"
            )
        if "unified_novel_mass" not in normalization:
            raise ValueError(
                "normalized_unified_novel_mass_entropy requires unified novel-mass statistics"
            )
        novel_stats = normalization["unified_novel_mass"]
        entropy_stats = normalization["entropy"]
        novel_z = (
            np.asarray(outputs["unified_novel_mass"], dtype=float) - novel_stats["mean"]
        ) / max(float(novel_stats["std"]), 1e-6)
        entropy_z = (entropy - entropy_stats["mean"]) / max(float(entropy_stats["std"]), 1e-6)
        # The novel head is the primary signal; entropy contributes a smaller
        # uncertainty-aware correction for samples that remain overconfident.
        score = novel_z + 0.5 * entropy_z
    elif score_mode == "odin_msp":
        if "odin_msp" not in outputs:
            raise ValueError("odin_msp score requires --odin-epsilon greater than 0")
        score = np.asarray(outputs["odin_msp"], dtype=float)
    elif score_mode == "energy":
        logits = outputs["logits"]
        temperature = 1.0
        score = -temperature * np.logaddexp.reduce(logits / temperature, axis=1)
    elif score_mode == "react_energy":
        if "react_energy" not in outputs:
            raise ValueError("react_energy requires --react-percentile greater than 0")
        score = np.asarray(outputs["react_energy"], dtype=float)
    elif score_mode == "knn_distance":
        if "knn_distance" not in outputs:
            raise ValueError("knn_distance requires --knn-ood")
        score = np.asarray(outputs["knn_distance"], dtype=float)
    elif score_mode == "normalized_entropy_knn":
        if "knn_distance" not in outputs or normalization is None:
            raise ValueError("normalized_entropy_knn requires --knn-ood and known-validation normalization")
        score = (
            (entropy - normalization["entropy"]["mean"]) / normalization["entropy"]["std"]
            + (outputs["knn_distance"] - normalization["knn_distance"]["mean"])
            / normalization["knn_distance"]["std"]
        )
    elif score_mode == "predicted_class_knn_distance":
        if "knn_predicted_class_distance" not in outputs:
            raise ValueError(
                "predicted_class_knn_distance requires --knn-ood and labeled known training features"
            )
        score = np.asarray(outputs["knn_predicted_class_distance"], dtype=float)
    elif score_mode == "normalized_entropy_predicted_class_knn_global":
        if "knn_predicted_class_distance" not in outputs or normalization is None:
            raise ValueError(
                "normalized_entropy_predicted_class_knn_global requires --knn-ood "
                "and known-validation normalization"
            )
        score = (
            (entropy - normalization["entropy"]["mean"])
            / max(float(normalization["entropy"]["std"]), 1e-6)
            + (
                outputs["knn_predicted_class_distance"]
                - normalization["knn_predicted_class_distance"]["mean"]
            )
            / max(float(normalization["knn_predicted_class_distance"]["std"]), 1e-6)
        )
    elif score_mode == "normalized_entropy_predicted_class_knn":
        if "knn_predicted_class_distance" not in outputs or normalization is None:
            raise ValueError(
                "normalized_entropy_predicted_class_knn requires --knn-ood "
                "and known-validation normalization"
            )
        class_stats = normalization.get("knn_predicted_class_distance_classwise")
        if class_stats is None:
            raise ValueError(
                "normalized_entropy_predicted_class_knn requires classwise "
                "known-validation distance statistics"
            )
        predicted = np.asarray(outputs["logits"]).argmax(axis=1)
        means = np.asarray(class_stats["mean"], dtype=float)
        stds = np.asarray(class_stats["std"], dtype=float)
        predicted = np.clip(predicted, 0, len(means) - 1)
        class_distance_z = (
            np.asarray(outputs["knn_predicted_class_distance"], dtype=float)
            - means[predicted]
        ) / np.maximum(stds[predicted], 1e-6)
        score = (
            (entropy - normalization["entropy"]["mean"])
            / max(float(normalization["entropy"]["std"]), 1e-6)
            + class_distance_z
        )
    elif score_mode == "normalized_entropy_relative_predicted_class_knn":
        if "knn_predicted_class_relative_distance" not in outputs or normalization is None:
            raise ValueError(
                "normalized_entropy_relative_predicted_class_knn requires "
                "--knn-ood and known-validation normalization"
            )
        distance_stats = normalization["knn_predicted_class_relative_distance"]
        score = (
            (entropy - normalization["entropy"]["mean"])
            / max(float(normalization["entropy"]["std"]), 1e-6)
            + (
                outputs["knn_predicted_class_relative_distance"]
                - distance_stats["mean"]
            )
            / max(float(distance_stats["std"]), 1e-6)
        )
    elif score_mode in {
        "normalized_entropy_min_class_knn",
        "normalized_entropy_min_class_relative_knn",
    }:
        distance_key = (
            "knn_min_class_relative_distance"
            if score_mode.endswith("relative_knn")
            else "knn_min_class_distance"
        )
        if distance_key not in outputs or normalization is None:
            raise ValueError(
                f"{score_mode} requires --knn-ood and known-validation normalization"
            )
        distance_stats = normalization.get(distance_key)
        if distance_stats is None:
            raise ValueError(f"{score_mode} requires {distance_key} statistics")
        score = (
            (entropy - normalization["entropy"]["mean"])
            / max(float(normalization["entropy"]["std"]), 1e-6)
            + (
                np.asarray(outputs[distance_key], dtype=float)
                - distance_stats["mean"]
            )
            / max(float(distance_stats["std"]), 1e-6)
        )
    elif score_mode == "normalized_entropy_uncertainty_min_class_knn":
        if "knn_min_class_distance" not in outputs or normalization is None:
            raise ValueError(
                "normalized_entropy_uncertainty_min_class_knn requires --knn-ood "
                "and known-validation normalization"
            )
        distance_stats = normalization.get("knn_min_class_distance")
        uncertainty_stats = normalization.get("head_uncertainty")
        if distance_stats is None or uncertainty_stats is None:
            raise ValueError(
                "normalized_entropy_uncertainty_min_class_knn requires "
                "distance and head-uncertainty statistics"
            )
        entropy_z = (
            entropy - normalization["entropy"]["mean"]
        ) / max(float(normalization["entropy"]["std"]), 1e-6)
        distance_z = (
            np.asarray(outputs["knn_min_class_distance"], dtype=float)
            - distance_stats["mean"]
        ) / max(float(distance_stats["std"]), 1e-6)
        uncertainty_z = (
            np.asarray(outputs["head_uncertainty"], dtype=float)
            - uncertainty_stats["mean"]
        ) / max(float(uncertainty_stats["std"]), 1e-6)
        # Keep uncertainty as a configurable correction instead of letting a
        # noisy head overwhelm the two independently useful geometry signals.
        score = entropy_z + distance_z + float(uncertainty_score_weight) * uncertainty_z
    elif score_mode == "normalized_entropy_knn_conflict":
        if "knn_predicted_class_support" not in outputs or normalization is None:
            raise ValueError(
                "normalized_entropy_knn_conflict requires --knn-ood "
                "and known-validation normalization"
            )
        support_stats = normalization["knn_predicted_class_support"]
        conflict = 1.0 - np.asarray(outputs["knn_predicted_class_support"], dtype=float)
        score = (
            (entropy - normalization["entropy"]["mean"])
            / max(float(normalization["entropy"]["std"]), 1e-6)
            + (conflict - (1.0 - support_stats["mean"]))
            / max(float(support_stats["std"]), 1e-6)
        )
    elif score_mode == "normalized_entropy_mahalanobis_knn":
        if "knn_distance" not in outputs or normalization is None or gaussian_stats is None:
            raise ValueError(
                "normalized_entropy_mahalanobis_knn requires --knn-ood, "
                "Gaussian statistics, and known-validation normalization"
            )
        mahalanobis_stats = normalization["mahalanobis"]
        mahalanobis = compute_mahalanobis_distance(outputs["features"], gaussian_stats)
        score = (
            (entropy - normalization["entropy"]["mean"]) / normalization["entropy"]["std"]
            + (mahalanobis - mahalanobis_stats["mean"]) / mahalanobis_stats["std"]
            + (outputs["knn_distance"] - normalization["knn_distance"]["mean"])
            / normalization["knn_distance"]["std"]
        )
    elif score_mode == "gaussian_nll":
        if gaussian_nll is None:
            raise ValueError("gaussian_nll requires known-training Gaussian statistics")
        score = gaussian_nll
    elif score_mode == "openmax":
        if openmax_score is None:
            raise ValueError("openmax requires Weibull statistics from known training features")
        score = openmax_score
    elif score_mode == "reciprocal":
        if reciprocal_score is None:
            raise ValueError("reciprocal score requires learned reciprocal points")
        score = reciprocal_score
    elif score_mode == "normalized_entropy_gaussian_nll":
        if gaussian_nll is None or normalization is None:
            raise ValueError("normalized_entropy_gaussian_nll requires statistics")
        score = (
            (entropy - normalization["entropy"]["mean"]) / normalization["entropy"]["std"]
            + (gaussian_nll - normalization["gaussian_nll"]["mean"])
            / normalization["gaussian_nll"]["std"]
        )
    elif score_mode == "relative_mahalanobis":
        if mahalanobis is None:
            raise ValueError("relative_mahalanobis requires class and global Gaussian statistics")
        score = mahalanobis
    elif score_mode == "normalized_entropy_relative_mahalanobis":
        if mahalanobis is None or normalization is None:
            raise ValueError("normalized_entropy_relative_mahalanobis requires statistics")
        score = (
            (entropy - normalization["entropy"]["mean"]) / normalization["entropy"]["std"]
            + (mahalanobis - normalization["relative_mahalanobis"]["mean"])
            / normalization["relative_mahalanobis"]["std"]
        )
    elif score_mode == "normalized_entropy_proto_relative_mahalanobis":
        if proto_dist is None or mahalanobis is None or normalization is None:
            raise ValueError(
                "normalized_entropy_proto_relative_mahalanobis requires "
                "prototypes, relative Mahalanobis statistics, and normalization"
            )
        score = (
            (entropy - normalization["entropy"]["mean"])
            / max(float(normalization["entropy"]["std"]), 1e-6)
            + (proto_dist - normalization["proto_dist"]["mean"])
            / max(float(normalization["proto_dist"]["std"]), 1e-6)
            + (mahalanobis - normalization["relative_mahalanobis"]["mean"])
            / max(float(normalization["relative_mahalanobis"]["std"]), 1e-6)
        )
    elif score_mode == "classwise_mahalanobis":
        if mahalanobis is None:
            raise ValueError("classwise_mahalanobis requires Gaussian statistics")
        if normalization is not None and "classwise_mahalanobis" in normalization:
            class_stats = normalization["classwise_mahalanobis"]
            predicted = np.asarray(outputs["logits"]).argmax(axis=1)
            means = np.asarray(class_stats["mean"], dtype=float)
            stds = np.maximum(np.asarray(class_stats["std"], dtype=float), 1e-6)
            predicted = np.clip(predicted, 0, len(means) - 1)
            score = (mahalanobis - means[predicted]) / stds[predicted]
        else:
            score = mahalanobis
    elif score_mode == "normalized_entropy_classwise_mahalanobis":
        if mahalanobis is None or normalization is None:
            raise ValueError(
                "normalized_entropy_classwise_mahalanobis requires statistics"
            )
        if "classwise_mahalanobis" not in normalization:
            raise ValueError(
                "normalized_entropy_classwise_mahalanobis requires classwise statistics"
            )
        class_stats = normalization["classwise_mahalanobis"]
        predicted = np.asarray(outputs["logits"]).argmax(axis=1)
        means = np.asarray(class_stats["mean"], dtype=float)
        stds = np.maximum(np.asarray(class_stats["std"], dtype=float), 1e-6)
        predicted = np.clip(predicted, 0, len(means) - 1)
        distance_z = (mahalanobis - means[predicted]) / stds[predicted]
        score = (
            (entropy - normalization["entropy"]["mean"])
            / normalization["entropy"]["std"]
            + distance_z
        )
    elif score_mode == "vim_residual":
        if "vim_residual" not in outputs:
            raise ValueError("vim_residual requires --vim-ood")
        score = np.asarray(outputs["vim_residual"], dtype=float)
    elif score_mode == "entropy_only":
        score = entropy
    elif score_mode == "proto_only":
        score = proto_dist if proto_dist is not None else np.zeros_like(entropy)
    elif score_mode == "entropy_proto":
        score = entropy
        if proto_dist is not None:
            score = score + proto_dist
    elif score_mode == "normalized_entropy_proto":
        if proto_dist is None or normalization is None:
            raise ValueError("normalized_entropy_proto requires prototypes and known-validation normalization")
        entropy_mean = normalization["entropy"]["mean"]
        entropy_std = normalization["entropy"]["std"]
        proto_mean = normalization["proto_dist"]["mean"]
        proto_std = normalization["proto_dist"]["std"]
        score = (entropy - entropy_mean) / entropy_std + (proto_dist - proto_mean) / proto_std
    elif score_mode == "entropy_epistemic":
        score = entropy + epistemic
        if proto_dist is not None:
            score = score + proto_dist
    elif score_mode == "entropy_aleatoric":
        score = outputs.get("expected_entropy", aleatoric)
        if proto_dist is not None:
            score = score + proto_dist
    elif score_mode == "expected_entropy":
        score = outputs.get("expected_entropy", aleatoric)
    elif score_mode == "epistemic":
        score = epistemic
    elif score_mode == "feature_norm":
        score = -np.asarray(outputs["feature_norm"], dtype=float)
    elif score_mode == "normalized_entropy_feature_norm":
        if "feature_norm" not in outputs or normalization is None:
            raise ValueError(
                "normalized_entropy_feature_norm requires feature norms and normalization"
            )
        score = (
            (entropy - normalization["entropy"]["mean"])
            / normalization["entropy"]["std"]
            - (np.asarray(outputs["feature_norm"], dtype=float) - normalization["feature_norm"]["mean"])
            / normalization["feature_norm"]["std"]
        )
    elif score_mode in {"hierarchical_entropy", "normalized_hierarchical_entropy"}:
        if known_class_coarse_ids is None:
            raise ValueError(
                f"{score_mode} requires known_class_coarse_ids from the split taxonomy"
            )
        hierarchical_entropy, _ = compute_hierarchical_entropy(
            outputs["logits"], known_class_coarse_ids
        )
        if score_mode == "hierarchical_entropy":
            score = hierarchical_entropy
        else:
            if normalization is None or "hierarchical_entropy" not in normalization:
                raise ValueError(
                    "normalized_hierarchical_entropy requires known-validation normalization"
                )
            stats = normalization["hierarchical_entropy"]
            score = (hierarchical_entropy - float(stats["mean"])) / max(
                float(stats["std"]), 1e-6
            )
    elif score_mode == "head_uncertainty":
        score = np.asarray(outputs["head_uncertainty"], dtype=float)
    elif score_mode == "feature_rejector":
        if "feature_rejector_score" not in outputs:
            raise ValueError("feature_rejector requires a fitted rejector")
        score = np.asarray(outputs["feature_rejector_score"], dtype=float)
    elif score_mode == "virtual_rejector":
        if "feature_rejector_score" not in outputs:
            raise ValueError("virtual_rejector requires a fitted rejector")
        score = np.asarray(outputs["feature_rejector_score"], dtype=float)
    elif score_mode == "known_support":
        if "known_support_score" not in outputs:
            raise ValueError("known_support requires a fitted support detector")
        score = np.asarray(outputs["known_support_score"], dtype=float)
    elif score_mode == "known_conformal":
        if "known_conformal_score" not in outputs:
            raise ValueError("known_conformal requires a fitted conformal support detector")
        score = np.asarray(outputs["known_conformal_score"], dtype=float)
    elif score_mode == "feature_rejector_fusion":
        if "feature_rejector_score" not in outputs:
            raise ValueError("feature_rejector_fusion requires a fitted rejector")
        if "known_support_score" not in outputs:
            raise ValueError("feature_rejector_fusion requires a fitted support detector")
        if normalization is None:
            raise ValueError("feature_rejector_fusion requires known-validation normalization")
        rejector_weight = float(fusion_rejector_weight)
        if not 0.0 <= rejector_weight <= 1.0:
            raise ValueError("fusion_rejector_weight must be in [0, 1]")

        def normalized_component(values, key):
            if key not in normalization:
                raise ValueError(
                    f"feature_rejector_fusion requires known-validation statistics for {key}"
                )
            stats = normalization[key]
            return (np.asarray(values, dtype=float) - float(stats["mean"])) / max(
                float(stats["std"]), 1e-6
            )

        base_score, _ = compute_open_score(
            outputs,
            prototypes=prototypes,
            weights=weights,
            score_mode=fusion_base_score,
            normalization=normalization,
            gaussian_stats=gaussian_stats,
            fusion_base_score=fusion_base_score,
        )
        # Equal weighting is deliberately fixed for the first ablation: each
        # component is standardized on known validation data, so neither raw
        # score scale can dominate the fusion by accident.
        base_component = (
            base_score
            if fusion_base_score.startswith("normalized_")
            else normalized_component(base_score, "fusion_base_score")
        )
        score = (1.0 - rejector_weight) * base_component
        score += rejector_weight * normalized_component(
            outputs["feature_rejector_score"], "feature_rejector_score"
        )
    elif score_mode in {
        "feature_rejector_uncertainty_fusion",
        "feature_rejector_uncertainty_conjunction",
        "feature_rejector_uncertainty_rank_fusion",
    }:
        if "feature_rejector_score" not in outputs:
            raise ValueError(
                f"{score_mode} requires a fitted rejector"
            )
        uncertainty_key = (
            "head_uncertainty"
            if score_mode == "feature_rejector_uncertainty_rank_fusion"
            else "calibrated_uncertainty_error"
        )
        if uncertainty_key not in outputs:
            if score_mode == "feature_rejector_uncertainty_rank_fusion":
                message = f"{score_mode} requires head_uncertainty"
            else:
                message = (
                    f"{score_mode} requires calibrated uncertainty "
                    "(calibrated_uncertainty_error)"
                )
            raise ValueError(
                message
            )
        if normalization is None:
            raise ValueError(
                f"{score_mode} requires known-validation normalization"
            )

        def normalized_component(values, key):
            if key not in normalization:
                raise ValueError(
                    f"{score_mode} requires known-validation statistics for {key}"
                )
            stats = normalization[key]
            return (np.asarray(values, dtype=float) - float(stats["mean"])) / max(
                float(stats["std"]), 1e-6
            )

        if score_mode == "feature_rejector_uncertainty_rank_fusion":
            rejector_reference = normalization.get(
                "feature_rejector_score_rank_reference"
            )
            uncertainty_reference = normalization.get(
                "head_uncertainty_rank_reference"
            )
            if rejector_reference is None or uncertainty_reference is None:
                raise ValueError(
                    "feature_rejector_uncertainty_rank_fusion requires "
                    "known-validation rank references"
                )
            rejector_component = empirical_rank_normalize_numpy(
                outputs["feature_rejector_score"], rejector_reference
            )
            uncertainty_component = empirical_rank_normalize_numpy(
                outputs["head_uncertainty"], uncertainty_reference
            )
        else:
            rejector_component = normalized_component(
                outputs["feature_rejector_score"], "feature_rejector_score"
            )
            uncertainty_component = normalized_component(
                outputs["calibrated_uncertainty_error"],
                "calibrated_uncertainty_error",
            )
        if score_mode in {
            "feature_rejector_uncertainty_fusion",
            "feature_rejector_uncertainty_rank_fusion",
        }:
            # Fixed 0.5/0.5 ablation: no validation/test-label tuning and no
            # extra fusion-weight search is permitted for this mechanism.
            score = 0.5 * rejector_component + 0.5 * uncertainty_component
        else:
            # Fixed conservative conjunction: avoid double-counting correlated
            # risk signals by requiring both standardized components to be high.
            # This is a separate pre-registered score mode, not a tuned weight.
            score = np.minimum(rejector_component, uncertainty_component)
    elif score_mode == "margin_uncertainty":
        logits = np.asarray(outputs["logits"], dtype=float)
        top2 = np.sort(np.partition(logits, -2, axis=1)[:, -2:], axis=1)
        margin_risk = -(top2[:, 1] - top2[:, 0])
        head = np.asarray(outputs["head_uncertainty"], dtype=float)
        score = margin_risk + head
    elif score_mode in {"mahalanobis", "mahalanobis_diag", "mahalanobis_shared"}:
        if mahalanobis is None:
            raise ValueError("mahalanobis score requires gaussian statistics")
        score = mahalanobis
    elif score_mode in {"entropy_mahalanobis", "entropy_mahalanobis_diag", "entropy_mahalanobis_shared"}:
        if mahalanobis is None:
            raise ValueError("entropy_mahalanobis score requires gaussian statistics")
        score = entropy + mahalanobis
    elif score_mode in {
        "normalized_entropy_mahalanobis",
        "normalized_entropy_mahalanobis_diag",
        "normalized_entropy_mahalanobis_shared",
    }:
        if mahalanobis is None or normalization is None:
            raise ValueError("normalized_entropy_mahalanobis requires statistics")
        stat_key = "mahalanobis"
        if score_mode.endswith("_diag"):
            stat_key = "mahalanobis_diag"
        elif score_mode.endswith("_shared"):
            stat_key = "mahalanobis_shared"
        score = (
            (entropy - normalization["entropy"]["mean"]) / normalization["entropy"]["std"]
            + (mahalanobis - normalization[stat_key]["mean"])
            / normalization[stat_key]["std"]
        )
    else:
        raise ValueError(f"Unsupported score_mode: {score_mode}")

    return score, proto_dist


def empirical_rank_normalize_numpy(
    values: np.ndarray,
    reference: dict | list | np.ndarray,
) -> np.ndarray:
    """Map scores to empirical CDF percentiles using a fixed reference set."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if isinstance(reference, dict):
        reference = reference.get("sorted")
    if reference is None:
        raise ValueError("empirical rank reference must contain sorted values")
    reference = np.asarray(reference, dtype=float).reshape(-1)
    if reference.size == 0:
        raise ValueError("empirical rank reference must be non-empty")
    if not np.isfinite(values).all() or not np.isfinite(reference).all():
        raise ValueError("empirical rank inputs must be finite")
    sorted_reference = np.sort(reference)
    left = np.searchsorted(sorted_reference, values, side="left")
    right = np.searchsorted(sorted_reference, values, side="right")
    ranks = (left + right + 1.0) / (2.0 * float(sorted_reference.size))
    return np.clip(ranks, 0.0, 1.0)


def fit_score_normalization(
    outputs_known: Dict[str, np.ndarray],
    prototypes: np.ndarray | None,
    gaussian_stats: Dict[str, np.ndarray] | None = None,
    include_mahalanobis: bool = True,
    known_class_coarse_ids: Sequence[int] | None = None,
) -> Dict[str, object]:
    """Fit score statistics using known validation samples only."""
    entropy = np.asarray(outputs_known["entropy"], dtype=float)

    def stats(values):
        values = np.asarray(values, dtype=float)
        std = float(np.std(values))
        return {"mean": float(np.mean(values)), "std": max(std, 1e-6)}

    result = {"entropy": stats(entropy)}
    if known_class_coarse_ids is not None:
        hierarchical_entropy, _ = compute_hierarchical_entropy(
            outputs_known["logits"], known_class_coarse_ids
        )
        result["hierarchical_entropy"] = stats(hierarchical_entropy)
    if "feature_norm" in outputs_known:
        result["feature_norm"] = stats(outputs_known["feature_norm"])
    result["epistemic"] = stats(outputs_known.get("epistemic", np.zeros_like(entropy)))
    result["aleatoric"] = stats(outputs_known.get("aleatoric", np.zeros_like(entropy)))
    head_uncertainty = np.asarray(
        outputs_known.get("head_uncertainty", np.zeros_like(entropy)),
        dtype=float,
    )
    result["head_uncertainty"] = stats(head_uncertainty)
    result["head_uncertainty_rank_reference"] = {
        "sorted": np.sort(head_uncertainty).tolist(),
        "count": int(head_uncertainty.size),
    }
    if "feature_rejector_score" in outputs_known:
        feature_rejector_score = np.asarray(
            outputs_known["feature_rejector_score"], dtype=float
        )
        result["feature_rejector_score"] = stats(feature_rejector_score)
        result["feature_rejector_score_rank_reference"] = {
            "sorted": np.sort(feature_rejector_score).tolist(),
            "count": int(feature_rejector_score.size),
        }
    if "calibrated_uncertainty_error" in outputs_known:
        result["calibrated_uncertainty_error"] = stats(
            outputs_known["calibrated_uncertainty_error"]
        )
    if "known_support_score" in outputs_known:
        result["known_support_score"] = stats(outputs_known["known_support_score"])
    if "knn_distance" in outputs_known:
        result["knn_distance"] = stats(outputs_known["knn_distance"])
    if "knn_predicted_class_distance" in outputs_known:
        values = np.asarray(outputs_known["knn_predicted_class_distance"], dtype=float)
        result["knn_predicted_class_distance"] = stats(values)
        if "labels" in outputs_known and "logits" in outputs_known:
            labels = np.asarray(outputs_known["labels"], dtype=int)
            predicted = np.asarray(outputs_known["logits"]).argmax(axis=1)
            num_classes = int(np.asarray(outputs_known["logits"]).shape[1])
            fallback = stats(values)
            means = np.full(num_classes, fallback["mean"], dtype=float)
            stds = np.full(num_classes, fallback["std"], dtype=float)
            counts = np.zeros(num_classes, dtype=np.int64)
            for class_index in range(num_classes):
                class_values = values[(labels == class_index) & (predicted == class_index)]
                counts[class_index] = len(class_values)
                if len(class_values) >= 2:
                    class_stats = stats(class_values)
                    means[class_index] = class_stats["mean"]
                    stds[class_index] = class_stats["std"]
            result["knn_predicted_class_distance_classwise"] = {
                "mean": means.tolist(),
                "std": stds.tolist(),
                "count": counts.tolist(),
                "fallback_mean": fallback["mean"],
                "fallback_std": fallback["std"],
            }
    if "knn_predicted_class_relative_distance" in outputs_known:
            result["knn_predicted_class_relative_distance"] = stats(
                outputs_known["knn_predicted_class_relative_distance"]
            )
    if "knn_min_class_distance" in outputs_known:
        result["knn_min_class_distance"] = stats(outputs_known["knn_min_class_distance"])
    if "knn_min_class_relative_distance" in outputs_known:
        result["knn_min_class_relative_distance"] = stats(
            outputs_known["knn_min_class_relative_distance"]
        )
    if "knn_predicted_class_support" in outputs_known:
        result["knn_predicted_class_support"] = stats(
            outputs_known["knn_predicted_class_support"]
        )
    if "vim_residual" in outputs_known:
        result["vim_residual"] = stats(outputs_known["vim_residual"])
    if prototypes is not None:
        _, proto_dist = compute_open_score(
            outputs_known,
            prototypes=prototypes,
            score_mode="proto_only",
        )
        result["proto_dist"] = stats(proto_dist)
    if gaussian_stats is not None and include_mahalanobis:
        result["mahalanobis"] = stats(compute_mahalanobis_distance(outputs_known["features"], gaussian_stats))
        result["mahalanobis_diag"] = stats(
            compute_mahalanobis_distance(outputs_known["features"], gaussian_stats, covariance="diag")
        )
        if "precision" in gaussian_stats:
            result["mahalanobis_shared"] = stats(
                compute_mahalanobis_distance(outputs_known["features"], gaussian_stats, covariance="shared")
            )
        if "precision" in gaussian_stats:
            result["relative_mahalanobis"] = stats(
                compute_relative_mahalanobis_distance(outputs_known["features"], gaussian_stats)
            )
        result["gaussian_nll"] = stats(compute_gaussian_nll(outputs_known["features"], gaussian_stats))
        if "labels" in outputs_known and "logits" in outputs_known:
            classwise_distance = compute_predicted_classwise_mahalanobis(
                outputs_known, gaussian_stats
            )
            labels = np.asarray(outputs_known["labels"], dtype=int)
            num_classes = int(np.asarray(gaussian_stats["means"]).shape[0])
            global_distance = stats(classwise_distance)
            means = np.full(num_classes, global_distance["mean"], dtype=float)
            stds = np.full(num_classes, global_distance["std"], dtype=float)
            counts = np.zeros(num_classes, dtype=np.int64)
            # Calibration uses the ground-truth known label. At test time the
            # corresponding predicted class is used, so no unknown labels are
            # involved in score construction.
            for class_index in range(num_classes):
                values = classwise_distance[labels == class_index]
                counts[class_index] = len(values)
                if len(values) >= 2:
                    class_stats = stats(values)
                    means[class_index] = class_stats["mean"]
                    stds[class_index] = class_stats["std"]
            result["classwise_mahalanobis"] = {
                "mean": means.tolist(),
                "std": stds.tolist(),
                "count": counts.tolist(),
                "fallback_mean": global_distance["mean"],
                "fallback_std": global_distance["std"],
            }
    if "unified_novel_mass" in outputs_known and "logits" in outputs_known:
        raw_score = np.asarray(outputs_known["unified_novel_mass"], dtype=float)
        result["unified_novel_mass"] = stats(raw_score)
        predicted_class = np.asarray(outputs_known["logits"]).argmax(axis=1)
        num_classes = int(np.asarray(outputs_known["logits"]).shape[1])
        global_stats = stats(raw_score)
        means = np.full(num_classes, global_stats["mean"], dtype=float)
        stds = np.full(num_classes, global_stats["std"], dtype=float)
        counts = np.zeros(num_classes, dtype=np.int64)
        for class_index in range(num_classes):
            values = raw_score[predicted_class == class_index]
            counts[class_index] = len(values)
            if len(values) >= 2:
                class_stats = stats(values)
                means[class_index] = class_stats["mean"]
                stds[class_index] = class_stats["std"]
        result["unified_novel_mass_classwise"] = {
            "mean": means.tolist(),
            "std": stds.tolist(),
            "count": counts.tolist(),
            "fallback_mean": global_stats["mean"],
            "fallback_std": global_stats["std"],
        }
    return result


def calibrate_threshold(scores_known: np.ndarray, percentile: float = 95.0) -> float:
    return float(np.percentile(scores_known, percentile))


def calibrate_coverage_threshold(
    scores_known: np.ndarray,
    target_known_coverage: float = 0.95,
) -> tuple[float, dict]:
    """Choose a known-only threshold for a target known acceptance rate.

    Scores at or below the threshold are accepted as known.  The threshold is
    estimated only from known validation scores, so this policy can compare
    unknown rejection at a matched known-coverage operating point without
    using unknown test labels.
    """
    scores_known = np.asarray(scores_known, dtype=float)
    if scores_known.ndim != 1 or scores_known.size == 0:
        raise ValueError("scores_known must be a non-empty 1-D array")
    target = float(target_known_coverage)
    if not 0.0 < target <= 1.0:
        raise ValueError("target_known_coverage must be in (0, 1]")
    threshold = float(np.quantile(scores_known, target, method="linear"))
    known_acceptance = float(np.mean(scores_known <= threshold))
    return threshold, {
        "target_known_coverage": target,
        "known_accept_rate": known_acceptance,
    }


def score_distribution_overlap(
    score: np.ndarray,
    known_mask: np.ndarray,
    threshold: float | np.ndarray | None = None,
) -> dict:
    """Summarize known/unknown open-score overlap without changing decisions.

    Larger open-set scores indicate more unknown-like samples. This diagnostic
    helps separate genuine distribution separation from a lucky threshold.
    """
    score = np.asarray(score, dtype=float)
    known_mask = np.asarray(known_mask, dtype=bool)
    if score.ndim != 1 or score.shape != known_mask.shape:
        raise ValueError("score and known_mask must be matching 1-D arrays")
    known_scores = score[known_mask]
    unknown_scores = score[~known_mask]

    def summary(values: np.ndarray) -> dict:
        if values.size == 0:
            return {
                "count": 0,
                "mean": None,
                "std": None,
                "q05": None,
                "q25": None,
                "median": None,
                "q75": None,
                "q95": None,
            }
        return {
            "count": int(values.size),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "q05": float(np.quantile(values, 0.05)),
            "q25": float(np.quantile(values, 0.25)),
            "median": float(np.quantile(values, 0.50)),
            "q75": float(np.quantile(values, 0.75)),
            "q95": float(np.quantile(values, 0.95)),
        }

    result = {"known": summary(known_scores), "unknown": summary(unknown_scores)}
    if known_scores.size and unknown_scores.size:
        known_sorted = np.sort(known_scores)
        unknown_sorted = np.sort(unknown_scores)
        values = np.sort(np.unique(np.concatenate([known_sorted, unknown_sorted])))
        known_cdf = np.searchsorted(known_sorted, values, side="right") / known_sorted.size
        unknown_cdf = np.searchsorted(unknown_sorted, values, side="right") / unknown_sorted.size
        result.update(
            {
                "mean_gap_unknown_minus_known": float(unknown_scores.mean() - known_scores.mean()),
                "median_gap_unknown_minus_known": float(
                    np.median(unknown_scores) - np.median(known_scores)
                ),
                "ks_distance": float(np.max(np.abs(known_cdf - unknown_cdf))),
                "overlap_unknown_below_known_q95": float(
                    np.mean(unknown_scores <= np.quantile(known_scores, 0.95))
                ),
                "overlap_known_above_unknown_q05": float(
                    np.mean(known_scores >= np.quantile(unknown_scores, 0.05))
                ),
            }
        )
    else:
        result.update(
            {
                "mean_gap_unknown_minus_known": None,
                "median_gap_unknown_minus_known": None,
                "ks_distance": None,
                "overlap_unknown_below_known_q95": None,
                "overlap_known_above_unknown_q05": None,
            }
        )
    if threshold is not None:
        threshold_values = np.asarray(threshold)
        if threshold_values.ndim == 0:
            known_threshold = np.full_like(known_scores, float(threshold_values), dtype=float)
            unknown_threshold = np.full_like(unknown_scores, float(threshold_values), dtype=float)
        else:
            # Class-conditional thresholds are handled at the caller level; the
            # per-sample operating metrics are already in open_set_confusion.
            known_threshold = None
            unknown_threshold = None
        if known_threshold is not None:
            result["threshold"] = float(threshold_values)
            result["known_above_threshold"] = float(
                np.mean(known_scores > known_threshold) if known_scores.size else 0.0
            )
            result["unknown_above_threshold"] = float(
                np.mean(unknown_scores > unknown_threshold) if unknown_scores.size else 0.0
            )
    return result


def calibrate_open_threshold(
    scores: np.ndarray,
    is_known: np.ndarray,
    objective: str = "balanced_accuracy",
    target_known_coverage: float = 0.95,
) -> tuple[float, dict]:
    """Choose an operating threshold on a labeled open-validation split.

    Lower scores are accepted as known. This is an explicit validation-only
    operating-point calibration and must not be used as a replacement for
    AUROC, which is threshold-independent.
    """
    if objective not in {"balanced_accuracy", "unknown_f1", "known_coverage"}:
        raise ValueError(f"Unsupported open threshold objective: {objective}")
    scores = np.asarray(scores, dtype=float)
    is_known = np.asarray(is_known, dtype=bool)
    if scores.ndim != 1 or scores.shape != is_known.shape:
        raise ValueError("scores and is_known must be matching 1-D arrays")
    if not np.any(is_known) or np.all(is_known):
        raise ValueError("Open threshold calibration requires known and unknown samples")
    target = float(target_known_coverage)
    if not 0.0 < target <= 1.0:
        raise ValueError("target_known_coverage must be in (0, 1]")
    candidates = np.unique(scores)
    candidates = np.concatenate(
        [np.array([np.nextafter(candidates[0], -np.inf)]), candidates, np.array([np.nextafter(candidates[-1], np.inf)])]
    )
    best = None
    for threshold in candidates:
        pred_known = scores <= threshold
        known_accept = float(np.mean(pred_known[is_known]))
        unknown_reject = float(np.mean(~pred_known[~is_known]))
        if objective == "known_coverage":
            if known_accept + 1e-12 < target:
                continue
            value = unknown_reject
        elif objective == "balanced_accuracy":
            value = 0.5 * (known_accept + unknown_reject)
        else:
            predicted_unknown = ~pred_known
            true_unknown = ~is_known
            tp = float(np.sum(predicted_unknown & true_unknown))
            precision = tp / max(float(predicted_unknown.sum()), 1.0)
            recall = tp / max(float(true_unknown.sum()), 1.0)
            value = 2.0 * precision * recall / max(precision + recall, 1e-12)
        if objective == "known_coverage":
            candidate = (value, -known_accept, -float(threshold))
        else:
            candidate = (value, known_accept, unknown_reject, float(threshold))
        if best is None or candidate > best:
            best = candidate
    if objective == "known_coverage":
        threshold = -best[2]
        pred_known = scores <= threshold
        known_accept = float(np.mean(pred_known[is_known]))
        unknown_reject = float(np.mean(~pred_known[~is_known]))
    else:
        _, known_accept, unknown_reject, threshold = best
    return threshold, {
        "objective": objective,
        "known_accept_rate": known_accept,
        "unknown_reject_rate": unknown_reject,
        "target_known_coverage": target if objective == "known_coverage" else None,
    }


def calibrate_class_thresholds(
    scores_known: np.ndarray,
    predicted_classes: np.ndarray,
    num_classes: int,
    percentile: float = 95.0,
    min_samples: int = 5,
) -> np.ndarray:
    """Calibrate known-only thresholds separately for predicted classes.

    Classes with too few validation predictions use the global threshold. The
    calibration never consumes unknown labels, so it remains valid for open
    set evaluation.
    """
    scores_known = np.asarray(scores_known, dtype=float)
    predicted_classes = np.asarray(predicted_classes, dtype=int)
    if scores_known.ndim != 1 or predicted_classes.shape != scores_known.shape:
        raise ValueError("scores_known and predicted_classes must be matching 1-D arrays")
    global_threshold = calibrate_threshold(scores_known, percentile)
    thresholds = np.full(int(num_classes), global_threshold, dtype=float)
    required_samples = max(int(min_samples), 1)
    for class_id in range(int(num_classes)):
        values = scores_known[predicted_classes == class_id]
        if len(values) >= required_samples:
            thresholds[class_id] = np.percentile(values, percentile)
    return thresholds


def calibrate_shrunk_class_thresholds(
    scores_known: np.ndarray,
    predicted_classes: np.ndarray,
    num_classes: int,
    percentile: float = 95.0,
    min_samples: int = 5,
    shrinkage_kappa: float = 20.0,
) -> np.ndarray:
    """Calibrate class thresholds with empirical-Bayes-style shrinkage.

    Each class-specific validation quantile is shrunk toward the global
    known-validation quantile according to ``n_c / (n_c + kappa)``.  Classes
    with fewer than ``min_samples`` predictions use the global threshold.  The
    procedure uses known validation data only and therefore does not require
    unknown labels during calibration.
    """
    scores_known = np.asarray(scores_known, dtype=float)
    predicted_classes = np.asarray(predicted_classes, dtype=int)
    if scores_known.ndim != 1 or predicted_classes.shape != scores_known.shape:
        raise ValueError("scores_known and predicted_classes must be matching 1-D arrays")
    if int(num_classes) <= 0:
        raise ValueError("num_classes must be positive")
    if float(shrinkage_kappa) < 0.0:
        raise ValueError("shrinkage_kappa must be non-negative")
    if np.any((predicted_classes < 0) | (predicted_classes >= int(num_classes))):
        raise ValueError("predicted_classes must be within [0, num_classes)")

    global_threshold = calibrate_threshold(scores_known, percentile)
    thresholds = np.full(int(num_classes), global_threshold, dtype=float)
    required_samples = max(int(min_samples), 1)
    kappa = float(shrinkage_kappa)
    for class_id in range(int(num_classes)):
        values = scores_known[predicted_classes == class_id]
        if len(values) < required_samples:
            continue
        class_threshold = np.percentile(values, percentile)
        weight = len(values) / (len(values) + kappa) if kappa > 0.0 else 1.0
        thresholds[class_id] = (
            weight * class_threshold + (1.0 - weight) * global_threshold
        )
    return thresholds


def _rank_normalize_numpy(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) <= 1:
        return np.ones_like(values)
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return (order + 1.0) / len(values)


def candidate_purification_score(
    outputs: Dict[str, np.ndarray],
    mode: str = "none",
    open_score: np.ndarray | None = None,
    candidate_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build a label-free ranking used only to clean the cluster candidate pool."""
    if mode == "none":
        return np.zeros(len(outputs["entropy"]), dtype=float)
    if mode == "head_uncertainty_weighted":
        return _rank_normalize_numpy(outputs["head_uncertainty"])
    if mode == "head_uncertainty_classwise":
        scores = np.asarray(outputs["head_uncertainty"], dtype=float)
        classes = np.asarray(outputs["logits"]).argmax(axis=1)
        result = np.zeros(len(scores), dtype=float)
        valid = (
            np.ones(len(scores), dtype=bool)
            if candidate_mask is None
            else np.asarray(candidate_mask, dtype=bool)
        )
        for class_id in np.unique(classes):
            indices = np.flatnonzero((classes == class_id) & valid)
            result[indices] = _rank_normalize_numpy(scores[indices])
        return result
    if mode == "open_score":
        if open_score is None:
            raise ValueError("open_score purification requires an open-set score")
        return _rank_normalize_numpy(open_score)
    if mode == "risk_diversity":
        if open_score is None:
            raise ValueError("risk_diversity purification requires an open-set score")
        # The score is used to seed and guide the diversity-aware selection.
        # The actual farthest-point selection is performed in
        # ``purify_candidate_mask`` where the feature vectors are available.
        return _rank_normalize_numpy(open_score)
    if mode == "entropy":
        return _rank_normalize_numpy(outputs["entropy"])
    if mode == "head_uncertainty":
        return _rank_normalize_numpy(outputs["head_uncertainty"])
    if mode == "uncertainty_consensus":
        components = [
            _rank_normalize_numpy(outputs["entropy"]),
            _rank_normalize_numpy(outputs["epistemic"]),
            _rank_normalize_numpy(outputs["head_uncertainty"]),
            _rank_normalize_numpy(1.0 - outputs["probs"].max(axis=1)),
        ]
        return np.mean(components, axis=0)
    if mode == "knn_support":
        if "knn_class_support" not in outputs:
            raise ValueError("knn_support purification requires labeled KNN feature-bank outputs")
        # High class-consensus among known neighbors is evidence that a
        # rejected sample may be a known-class false rejection.
        return 1.0 - np.asarray(outputs["knn_class_support"], dtype=float)
    if mode == "open_knn_support":
        if open_score is None or "knn_class_support" not in outputs:
            raise ValueError("open_knn_support requires open_score and labeled KNN outputs")
        return 0.5 * (
            _rank_normalize_numpy(open_score)
            + _rank_normalize_numpy(1.0 - outputs["knn_class_support"])
        )
    raise ValueError(f"Unsupported candidate purification mode: {mode}")


def evaluate_candidate_purification(
    outputs: Dict[str, np.ndarray],
    candidate_mask: np.ndarray,
    purified_mask: np.ndarray,
) -> dict:
    """Measure candidate-pool quality using known/unknown identity labels.

    Intended for the reserved open-validation split only; test labels must not
    be used to select purification rules or keep ratios.
    """
    known = np.asarray(outputs["is_known"], dtype=bool)
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    purified_mask = np.asarray(purified_mask, dtype=bool)

    def summarize(mask):
        count = int(mask.sum())
        unknown_count = int(np.sum(mask & ~known))
        return {
            "count": count,
            "unknown_precision": float(unknown_count / max(count, 1)),
            "unknown_recall": float(unknown_count / max(int((~known).sum()), 1)),
            "known_contamination": float(np.sum(mask & known) / max(count, 1)),
        }

    return {"before": summarize(candidate_mask), "after": summarize(purified_mask)}


def select_cluster_candidate_mask(
    outputs: Dict[str, np.ndarray],
    detector_candidate_mask: np.ndarray,
    mode: str = "detector",
) -> np.ndarray:
    """Choose a label-free candidate pool for clustering.

    Detection and novel-class clustering need not use the same ranking. The
    optional feature-rejector mode preserves the detector's candidate count,
    but re-ranks the complete unlabeled evaluation pool with the raw
    feature-rejector score. The default keeps thresholded detector candidates.
    """
    detector_candidate_mask = np.asarray(detector_candidate_mask, dtype=bool)
    if mode == "detector":
        return detector_candidate_mask
    if mode != "feature_rejector_rank":
        raise ValueError(f"Unsupported cluster candidate mode: {mode}")
    if "feature_rejector_score" not in outputs:
        raise ValueError(
            "feature_rejector_rank requires feature_rejector_score in outputs"
        )
    scores = np.asarray(outputs["feature_rejector_score"], dtype=float)
    if scores.shape != detector_candidate_mask.shape:
        raise ValueError("feature_rejector_score must align with detector candidates")
    count = int(detector_candidate_mask.sum())
    if count == 0:
        return np.zeros_like(detector_candidate_mask)
    if count == len(detector_candidate_mask):
        return np.ones_like(detector_candidate_mask)
    if not np.isfinite(scores).all():
        raise ValueError("feature_rejector_score contains non-finite values")
    order = np.argsort(scores, kind="stable")[::-1]
    selected = np.zeros_like(detector_candidate_mask)
    selected[order[:count]] = True
    return selected


def purify_candidate_mask(
    outputs: Dict[str, np.ndarray],
    candidate_mask: np.ndarray,
    mode: str = "none",
    keep_ratio: float = 1.0,
    open_score: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Select a label-free subset of rejected samples for clustering only."""
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    before_count = int(candidate_mask.sum())
    if mode in {"none", "head_uncertainty_weighted"} or before_count <= 1:
        return candidate_mask, {
            "mode": mode,
            "keep_ratio": 1.0,
            "before_count": before_count,
            "after_count": before_count,
            "removed_count": 0,
        }
    ratio = float(np.clip(keep_ratio, 0.0, 1.0))
    keep_count = min(before_count, max(2, int(np.ceil(before_count * ratio))))
    scores = candidate_purification_score(
        outputs, mode, open_score=open_score, candidate_mask=candidate_mask
    )
    indices = np.flatnonzero(candidate_mask)
    if mode == "risk_diversity":
        features = np.asarray(outputs.get("features"), dtype=np.float32)
        if features.ndim != 2 or len(features) != len(candidate_mask):
            raise ValueError(
                "risk_diversity purification requires one 2-D feature vector per sample"
            )
        candidate_features = features[indices]
        if not np.isfinite(candidate_features).all():
            raise ValueError("risk_diversity purification received non-finite features")
        norms = np.linalg.norm(candidate_features, axis=1, keepdims=True)
        normalized_features = candidate_features / np.maximum(norms, 1e-12)
        risk = np.asarray(scores[indices], dtype=float)

        # Seed with the highest-risk candidate, then balance risk and distance
        # from the already selected set.  This is a deterministic k-center-like
        # selection rule: it reduces redundant candidates while retaining the
        # detector's risk signal.  No labels or cluster assignments are used.
        selected_local = np.zeros(len(indices), dtype=bool)
        first = int(np.argmax(risk))
        selected_local[first] = True
        while int(selected_local.sum()) < keep_count:
            selected = np.flatnonzero(selected_local)
            similarities = normalized_features @ normalized_features[selected].T
            min_distance = 1.0 - np.max(similarities, axis=1)
            min_distance[selected_local] = -np.inf
            finite_distance = np.where(np.isfinite(min_distance), min_distance, 0.0)
            distance_component = np.clip(finite_distance / 2.0, 0.0, 1.0)
            utility = 0.5 * risk + 0.5 * distance_component
            utility[selected_local] = -np.inf
            next_local = int(np.argmax(utility))
            selected_local[next_local] = True
        selected_indices = indices[selected_local]
    else:
        order = np.argsort(scores[indices], kind="stable")[::-1]
        selected_indices = indices[order[:keep_count]]
    purified = np.zeros_like(candidate_mask)
    purified[selected_indices] = True
    return purified, {
        "mode": mode,
        "keep_ratio": float(keep_count / max(before_count, 1)),
        "before_count": before_count,
        "after_count": int(purified.sum()),
        "removed_count": before_count - int(purified.sum()),
    }


def candidate_purification_weights(
    outputs: Dict[str, np.ndarray],
    candidate_mask: np.ndarray,
    mode: str = "none",
) -> np.ndarray:
    """Return optional soft weights for clustering without removing samples.

    The weighted mode keeps the complete rejected candidate pool and only
    reduces the influence of samples with low uncertainty-head risk.  It is
    intentionally separate from hard purification so candidate recall can be
    measured without being changed by the weighting operation.
    """
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    weights = np.ones(len(candidate_mask), dtype=np.float32)
    if mode != "head_uncertainty_weighted" or not candidate_mask.any():
        return weights
    scores = _rank_normalize_numpy(outputs["head_uncertainty"])
    # Keep every candidate, but give high-risk candidates more influence.
    weights[candidate_mask] = 0.25 + 0.75 * scores[candidate_mask]
    return weights


def prepare_cluster_features(
    features: np.ndarray,
    use_pca: bool = False,
    pca_dim: int = 32,
    whiten: bool = True,
) -> np.ndarray:
    """Prepare features for clustering without using unknown labels."""
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or len(values) == 0:
        return values
    values = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    if use_pca and len(values) > 2 and values.shape[1] > 1:
        n_components = min(int(pca_dim), values.shape[1], len(values) - 1)
        if n_components >= 2:
            values = PCA(n_components=n_components, whiten=whiten, random_state=42).fit_transform(values)
            values = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    return values


def cluster_unknown_samples(
    features: np.ndarray,
    num_clusters: int,
    method: str = "kmeans",
    n_init: int = 10,
    random_state: int = 42,
    sample_weight: np.ndarray | None = None,
):
    """Cluster candidate unknown samples with a selectable label-free method."""
    values = np.asarray(features, dtype=np.float32)
    num_clusters = int(max(1, min(num_clusters, len(values))))
    if num_clusters == 1 or len(values) <= 1:
        return np.zeros(len(values), dtype=np.int64)
    if method == "kmeans":
        model = KMeans(
            n_clusters=num_clusters,
            n_init=max(1, int(n_init)),
            random_state=random_state,
        )
        model.fit(values, sample_weight=sample_weight)
        return model.labels_
    if sample_weight is not None and not np.allclose(sample_weight, 1.0):
        raise ValueError("sample_weight is currently supported only for kmeans clustering")
    if method == "agglomerative":
        return AgglomerativeClustering(n_clusters=num_clusters, linkage="ward").fit_predict(values)
    if method == "spectral":
        neighbors = max(1, min(10, len(values) - 1))
        return SpectralClustering(
            n_clusters=num_clusters,
            affinity="nearest_neighbors",
            n_neighbors=neighbors,
            assign_labels="kmeans",
            n_init=max(1, int(n_init)),
            random_state=random_state,
        ).fit_predict(values)
    raise ValueError(f"Unsupported cluster method: {method}")


def _scale_metric(values: list[float], higher_is_better: bool) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if not higher_is_better:
        array = -array
    if np.ptp(array) < 1e-12:
        return np.ones_like(array)
    return (array - array.min()) / (array.max() - array.min())


def evaluate_cluster_candidates(
    features: np.ndarray,
    max_clusters: int,
    method: str = "kmeans",
    selection: str = "silhouette",
    n_init: int = 10,
    stability_repeats: int = 5,
    random_state: int = 42,
    sample_weight: np.ndarray | None = None,
) -> tuple[int, list[dict]]:
    """Select K using only candidate-pool geometry and report diagnostics."""
    n = len(features)
    if n < 4:
        return max(1, n), []
    # Respect the configured search bound. A hidden cap of 20 silently made
    # larger novel-class counts impossible to recover.
    upper = min(int(max_clusters), n - 1)
    if upper < 2:
        return 1, []
    values = np.asarray(features, dtype=np.float32)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)
    if weights is not None and len(weights) != n:
        raise ValueError("sample_weight must align with clustering features")
    eval_values = values
    eval_indices = np.arange(n)
    if n > 2000:
        rng = np.random.default_rng(random_state)
        eval_indices = rng.choice(n, 2000, replace=False)
        eval_values = values[eval_indices]

    rows: list[dict] = []
    for k in range(2, upper + 1):
        labels = cluster_unknown_samples(
            values, k, method, n_init, random_state, sample_weight=weights
        )
        eval_labels = labels[eval_indices]
        if len(np.unique(eval_labels)) < 2:
            continue
        row = {
            "k": int(k),
            "silhouette": float(silhouette_score(eval_values, eval_labels)),
            "calinski_harabasz": float(calinski_harabasz_score(eval_values, eval_labels)),
            "davies_bouldin": float(davies_bouldin_score(eval_values, eval_labels)),
        }
        if selection == "gmm_bic":
            mixture = GaussianMixture(
                n_components=k,
                covariance_type="diag",
                reg_covar=1e-4,
                n_init=1,
                random_state=random_state,
            ).fit(eval_values)
            row["gmm_bic"] = float(mixture.bic(eval_values))
        if selection == "stability":
            repeat_labels = []
            for repeat in range(max(2, int(stability_repeats))):
                repeat_labels.append(
                    cluster_unknown_samples(
                        values,
                        k,
                        method,
                        n_init,
                        random_state + repeat + 1,
                        sample_weight=weights,
                    )[eval_indices]
                )
            stability_values = [
                normalized_mutual_info_score(repeat_labels[i], repeat_labels[j])
                for i in range(len(repeat_labels))
                for j in range(i + 1, len(repeat_labels))
            ]
            row["stability_nmi"] = float(np.mean(stability_values)) if stability_values else 1.0
        if selection == "bootstrap_stability":
            if method != "kmeans":
                raise ValueError(
                    "bootstrap_stability currently requires method='kmeans' "
                    "because bootstrap clusterers must predict the common eval set"
                )
            # Fit each candidate K on perturbed 80% subsets and compare the
            # resulting assignments on the same complete evaluation set. This
            # is a label-free perturbation-stability diagnostic; unlike the
            # legacy stability criterion above, it does not only vary the
            # KMeans initialization on the unchanged sample set.
            bootstrap_rng = np.random.default_rng(random_state + 10000 + int(k))
            bootstrap_labels = []
            sample_size = max(int(k) * 3, int(np.ceil(0.8 * len(eval_values))))
            sample_size = min(len(eval_values), sample_size)
            for repeat in range(max(3, int(stability_repeats))):
                subset = bootstrap_rng.choice(
                    len(eval_values), size=sample_size, replace=False
                )
                model = KMeans(
                    n_clusters=int(k),
                    n_init=max(1, int(n_init)),
                    random_state=random_state + 20000 + repeat,
                ).fit(
                    eval_values[subset],
                    sample_weight=None if weights is None else weights[eval_indices][subset],
                )
                bootstrap_labels.append(model.predict(eval_values))
            stability_values = [
                normalized_mutual_info_score(bootstrap_labels[i], bootstrap_labels[j])
                for i in range(len(bootstrap_labels))
                for j in range(i + 1, len(bootstrap_labels))
            ]
            row["bootstrap_stability_nmi"] = (
                float(np.mean(stability_values)) if stability_values else 1.0
            )
        rows.append(row)

    if not rows:
        return 1, []
    silhouette = _scale_metric([row["silhouette"] for row in rows], True)
    ch = _scale_metric([row["calinski_harabasz"] for row in rows], True)
    db = _scale_metric([row["davies_bouldin"] for row in rows], False)
    internal = 0.5 * silhouette + 0.25 * ch + 0.25 * db
    if selection == "silhouette":
        combined = silhouette
    elif selection == "stability":
        stability = np.asarray([row["stability_nmi"] for row in rows], dtype=float)
        combined = 0.5 * internal + 0.5 * stability
    elif selection == "bootstrap_stability":
        stability = np.asarray(
            [row["bootstrap_stability_nmi"] for row in rows], dtype=float
        )
        combined = 0.5 * internal + 0.5 * stability
    elif selection == "composite":
        combined = internal
    elif selection == "gmm_bic":
        combined = _scale_metric(
            [row["gmm_bic"] for row in rows], higher_is_better=False
        )
    else:
        raise ValueError(f"Unsupported cluster selection: {selection}")
    for row, internal_value, value in zip(rows, internal, combined):
        row["internal_score"] = float(internal_value)
        row["selection_score"] = float(value)
    best_index = int(np.argmax(combined))
    return int(rows[best_index]["k"]), rows


def estimate_num_clusters(
    features: np.ndarray,
    max_clusters: int,
    method: str = "kmeans",
    selection: str = "silhouette",
    n_init: int = 10,
    stability_repeats: int = 5,
):
    """Backward-compatible K estimator; diagnostics are available separately."""
    selected, _ = evaluate_cluster_candidates(
        features, max_clusters, method, selection, n_init, stability_repeats
    )
    return selected


K_FREE_AUTO_K_HEAD_FEATURES = frozenset(
    {"novel", "novel_pca", "unified", "unified_pca"}
)
K_FREE_AUTO_K_HEAD_SCORE_MODES = frozenset(
    {
        "novel_msp",
        "novel_entropy",
        "unified_novel_mass",
        "classwise_unified_novel_mass",
        "normalized_unified_novel_mass_entropy",
    }
)


def validate_k_free_auto_k_inputs(
    cluster_k: int | str,
    score_mode: str,
    cluster_feature: str,
    *,
    external_novel_head: bool = False,
    auto_calibrate_score: bool = False,
):
    """Reject novel-K-shaped signals from K-free Auto-K inputs."""
    if cluster_k != "auto":
        return
    if cluster_feature in K_FREE_AUTO_K_HEAD_FEATURES:
        raise ValueError(
            "K-free Auto-K cannot use novel/unified head probabilities as "
            "clustering features because the head output dimension may encode "
            "a preset novel-class count; use feature/projection/structure "
            "features instead"
        )
    if score_mode in K_FREE_AUTO_K_HEAD_SCORE_MODES:
        raise ValueError(
            "K-free Auto-K cannot use novel-head-derived score modes because "
            "their output dimension or unified novel mass may encode a preset "
            "novel-class count; use a known-only score"
        )
    if external_novel_head and (
        score_mode == "auto" or auto_calibrate_score
    ):
        raise ValueError(
            "K-free Auto-K cannot automatically select a discovery score "
            "while an external novel head is attached; it would allow a "
            "preset-K head to alter candidate-pool selection"
        )


def run_discovery(
    outputs: Dict[str, np.ndarray],
    threshold: float,
    num_novel: int | None = None,
    prototypes: np.ndarray | None = None,
    score_mode: str = "full",
    normalization: Dict[str, Dict[str, float]] | None = None,
    gaussian_stats: Dict[str, np.ndarray] | None = None,
    fusion_base_score: str = "normalized_entropy_min_class_knn",
    fusion_rejector_weight: float = 0.5,
    uncertainty_score_weight: float = 0.5,
    known_class_coarse_ids: Sequence[int] | None = None,
    cluster_k: int | str = "oracle",
    cluster_method: str = "kmeans",
    cluster_feature: str = "projection",
    cluster_selection: str = "silhouette",
    cluster_pca_dim: int = 32,
    cluster_normalize: bool = False,
    cluster_whiten: bool = True,
    cluster_n_init: int = 10,
    cluster_stability_repeats: int = 5,
    max_auto_clusters: int = 50,
    cluster_candidate_mode: str = "detector",
    candidate_purify: str = "none",
    candidate_keep_ratio: float = 1.0,
    enable_clustering: bool = True,
    score_override: np.ndarray | None = None,
    raw_score_override: np.ndarray | None = None,
    boundary_mask_override: np.ndarray | None = None,
):
    validate_k_free_auto_k_inputs(cluster_k, score_mode, cluster_feature)
    entropy = outputs["entropy"]
    epistemic = outputs["epistemic"]
    aleatoric = outputs["aleatoric"]
    computed_score, proto_dist = compute_open_score(
        outputs,
        prototypes=prototypes,
        score_mode=score_mode,
        normalization=normalization,
        gaussian_stats=gaussian_stats,
        fusion_base_score=fusion_base_score,
        fusion_rejector_weight=fusion_rejector_weight,
        uncertainty_score_weight=uncertainty_score_weight,
        known_class_coarse_ids=known_class_coarse_ids,
    )
    computed_score = np.asarray(computed_score, dtype=float).reshape(-1)
    raw_score = np.asarray(
        computed_score if raw_score_override is None else raw_score_override,
        dtype=float,
    ).reshape(-1)
    score = np.asarray(
        computed_score if score_override is None else score_override,
        dtype=float,
    ).reshape(-1)
    if len(score) != len(outputs["is_known"]):
        raise ValueError(
            "score_override must have one value per discovery sample: "
            f"got {len(score)} for {len(outputs['is_known'])} samples"
        )
    if len(raw_score) != len(score):
        raise ValueError(
            "raw_score_override must have the same length as score_override: "
            f"got {len(raw_score)} and {len(score)}"
        )
    if boundary_mask_override is None:
        boundary_mask = np.zeros(len(score), dtype=bool)
    else:
        boundary_mask = np.asarray(boundary_mask_override, dtype=bool).reshape(-1)
        if len(boundary_mask) != len(score):
            raise ValueError(
                "boundary_mask_override must have one value per discovery sample: "
                f"got {len(boundary_mask)} for {len(score)} scores"
            )
    proto_dist = np.zeros_like(score) if proto_dist is None else proto_dist
    mahalanobis_score_modes = {
        "mahalanobis",
        "mahalanobis_diag",
        "mahalanobis_shared",
        "entropy_mahalanobis",
        "entropy_mahalanobis_diag",
        "entropy_mahalanobis_shared",
        "normalized_entropy_mahalanobis",
        "normalized_entropy_mahalanobis_diag",
        "normalized_entropy_mahalanobis_shared",
        "relative_mahalanobis",
        "normalized_entropy_relative_mahalanobis",
    }
    if gaussian_stats is not None and score_mode in mahalanobis_score_modes:
        if score_mode in {"relative_mahalanobis", "normalized_entropy_relative_mahalanobis"}:
            mahalanobis = compute_relative_mahalanobis_distance(outputs["features"], gaussian_stats)
        else:
            mahalanobis = compute_mahalanobis_distance(outputs["features"], gaussian_stats)
    else:
        mahalanobis = np.zeros_like(score)
    known_mask = outputs["is_known"].astype(bool)
    open_labels = (~known_mask).astype(int)
    auroc = compute_auroc(open_labels, score)
    aupr = compute_aupr(open_labels, score)
    fpr95 = compute_fpr95(open_labels, score)
    pred_class = outputs["logits"].argmax(axis=1)
    threshold_values = np.asarray(threshold)
    if threshold_values.ndim == 0:
        sample_threshold = float(threshold_values)
        threshold_type = "global"
    elif threshold_values.ndim == 1 and len(threshold_values) > 0:
        sample_threshold = threshold_values[np.clip(pred_class, 0, len(threshold_values) - 1)]
        threshold_type = "class_conditional"
    else:
        raise ValueError("threshold must be a scalar or non-empty class threshold vector")
    pred_known = score <= sample_threshold
    open_confusion = open_set_confusion(known_mask, pred_known)
    true_labels = outputs["labels"]
    class_correct = pred_class == true_labels
    oscr = compute_oscr(known_mask, pred_known, class_correct, score)
    known_class_correct = int(np.sum(known_mask & pred_known & (pred_class == true_labels)))
    known_class_wrong = int(np.sum(known_mask & pred_known & (pred_class != true_labels)))
    known_class_correct_all = int(np.sum(known_mask & (pred_class == true_labels)))
    known_total = int(known_mask.sum())
    result = {
        "auroc": auroc,
        "aupr": aupr,
        "fpr95": fpr95,
        "oscr": oscr,
        # ``known_ratio`` is retained for compatibility with historical
        # reports; it is the overall accepted-sample fraction, not known
        # coverage.  Use the explicit name in new analyses.
        "overall_accept_rate": float(pred_known.mean()),
        "known_ratio": float(pred_known.mean()),
        "known_class_correct": known_class_correct,
        "known_class_wrong": known_class_wrong,
        "known_class_accuracy_after_accept": float(known_class_correct / max(known_class_correct + known_class_wrong, 1)),
        # This is the ordinary classifier accuracy over every known sample;
        # rejection is intentionally not counted as a classification error.
        "known_class_correct_all_known": known_class_correct_all,
        "known_class_accuracy_all_known": float(known_class_correct_all / max(known_total, 1)),
        # Keep the old diagnostic quantity under an explicit name.  It is the
        # fraction of all known samples that are both accepted and correct.
        "accepted_correct_fraction_of_all_known": float(known_class_correct / max(known_total, 1)),
        "threshold_type": threshold_type,
        "score_distribution": score_distribution_overlap(
            score, known_mask, threshold if threshold_values.ndim == 0 else None
        ),
    }
    result.update(open_confusion)
    if not enable_clustering:
        result.update(
            {
                "cluster_k": None,
                "cluster_method": cluster_method,
                "cluster_feature": cluster_feature,
                "cluster_selection": "skipped",
                "cluster_pca_dim": int(cluster_pca_dim),
                "cluster_normalized": bool(cluster_normalize or cluster_feature.endswith("_pca")),
                "cluster_n_init": int(cluster_n_init),
                "cluster_stability_repeats": int(cluster_stability_repeats),
                "cluster_diagnostics": [],
                "candidate_purify": candidate_purify,
                "candidate_keep_ratio": float(candidate_keep_ratio),
                "candidate_purification": {
                    "mode": candidate_purify,
                    "keep_ratio": 1.0,
                    "before_count": 0,
                    "after_count": 0,
                    "removed_count": 0,
                },
                "cluster_candidate_mode": cluster_candidate_mode,
                "clustering_skipped": True,
            }
        )
        detail = {
            "score": score,
            "raw_score": raw_score,
            "boundary_mask": boundary_mask,
            "score_mode": score_mode,
            "feature_norm": np.asarray(
                outputs.get("feature_norm", np.zeros_like(score)), dtype=float
            ),
            "entropy": entropy,
            "epistemic": epistemic,
            "aleatoric": aleatoric,
            "expected_entropy": outputs.get("expected_entropy", aleatoric),
            "head_uncertainty": outputs.get("head_uncertainty", aleatoric),
            "feature_rejector_score": np.asarray(
                outputs.get("feature_rejector_score", np.zeros_like(score)), dtype=float
            ),
            "known_support_score": np.asarray(
                outputs.get("known_support_score", np.zeros_like(score)), dtype=float
            ),
            "known_conformal_score": np.asarray(
                outputs.get("known_conformal_score", np.zeros_like(score)), dtype=float
            ),
            "proto_dist": proto_dist,
            "mahalanobis": mahalanobis,
            "odin_msp": np.asarray(outputs.get("odin_msp", np.zeros_like(score)), dtype=float),
            "react_energy": np.asarray(outputs.get("react_energy", np.zeros_like(score)), dtype=float),
            "knn_distance": np.asarray(outputs.get("knn_distance", np.zeros_like(score)), dtype=float),
            "knn_min_class_distance": np.asarray(
                outputs.get("knn_min_class_distance", np.zeros_like(score)), dtype=float
            ),
            "knn_min_class_relative_distance": np.asarray(
                outputs.get("knn_min_class_relative_distance", np.zeros_like(score)), dtype=float
            ),
            "vim_residual": np.asarray(outputs.get("vim_residual", np.zeros_like(score)), dtype=float),
            "pred_known": pred_known,
            "true_known": known_mask,
            "pred_class": pred_class,
            "true_label": true_labels,
            "raw_labels": outputs["raw_labels"],
            "pred_cluster": None,
            "cluster_k": None,
            "cluster_method": cluster_method,
            "cluster_feature": cluster_feature,
            "cluster_selection": "skipped",
            "cluster_diagnostics": [],
            "candidate_purify": candidate_purify,
            "candidate_keep_ratio": float(candidate_keep_ratio),
            "candidate_purification": {
                "mode": candidate_purify,
                "keep_ratio": float(candidate_keep_ratio),
                "before_count": int((~pred_known).sum()),
                "after_count": int((~pred_known).sum()),
                "removed_count": 0,
            },
            "cluster_candidate_mode": cluster_candidate_mode,
        }
        return result, score, pred_known, detail
    novel_mask = select_cluster_candidate_mask(
        outputs, ~pred_known, mode=cluster_candidate_mode
    )
    cluster_mask, purification = purify_candidate_mask(
        outputs,
        novel_mask,
        mode=candidate_purify,
        keep_ratio=candidate_keep_ratio,
        open_score=score,
    )
    cluster_weights = candidate_purification_weights(
        outputs, cluster_mask, mode=candidate_purify
    )
    selected_cluster_k = None
    selected_cluster_predictions = None
    cluster_diagnostics = []
    true_unknown_k = int(np.unique(outputs["raw_labels"][~known_mask]).size)
    if cluster_feature in {"projection", "projection_pca"}:
        raw_cluster_features = outputs.get("projections", outputs["features"])
    elif cluster_feature in {"feature", "feature_pca"}:
        raw_cluster_features = outputs["features"]
    elif cluster_feature in {"structure", "structure_pca"}:
        if "structure_features" not in outputs:
            raise ValueError(
                "structure clustering features require a model with "
                "structure_feature_dim > 0"
            )
        raw_cluster_features = outputs["structure_features"]
    elif cluster_feature in {"novel", "novel_pca"}:
        if "novel_probs" not in outputs:
            raise ValueError("novel clustering features require --novel-head-ckpt")
        raw_cluster_features = outputs["novel_probs"]
    elif cluster_feature in {"unified", "unified_pca"}:
        if "unified_probs" not in outputs:
            raise ValueError("unified clustering features require --novel-head-ckpt")
        raw_cluster_features = outputs["unified_probs"]
    else:
        raise ValueError(f"Unsupported cluster feature: {cluster_feature}")
    use_pca = cluster_feature.endswith("_pca")

    def prepare_subset(mask):
        values = np.asarray(raw_cluster_features[mask], dtype=np.float32)
        if len(values) == 0:
            return values
        if cluster_normalize or use_pca:
            return prepare_cluster_features(
                values,
                use_pca=use_pca,
                pca_dim=cluster_pca_dim,
                whiten=cluster_whiten,
            )
        return values

    def add_oracle_report(prefix, mask):
        labels = np.asarray(outputs["raw_labels"])[mask]
        if len(labels) < 2:
            return
        oracle_k = int(np.unique(labels).size)
        if oracle_k < 1:
            return
        features = prepare_subset(mask)
        predictions = cluster_unknown_samples(
            features,
            num_clusters=min(oracle_k, len(labels)),
            method=cluster_method,
            n_init=cluster_n_init,
        )
        result.update(
            {f"{prefix}_{key}": value for key, value in clustering_report(labels, predictions).items()}
        )

    add_oracle_report("cluster_all_unknown_oracle", ~known_mask)
    add_oracle_report("cluster_candidate_unknown_oracle", novel_mask & ~known_mask)
    # Auto-K is a label-free decision and must not be gated by the true novel
    # class count.  Keep the count only for the explicit oracle diagnostic.
    oracle_count_available = num_novel is not None and int(num_novel) > 0
    if cluster_k == "oracle" and num_novel is not None and int(num_novel) < 0:
        raise ValueError("num_novel must be non-negative when supplied")
    should_cluster = cluster_mask.sum() > 1 and (
        cluster_k != "oracle" or oracle_count_available
    )
    if should_cluster:
        raw_novel_features = np.asarray(raw_cluster_features[cluster_mask], dtype=np.float32)
        novel_features = (
            prepare_cluster_features(
                raw_novel_features,
                use_pca=use_pca,
                pca_dim=cluster_pca_dim,
                whiten=cluster_whiten,
            )
            if cluster_normalize or use_pca
            else raw_novel_features
        )
        novel_true = outputs["raw_labels"][cluster_mask]
        selected_cluster_k = (
            min(int(num_novel), len(novel_features))
            if cluster_k == "oracle"
            else None
        )
        if cluster_k != "oracle":
            selected_cluster_k, cluster_diagnostics = evaluate_cluster_candidates(
                novel_features,
                max_clusters=max_auto_clusters,
                method=cluster_method,
                selection=cluster_selection,
                n_init=cluster_n_init,
                stability_repeats=cluster_stability_repeats,
                sample_weight=cluster_weights[cluster_mask],
            )
        novel_pred = cluster_unknown_samples(
            novel_features,
            num_clusters=selected_cluster_k,
            method=cluster_method,
            n_init=cluster_n_init,
            sample_weight=cluster_weights[cluster_mask],
        )
        # Reuse this fit when serializing per-sample cluster assignments below.
        selected_cluster_predictions = novel_pred
        if len(np.unique(novel_pred)) > 0:
            result.update({f"cluster_{k}": v for k, v in clustering_report(novel_true, novel_pred).items()})
            true_unknown_candidates = (~known_mask)[cluster_mask]
            if true_unknown_candidates.sum() > 1:
                result.update(
                    {
                        f"cluster_unknown_only_{k}": v
                        for k, v in clustering_report(
                            novel_true[true_unknown_candidates],
                            novel_pred[true_unknown_candidates],
                        ).items()
                    }
                )
            result["cluster_candidate_count"] = int(len(novel_true))
            result["cluster_candidate_count_before_purification"] = purification["before_count"]
            result["cluster_candidate_removed_count"] = purification["removed_count"]
            true_unknown_before = int((~known_mask & novel_mask).sum())
            result["cluster_candidate_true_unknown_count_before_purification"] = true_unknown_before
            result["cluster_candidate_false_reject_count_before_purification"] = int(
                (known_mask & novel_mask).sum()
            )
            result["cluster_candidate_purity_before_purification"] = float(
                true_unknown_before / max(purification["before_count"], 1)
            )
            result["cluster_candidate_unknown_recall"] = float(
                true_unknown_candidates.sum() / max(true_unknown_before, 1)
            )
            result["cluster_true_unknown_count"] = int(true_unknown_candidates.sum())
            result["cluster_false_reject_count"] = int((~true_unknown_candidates).sum())
            result["cluster_candidate_purity"] = float(
                true_unknown_candidates.sum() / max(len(novel_true), 1)
            )
            result["cluster_true_k"] = true_unknown_k
            result["cluster_k_abs_error"] = abs(int(selected_cluster_k) - true_unknown_k)
    result.update(
        {
            "cluster_k": None if selected_cluster_k is None else int(selected_cluster_k),
            "cluster_method": cluster_method,
            "cluster_feature": cluster_feature,
            "cluster_selection": cluster_selection if cluster_k != "oracle" else "oracle",
            "cluster_pca_dim": int(cluster_pca_dim),
            "cluster_normalized": bool(cluster_normalize or cluster_feature.endswith("_pca")),
            "cluster_n_init": int(cluster_n_init),
            "cluster_stability_repeats": int(cluster_stability_repeats),
            "max_auto_clusters": int(max_auto_clusters),
            "cluster_diagnostics": cluster_diagnostics,
            "candidate_purify": candidate_purify,
            "candidate_keep_ratio": float(candidate_keep_ratio),
            "candidate_purification": purification,
        }
    )
    detail = {
        "score": score,
        "raw_score": raw_score,
        "boundary_mask": boundary_mask,
        "score_mode": score_mode,
        "feature_norm": np.asarray(
            outputs.get("feature_norm", np.zeros_like(score)), dtype=float
        ),
        "entropy": entropy,
        "epistemic": epistemic,
        "aleatoric": aleatoric,
        "expected_entropy": outputs.get("expected_entropy", aleatoric),
        "head_uncertainty": outputs.get("head_uncertainty", aleatoric),
        "feature_rejector_score": np.asarray(
            outputs.get("feature_rejector_score", np.zeros_like(score)), dtype=float
        ),
        "known_support_score": np.asarray(
            outputs.get("known_support_score", np.zeros_like(score)), dtype=float
        ),
        "known_conformal_score": np.asarray(
            outputs.get("known_conformal_score", np.zeros_like(score)), dtype=float
        ),
        "proto_dist": proto_dist,
        "mahalanobis": mahalanobis,
        "odin_msp": np.asarray(outputs.get("odin_msp", np.zeros_like(score)), dtype=float),
        "react_energy": np.asarray(outputs.get("react_energy", np.zeros_like(score)), dtype=float),
        "knn_distance": np.asarray(outputs.get("knn_distance", np.zeros_like(score)), dtype=float),
        "knn_min_class_distance": np.asarray(
            outputs.get("knn_min_class_distance", np.zeros_like(score)), dtype=float
        ),
        "knn_min_class_relative_distance": np.asarray(
            outputs.get("knn_min_class_relative_distance", np.zeros_like(score)), dtype=float
        ),
        "vim_residual": np.asarray(outputs.get("vim_residual", np.zeros_like(score)), dtype=float),
        "pred_known": pred_known,
        "true_known": known_mask,
        "pred_class": pred_class,
        "true_label": true_labels,
        "raw_labels": outputs["raw_labels"],
        "pred_cluster": None,
        "cluster_k": selected_cluster_k,
        "cluster_method": cluster_method,
        "cluster_feature": cluster_feature,
        "cluster_selection": cluster_selection,
        "cluster_diagnostics": cluster_diagnostics,
        "candidate_purify": candidate_purify,
        "candidate_keep_ratio": float(candidate_keep_ratio),
        "candidate_purification": purification,
        "cluster_candidate_mode": cluster_candidate_mode,
    }
    if should_cluster:
        pred_cluster = np.full(len(score), -1, dtype=np.int64)
        if selected_cluster_predictions is None:
            # Defensive fallback for an unusual short-candidate path.
            cluster_features = prepare_subset(cluster_mask)
            selected_cluster_predictions = cluster_unknown_samples(
                cluster_features,
                num_clusters=selected_cluster_k,
                method=cluster_method,
                n_init=cluster_n_init,
                sample_weight=cluster_weights[cluster_mask],
            )
        pred_cluster[cluster_mask] = selected_cluster_predictions
        detail["pred_cluster"] = pred_cluster
    return result, score, pred_known, detail
