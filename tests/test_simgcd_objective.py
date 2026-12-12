from pathlib import Path
import math
import sys

import pytest
import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from novel_discovery.simgcd_objective import SimGCDTwoViewObjective
from novel_discovery.losses import discovery_contrastive_loss, supervised_contrastive_loss


def make_inputs(batch=6, classes=9, dim=12, labeled=4):
    logits = torch.randn(batch * 2, classes, requires_grad=True)
    projections = torch.randn(batch * 2, dim, requires_grad=True)
    labels = torch.arange(batch, dtype=torch.long) % classes
    mask = torch.arange(batch) < labeled
    return logits, projections, labels, mask


def test_two_view_objective_returns_finite_components_and_gradients():
    objective = SimGCDTwoViewObjective(epochs=40)
    inputs = make_inputs()
    loss, components = objective(*inputs, epoch=12, return_components=True)

    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in components.values())
    loss.backward()
    assert inputs[0].grad is not None and torch.isfinite(inputs[0].grad).all()
    assert inputs[1].grad is not None and torch.isfinite(inputs[1].grad).all()
    assert inputs[0].grad.abs().sum() > 0
    assert inputs[1].grad.abs().sum() > 0


def test_component_composition_matches_reference_weighting():
    objective = SimGCDTwoViewObjective(
        epochs=4, sup_weight=0.35, me_max_weight=4.0,
        warmup_teacher_temp_epochs=4,
    )
    inputs = make_inputs(batch=4, classes=7, dim=8, labeled=3)
    loss, parts = objective(*inputs, epoch=2, return_components=True)
    expected = (
        (1 - 0.35) * parts["cluster"]
        + 0.35 * parts["supervised_ce"]
        + (1 - 0.35) * parts["unsupervised_contrastive"]
        + 0.35 * parts["supervised_contrastive"]
    )
    assert torch.allclose(loss, expected, atol=1e-7, rtol=1e-6)
    assert torch.allclose(
        parts["cluster"],
        parts["cross_view_distillation"] + 4.0 * parts["me_max"],
        atol=1e-7,
        rtol=1e-6,
    )


def test_loss_matches_direct_reference_formula():
    objective = SimGCDTwoViewObjective(
        epochs=8,
        sup_weight=0.35,
        me_max_weight=4.0,
        student_temp=0.1,
        warmup_teacher_temp=0.07,
        teacher_temp=0.04,
        warmup_teacher_temp_epochs=4,
        contrastive_temp=1.0,
        supcon_temp=0.07,
    )
    logits, projection, labels, mask = make_inputs(batch=5, classes=8, dim=11, labeled=4)
    epoch = 2
    actual = objective(logits, projection, labels, mask, epoch=epoch)

    logit_views = logits.chunk(2)
    projection_views = projection.chunk(2)
    teacher_temp = objective.teacher_temperature(epoch)
    teacher_views = F.softmax(logits.detach() / teacher_temp, dim=-1).chunk(2)
    student_log_views = F.log_softmax(logits / 0.1, dim=-1).chunk(2)
    distill = torch.stack([
        -(teacher_views[i] * student_log_views[j]).sum(dim=-1).mean()
        for i in range(2) for j in range(2) if i != j
    ]).mean()
    average_probs = F.softmax(logits / 0.1, dim=-1).mean(dim=0)
    # Equivalent stable form of the upstream -sum(log(p ** -p)) + log(K).
    me_max = math.log(float(logits.shape[1])) + (average_probs * average_probs.log()).sum()
    cluster = distill + 4.0 * me_max
    repeated_labels = torch.cat([labels[mask], labels[mask]])
    sup_ce = F.cross_entropy(
        torch.cat([view[mask] / 0.1 for view in logit_views]), repeated_labels
    )
    sup_proj = torch.cat([view[mask] for view in projection_views])
    supcon = supervised_contrastive_loss(sup_proj, repeated_labels, temperature=0.07)
    unsup = discovery_contrastive_loss(
        projection_views[0], projection_views[1], temperature=1.0
    )
    expected = 0.65 * cluster + 0.35 * sup_ce + 0.65 * unsup + 0.35 * supcon
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_no_labeled_rows_zero_supervised_terms_but_keeps_unlabeled_objective():
    objective = SimGCDTwoViewObjective(epochs=3, warmup_teacher_temp_epochs=3)
    logits, projections, labels, _ = make_inputs(batch=4, classes=7, dim=8, labeled=0)
    mask = torch.zeros_like(labels, dtype=torch.bool)
    loss, parts = objective(logits, projections, labels, mask, epoch=1, return_components=True)

    assert parts["supervised_ce"].item() == 0.0
    assert parts["supervised_contrastive"].item() == 0.0
    assert torch.isfinite(loss)
    assert parts["cluster"].item() > 0.0
    assert parts["unsupervised_contrastive"].item() > 0.0


def test_teacher_temperature_schedule_matches_linear_warmup_endpoints():
    objective = SimGCDTwoViewObjective(
        epochs=40,
        warmup_teacher_temp=0.07,
        teacher_temp=0.04,
        warmup_teacher_temp_epochs=30,
    )
    assert objective.teacher_temperature(0) == pytest.approx(0.07)
    assert objective.teacher_temperature(29) == pytest.approx(0.04)
    assert objective.teacher_temperature(30) == pytest.approx(0.04)
    with pytest.raises(ValueError, match="epoch"):
        objective.teacher_temperature(40)


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("odd_rows", "even row count"),
        ("short_labels", "class_labels"),
        ("float_mask", "dtype bool"),
        ("float_labels", "dtype long"),
    ],
)
def test_invalid_two_view_contracts_are_rejected(mutation, match):
    objective = SimGCDTwoViewObjective(epochs=3, warmup_teacher_temp_epochs=3)
    logits, projections, labels, mask = make_inputs(batch=4, classes=7, dim=8, labeled=2)
    if mutation == "odd_rows":
        logits, projections = logits[:-1], projections[:-1]
    elif mutation == "short_labels":
        labels = labels[:-1]
    elif mutation == "float_mask":
        mask = mask.float()
    elif mutation == "float_labels":
        labels = labels.float()
    with pytest.raises((TypeError, ValueError), match=match):
        objective(logits, projections, labels, mask, epoch=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"epochs": 4, "warmup_teacher_temp_epochs": 5},
        {"epochs": 4, "sup_weight": 1.1},
        {"epochs": 4, "student_temp": 0.0},
    ],
)
def test_invalid_objective_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SimGCDTwoViewObjective(**kwargs)
