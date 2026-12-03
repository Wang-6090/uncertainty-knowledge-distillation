from __future__ import annotations

import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from novel_discovery.student_training_state import (
    capture_rng_state,
    recipe_fingerprint,
    restore_rng_state,
    validate_resume_configuration,
    write_resume_state,
)


def _args(**updates):
    values = {
        "save_student_training_state": True,
        "resume_student_training_state": None,
        "known_only_student_data": True,
        "dataset": "cifar100",
        "num_workers": 0,
        "dedicated_student_loader_rng": True,
        "student_ema_decay": 0.0,
        "discovery_pool": None,
        "joint_discovery": False,
        "open_val_ratio": 0.0,
        "calibration_ratio": 0.0,
        "kd_mode": "standard",
        "checkpoint_selection": "known_acc",
        "alpha_kd": 1.0,
        "alpha_unc": 0.0,
        "paired_classification_views": False,
        "joint_prior_aware_assignments": False,
        "joint_pseudo_ema_target": False,
        "joint_novel_ema_weights": False,
        "mixup_alpha": 0.0,
        "epochs": 4,
        "work_dir": "run-a",
        "student_ckpt": "student.pt",
    }
    values.update(updates)
    return SimpleNamespace(**values)


def _make_run(seed=17):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    inputs = torch.arange(96, dtype=torch.float32).reshape(24, 4) / 96
    targets = (torch.arange(24) % 3).long()
    generator = torch.Generator(device="cpu").manual_seed(seed + 9)
    loader = DataLoader(
        TensorDataset(inputs, targets), batch_size=6, shuffle=True, generator=generator
    )
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.Dropout(0.25), torch.nn.Linear(8, 3)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    return model, optimizer, loader


def _fit_epochs(model, optimizer, loader, first, last):
    epoch_losses = []
    for _epoch in range(first, last):
        losses = []
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(features + torch.rand_like(features) * 0.01)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        epoch_losses.append(losses)
    return epoch_losses


def test_epoch_boundary_snapshot_replays_uninterrupted_cpu_trajectory(tmp_path):
    model_a, optim_a, loader_a = _make_run()
    losses_a = _fit_epochs(model_a, optim_a, loader_a, 0, 4)
    final_rng_a = capture_rng_state(loader_a.generator)

    model_b, optim_b, loader_b = _make_run()
    losses_b = _fit_epochs(model_b, optim_b, loader_b, 0, 2)
    state = {
        "student": copy.deepcopy(model_b.state_dict()),
        "optimizer": copy.deepcopy(optim_b.state_dict()),
        "rng": capture_rng_state(loader_b.generator),
    }
    path = tmp_path / "resume.pt"
    write_resume_state(path, state)
    reloaded = torch.load(path, map_location="cpu", weights_only=False)

    model_c, optim_c, loader_c = _make_run()
    model_c.load_state_dict(reloaded["student"])
    optim_c.load_state_dict(reloaded["optimizer"])
    restore_rng_state(reloaded["rng"], loader_c.generator)
    losses_c = _fit_epochs(model_c, optim_c, loader_c, 2, 4)

    assert losses_a == losses_b + losses_c
    for actual, expected in zip(model_c.state_dict().values(), model_a.state_dict().values()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for key, expected in optim_a.state_dict()["state"].items():
        actual = optim_c.state_dict()["state"][key]
        for state_key, expected_value in expected.items():
            if torch.is_tensor(expected_value):
                torch.testing.assert_close(actual[state_key], expected_value, rtol=0, atol=0)
            else:
                assert actual[state_key] == expected_value
    assert torch.equal(final_rng_a["loader_generator"], capture_rng_state(loader_c.generator)["loader_generator"])


def test_resume_recipe_fingerprint_allows_only_horizon_and_output_changes():
    original = _args()
    extended = _args(epochs=15, work_dir="run-b", student_ckpt="other.pt")
    assert recipe_fingerprint(original) == recipe_fingerprint(extended)
    assert recipe_fingerprint(original) != recipe_fingerprint(_args(alpha_kd=0.5))


@pytest.mark.parametrize(
    "updates",
    [
        {"num_workers": 2},
        {"dedicated_student_loader_rng": False},
        {"student_ema_decay": 0.99},
        {"alpha_centered_feat_kd": 0.1},
        {"checkpoint_selection": "open_auroc"},
        {"joint_discovery": True},
    ],
)
def test_resume_rejects_unsupported_training_state_configurations(updates):
    with pytest.raises(ValueError):
        validate_resume_configuration(_args(**updates))


def test_resume_rng_state_rejects_missing_components():
    generator = torch.Generator().manual_seed(2)
    with pytest.raises(ValueError, match="incomplete"):
        restore_rng_state({"torch_cpu": torch.get_rng_state()}, generator)
