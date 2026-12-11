from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import TensorDataset

import train


class _TinyStudent(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.encoder = nn.Linear(4, 5)
        self.encoder.out_dim = 5
        self.rejection_encoder = None
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(5, num_classes)

    def forward(self, values):
        return self.classifier(self.dropout(self.encoder(values)))


def test_fit_student_epoch_resume_matches_uninterrupted_tiny_known_only_run(tmp_path, monkeypatch):
    split_path = tmp_path / "split.json"
    split_path.write_text('{"known_classes":[0,1],"novel_classes":[2]}', encoding="utf-8")
    teacher_path = tmp_path / "teacher.pt"
    torch.save({"fixture": True}, teacher_path)
    features = torch.arange(96, dtype=torch.float32).reshape(24, 4) / 96
    labels = torch.arange(24).remainder(2).long()
    bundle = SimpleNamespace(
        train=TensorDataset(features[:16], labels[:16]),
        val=TensorDataset(features[16:], labels[16:]),
        open_val=None,
        discovery_pool=None,
        known_classes=[0, 1],
        novel_classes=[2],
    )

    monkeypatch.setattr(train, "build_known_only_student_bundle", lambda _args: bundle)
    monkeypatch.setattr(train, "build_model", lambda num_classes, **_kwargs: _TinyStudent(num_classes))
    monkeypatch.setattr(
        train,
        "build_encoder_optimizer_groups",
        lambda encoder, base_lr, layer_decay: [{"params": list(encoder.parameters()), "lr": base_lr}],
    )
    monkeypatch.setattr(train, "resolve_input_checkpoint", lambda _value, _work, _name: teacher_path)
    monkeypatch.setattr(train, "load_checkpoint", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(train, "evaluate_representation_geometry", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(train, "collect_prototypes", lambda *_args, **_kwargs: torch.zeros(2, 5))
    monkeypatch.setattr(
        train,
        "collect_diagonal_gaussian_stats",
        lambda *_args, **_kwargs: {"means": torch.zeros(2, 5), "variances": torch.ones(2, 5)},
    )

    def tiny_epoch(student, _teacher, loader, optimizer, _device, **_kwargs):
        student.train()
        losses = []
        for values, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = student(values + torch.rand_like(values) * 0.01)
            loss = nn.functional.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        return {"ce": sum(losses) / len(losses), "kd": 0.0}

    monkeypatch.setattr(train, "train_one_epoch_student", tiny_epoch)
    monkeypatch.setattr(
        train,
        "evaluate_classification",
        lambda model, loader, _device: {
            "known_acc": float(sum(1 for _ in loader)) / max(len(loader), 1),
            "nll": 0.0,
        },
    )

    def make_args(output_dir, epochs, *, resume=None):
        args = train.parse_args([
            "train_student", "--dataset", "cifar100", "--known-only-student-data",
            "--dedicated-student-loader-rng", "--save-student-training-state",
            "--num-workers", "0", "--num-known", "2", "--seed", "17",
            "--batch-size", "4", "--split-path", str(split_path),
            "--teacher-ckpt", str(teacher_path), "--work-dir", str(output_dir),
            "--student-ckpt", str(Path(output_dir) / "student.pt"),
            "--device", "cpu", "--epochs", str(epochs),
            "--alpha-unc", "0", "--alpha-supcon", "0",
            "--alpha-joint-discovery", "0", "--alpha-joint-consistency", "0",
            "--alpha-joint-balance", "0", "--alpha-joint-information", "0",
            "--alpha-joint-neighbor", "0", "--alpha-joint-known-ce", "0",
        ])
        args.resume_student_training_state = str(resume) if resume else None
        return args

    baseline_dir = tmp_path / "baseline"
    train.fit_student(make_args(baseline_dir, 2))
    baseline_history = json.loads((baseline_dir / "train_history.json").read_text(encoding="utf-8"))
    baseline_model = torch.load(baseline_dir / "student.pt", map_location="cpu", weights_only=False)["model"]

    resumed_dir = tmp_path / "resumed"
    train.fit_student(make_args(resumed_dir, 1))
    state_path = resumed_dir / "student_training_state.pt"
    train.fit_student(make_args(resumed_dir, 2, resume=state_path))
    resumed_history = json.loads((resumed_dir / "train_history.json").read_text(encoding="utf-8"))
    resumed_model = torch.load(resumed_dir / "student.pt", map_location="cpu", weights_only=False)["model"]

    assert baseline_history == resumed_history
    assert baseline_model.keys() == resumed_model.keys()
    for name in baseline_model:
        torch.testing.assert_close(baseline_model[name], resumed_model[name], rtol=0, atol=0)
