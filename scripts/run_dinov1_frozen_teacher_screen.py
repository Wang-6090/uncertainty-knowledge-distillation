"""Run the registered known-only DINO-v1 frozen-feature teacher screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import OpenSetCIFAR100, build_transforms, split_known_indices  # noqa: E402
from scripts.audit_known_class_neighborhood_quality import (  # noqa: E402
    neighborhood_metrics,
    ordered_neighbor_labels,
)
from scripts.audit_srd_scale_geometry import summarize as summarize_geometry  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402

DEFAULT_SEED = 2193
SEED = DEFAULT_SEED
TAG = ""
SPLIT = ROOT / "splits/semantic_hard/seed2193/cifar100_60_40_semantic_hard.json"
PROTOCOL = ROOT / "analysis" / "team_a_dinov1_frozen_teacher_screen_20261204_s2193_protocol.json"
REPORT = ROOT / "analysis" / "team_a_dinov1_frozen_teacher_screen_20261204_s2193.json"
CONTROL_DIR = ROOT / "runs" / "team_a_dinov1_frozen_teacher_screen_20261204_s2193_resnet34"
CANDIDATE_DIR = ROOT / "runs" / "team_a_dinov1_frozen_teacher_screen_20261204_s2193_dinov1"
DINO_SOURCE = Path(torch.hub.get_dir()) / "dino_pinned_7c446df5b9f45747937fb0d72314eb9f7b66930a"
DINO_WEIGHTS = Path(torch.hub.get_dir()) / "checkpoints/dino_deitsmall16_pretrain.pth"
DINO_WEIGHT_SHA256 = "1566d50496f27f52f07fea6094fa29b2fdd6fae89da65bdd3ebc3b24ef6b7eb7"
DINO_SOURCE_HASHES = {
    "hubconf.py": "fa80babf82c71d2123e23b05061eb1991a1fbc9877238f250b2a25023e910f72",
    "vision_transformer.py": "b1f998d5f49ab43666b9fc6d007c5f6540c3ead2e8645e144f74045f63ff44d7",
    "utils.py": "962a97e1acda1c986dfd921275325e4083f9016dddadcf018f1ccf03fa600eab",
    "LICENSE": "50e6751797c50dedd75ef1b8a0d9e42f5f8472e9fbce91f34718e9f97b0c780a",
}
RESNET34_WEIGHTS = ROOT / ".torch_cache/hub/checkpoints/resnet34-b627a593.pth"
RESNET34_WEIGHT_SHA256 = "B627A593BCBE140C234610266FE4F8AE95EA42FC881D091C9B6052E6B1D0590F"


def configure_seed(seed: int) -> None:
    """Point this fixed-protocol runner at a fresh, independently registered seed."""
    if seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    global SEED, TAG, SPLIT, PROTOCOL, REPORT, CONTROL_DIR, CANDIDATE_DIR
    SEED = int(seed)
    TAG = f"team_a_dinov1_frozen_teacher_screen_20261204_s{SEED}"
    SPLIT = ROOT / "splits" / "semantic_hard" / f"seed{SEED}" / "cifar100_60_40_semantic_hard.json"
    PROTOCOL = ROOT / "analysis" / f"{TAG}_protocol.json"
    REPORT = ROOT / "analysis" / f"{TAG}.json"
    CONTROL_DIR = ROOT / "runs" / f"{TAG}_resnet34"
    CANDIDATE_DIR = ROOT / "runs" / f"{TAG}_dinov1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_absent(*paths: Path) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing outputs: " + ", ".join(existing))


def candidate_gates(candidate: dict[str, Any], control: dict[str, Any]) -> dict[str, bool]:
    """Apply the registered inclusive one-split promotion thresholds."""
    eps = 1e-12
    return {
        "accuracy_improves_at_least_1pp": candidate["accuracy"] - control["accuracy"] >= 0.01 - eps,
        "nll_delta_at_most_0_02": candidate["nll"] - control["nll"] <= 0.02 + eps,
        "within_regression_at_most_0_02": (
            candidate["geometry"]["normalized_within_cosine_distance_mean"]
            - control["geometry"]["normalized_within_cosine_distance_mean"] <= 0.02 + eps
        ),
        "scatter_drop_at_most_0_02": (
            candidate["geometry"]["normalized_between_total_scatter_ratio"]
            - control["geometry"]["normalized_between_total_scatter_ratio"] >= -0.02 - eps
        ),
        "macro_purity_at_5_regression_at_most_0_02": (
            candidate["neighbors"]["macro_purity_at_5"]
            - control["neighbors"]["macro_purity_at_5"] >= -0.02 - eps
        ),
        "hit_at_5_regression_at_most_0_02": (
            candidate["neighbors"]["hit_at_5"] - control["neighbors"]["hit_at_5"] >= -0.02 - eps
        ),
    }


def validate_split_record(split: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Validate the complete registered 60/40 semantic-hard class partition."""
    known_classes = list(split.get("known_classes", []))
    novel_classes = list(split.get("novel_classes", []))
    all_classes = set(range(100))
    if (split.get("protocol") != "semantic_hard"
            or int(split.get("metadata", {}).get("seed", -1)) != SEED
            or len(known_classes) != 60 or len(set(known_classes)) != 60
            or len(novel_classes) != 40 or len(set(novel_classes)) != 40
            or set(known_classes) & set(novel_classes)
            or set(known_classes) | set(novel_classes) != all_classes):
        raise ValueError(f"split is not the registered semantic-hard CIFAR-100 60/40 seed {SEED}")
    return known_classes, novel_classes


def validate_protocol_record(record: dict[str, Any], provenance: dict[str, Any]) -> None:
    """Reject stale, mismatched, or incomplete protocol registrations."""
    if (record.get("status") != "registered_before_split_generation"
            or record.get("purpose") != "known-only DINO-v1 frozen-feature teacher package screen"
            or int(record.get("seed", -1)) != SEED
            or Path(record.get("split_path", "")) != SPLIT
            or record.get("known_train_samples") != 27000
            or record.get("known_validation_samples") != 3000
            or record.get("unknown_test_dataset_constructed") is not False
            or record.get("unknown_test_metrics_used_for_selection") is not False
            or record.get("provenance") != provenance):
        raise ValueError("protocol registration does not match this candidate and local provenance")
    if (record.get("candidate", {}).get("backbone") != "DINO-v1 ViT-S/16"
            or record["candidate"].get("frozen_backbone") is not True
            or record["candidate"].get("trainable_head") != "Linear(384, 60)"
            or record.get("control", {}).get("backbone") != "resnet34"
            or record.get("gate", {}).get("accuracy_delta_min") != 0.01):
        raise ValueError("protocol registration candidate, control, or promotion gate is incomplete")


def validate_known_dataset_metadata(
    raw_targets: list[int],
    allowed_indices: list[int],
    known_classes: list[int],
    known_to_idx: dict[int, int],
) -> None:
    """Check CIFAR train labels, class mapping, and known-only view without loading images."""
    if len(raw_targets) != 50000 or len(known_classes) != 60 or len(set(known_classes)) != 60:
        raise ValueError("expected 50,000 CIFAR train labels and 60 unique known classes")
    known_set = set(known_classes)
    expected_indices = [i for i, label in enumerate(raw_targets) if int(label) in known_set]
    if len(expected_indices) != 30000 or allowed_indices != expected_indices:
        raise ValueError("known-only dataset view does not exactly match the split's known classes")
    counts = {label: 0 for label in known_classes}
    mapped = {label: index for index, label in enumerate(known_classes)}
    if known_to_idx != mapped:
        raise ValueError("dataset known-label mapping differs from the split's class order")
    for raw_index in allowed_indices:
        raw_label = int(raw_targets[raw_index])
        if raw_label not in mapped:
            raise ValueError("unknown class entered the known-only dataset view")
        counts[raw_label] += 1
    if set(counts.values()) != {500}:
        raise ValueError("known CIFAR classes do not each have the expected 500 train images")


def smoke_test_dino(device: torch.device) -> dict[str, Any]:
    """Load the pinned official checkpoint and check finite CLS features."""
    model = torch.hub.load(str(DINO_SOURCE), "dino_vits16", source="local", pretrained=True)
    model = model.to(device).eval()
    with torch.inference_mode():
        features = model(torch.zeros(2, 3, 224, 224, device=device))
    if features.shape != (2, 384) or not bool(torch.isfinite(features).all()):
        raise RuntimeError(f"DINO synthetic smoke test returned invalid features: {tuple(features.shape)}")
    return {"device": str(device), "synthetic_input_shape": [2, 3, 224, 224],
            "feature_shape": list(features.shape), "finite": True}


def dino_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
    return transforms.Compose([
        transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def check_provenance() -> dict[str, Any]:
    if not DINO_SOURCE.is_dir() or not (DINO_SOURCE / "hubconf.py").is_file():
        raise FileNotFoundError(f"pinned local DINO source missing: {DINO_SOURCE}")
    source_hashes = {name: sha256(DINO_SOURCE / name) for name in DINO_SOURCE_HASHES}
    if source_hashes != DINO_SOURCE_HASHES:
        raise ValueError(f"pinned DINO source hash mismatch: {source_hashes}")
    if not DINO_WEIGHTS.is_file() or sha256(DINO_WEIGHTS) != DINO_WEIGHT_SHA256:
        raise ValueError("official DINO ViT-S/16 checkpoint missing or hash mismatch")
    if not RESNET34_WEIGHTS.is_file() or sha256(RESNET34_WEIGHTS).upper() != RESNET34_WEIGHT_SHA256:
        raise ValueError("official ResNet-34 torchvision checkpoint missing or hash mismatch")
    raw = ROOT / "data/cifar-100-python"
    if not (raw / "train").is_file() or not (raw / "meta").is_file():
        raise FileNotFoundError("local CIFAR-100 train/meta files are required; download disabled")
    return {
        "dino_source_commit": "7c446df5b9f45747937fb0d72314eb9f7b66930a",
        "dino_source_sha256": source_hashes,
        "dino_weights_path": str(DINO_WEIGHTS),
        "dino_weights_sha256": sha256(DINO_WEIGHTS),
        "resnet34_weights_path": str(RESNET34_WEIGHTS),
        "resnet34_weights_sha256": sha256(RESNET34_WEIGHTS).upper(),
    }


def register_protocol(device: str) -> dict[str, Any]:
    require_absent(SPLIT, CONTROL_DIR, CANDIDATE_DIR, PROTOCOL, REPORT)
    provenance = check_provenance()
    target_device = torch.device(
        "cuda" if device == "cuda" or (device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if target_device.type == "cuda" and torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise RuntimeError("less than 2 GiB free CUDA memory before DINO preflight")
    smoke_test = smoke_test_dino(target_device)
    record = {
        "purpose": "known-only DINO-v1 frozen-feature teacher package screen",
        "status": "registered_before_split_generation",
        "seed": SEED,
        "split_path": str(SPLIT),
        "known_train_samples": 27000,
        "known_validation_samples": 3000,
        "unknown_test_dataset_constructed": False,
        "unknown_test_metrics_used_for_selection": False,
        "device_request": device,
        "provenance": provenance,
        "dino_synthetic_smoke_test": smoke_test,
        "control": {
            "backbone": "resnet34", "weights": "torchvision ImageNet-1K DEFAULT",
            "image_size": 64, "transform_profile": "cifar", "batch_size": 64,
            "epochs": 15, "optimizer": "AdamW", "lr": 0.001,
            "weight_decay": 0.0001, "alpha_unc": 0.1,
            "teacher_ema_decay": 0.0, "paired_teacher_loader_rng": True,
        },
        "candidate": {
            "backbone": "DINO-v1 ViT-S/16", "frozen_backbone": True,
            "trainable_head": "Linear(384, 60)", "image_size": 224,
            "train_transform": "RandomResizedCrop(224)+RandomHorizontalFlip+ImageNet normalization",
            "validation_transform": "Resize(256, bicubic)+CenterCrop(224)+ImageNet normalization",
            "batch_size": 64, "epochs": 100, "optimizer": "SGD",
            "lr": 0.025, "lr_rule": "0.1 * global_batch_size / 256",
            "momentum": 0.9, "weight_decay": 0.0,
            "schedule": "CosineAnnealingLR to zero",
        },
        "only_comparison_factor": "complete model/preprocessing/training package; not an isolated backbone effect",
        "gate": {
            "accuracy_delta_min": 0.01, "nll_delta_max": 0.02,
            "within_distance_delta_max": 0.02, "scatter_ratio_delta_min": -0.02,
            "macro_purity_at_5_delta_min": -0.02, "hit_at_5_delta_min": -0.02,
        },
    }
    PROTOCOL.parent.mkdir(parents=True, exist_ok=True)
    PROTOCOL.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def capture_rng_state(loader_generator: torch.Generator) -> dict[str, Any]:
    """Capture all RNG streams that can affect the next complete data epoch."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "loader_generator": loader_generator.get_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any], loader_generator: torch.Generator) -> None:
    """Restore RNG streams after all model/optimizer objects have been created."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    loader_generator.set_state(state["loader_generator"])
    if "torch_cuda" in state:
        if not torch.cuda.is_available():
            raise RuntimeError("resume state contains CUDA RNG but CUDA is unavailable")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def make_dataset(root: Path, known_classes: list[int], transform):
    return OpenSetCIFAR100(
        str(root), known_classes, train=True, transform=transform,
        download=False, include_unknown=False,
    )


def make_loaders(root: Path, known_classes: list[int], seed: int, package: str):
    if package == "dino":
        train_transform, eval_transform = dino_transforms(True), dino_transforms(False)
    else:
        train_transform = build_transforms(64, train=True, profile="cifar")
        eval_transform = build_transforms(64, train=False, profile="cifar")
    train_full = make_dataset(root, known_classes, train_transform)
    val_full = make_dataset(root, known_classes, eval_transform)
    validate_known_dataset_metadata(
        train_full.base.targets, train_full.allowed_indices, known_classes, train_full.known_to_idx
    )
    validate_known_dataset_metadata(
        val_full.base.targets, val_full.allowed_indices, known_classes, val_full.known_to_idx
    )
    if train_full.base.targets != val_full.base.targets:
        raise ValueError("train and validation views do not share the same CIFAR train partition")
    train_indices, val_indices = split_known_indices(len(train_full), 0.1, seed)
    if (len(train_full), len(train_indices), len(val_indices)) != (30000, 27000, 3000):
        raise ValueError("known-only data count mismatch")
    if (set(train_indices) & set(val_indices)
            or set(train_indices) | set(val_indices) != set(range(len(train_full)))):
        raise ValueError("known train/validation indices overlap or fail to cover known rows")
    generator = torch.Generator(device="cpu").manual_seed(seed + 454545)
    common = {"num_workers": 4, "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(
        Subset(train_full, train_indices), batch_size=64, shuffle=True,
        generator=generator, **common,
    )
    val_loader = DataLoader(
        Subset(val_full, val_indices), batch_size=64, shuffle=False, **common,
    )
    return train_loader, val_loader, train_indices, val_indices


class DinoLinearClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        return {"features": features, "logits": self.head(features)}


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    count = correct = 0
    loss_sum = 0.0
    for images, labels, _raw, known, _indices in loader:
        if not bool(known.all()):
            raise ValueError("non-known row entered known-only validation")
        logits = model(images.to(device, non_blocking=True))["logits"].float()
        labels = labels.to(device, non_blocking=True)
        loss_sum += float(F.cross_entropy(logits, labels, reduction="sum").cpu())
        correct += int((logits.argmax(dim=1) == labels).sum().cpu())
        count += int(labels.numel())
    if count != 3000:
        raise ValueError(f"validation evaluated {count}, expected 3000")
    return {"accuracy": correct / count, "nll": loss_sum / count}


def run_dino_candidate(
    root: Path,
    known_classes: list[int],
    device: torch.device,
    *,
    split_sha256: str,
    resume: bool = False,
) -> Path:
    seed_everything(SEED)
    train_loader, val_loader, _, _ = make_loaders(root, known_classes, SEED, "dino")
    backbone = torch.hub.load(str(DINO_SOURCE), "dino_vits16", source="local", pretrained=True)
    backbone = backbone.to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    head = nn.Linear(384, 60).to(device)
    model = DinoLinearClassifier(backbone, head)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.025, momentum=0.9, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=0.0)
    signature = {
        "seed": SEED,
        "split_sha256": split_sha256,
        "known_classes": known_classes,
        "dino_weight_sha256": DINO_WEIGHT_SHA256,
        "epochs": 100,
        "optimizer": "SGD(lr=0.025,momentum=0.9,weight_decay=0)",
        "schedule": "CosineAnnealingLR(T_max=100,eta_min=0)",
        "batch_size": 64,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "resume_format": 1,
    }
    latest_path = CANDIDATE_DIR / "latest_training_state.pt"
    if resume:
        if not CANDIDATE_DIR.is_dir() or not latest_path.is_file():
            raise FileNotFoundError("resume requested but a complete-epoch DINO state is missing")
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if state.get("signature") != signature:
            raise ValueError("DINO resume state does not match this split and training protocol")
        head.load_state_dict(state["latest_head"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = list(state["history"])
        best_acc = float(state["best_acc"])
        best_epoch = int(state["best_epoch"])
        best_head = state["best_head"]
        start_epoch = int(state["completed_epoch"]) + 1
        if start_epoch > 101 or len(history) != start_epoch - 1:
            raise ValueError("DINO resume state has an invalid completed epoch/history length")
        if start_epoch <= 100:
            restore_rng_state(state["rng_state"], train_loader.generator)
    else:
        CANDIDATE_DIR.mkdir(parents=True, exist_ok=False)
        history = []
        best_acc, best_epoch, start_epoch = -1.0, 0, 1
        best_head = None
    for epoch in range(start_epoch, 101):
        model.train()
        backbone.eval()
        count, loss_sum = 0, 0.0
        for images, labels, _raw, known, _indices in train_loader:
            if not bool(known.all()):
                raise ValueError("non-known row entered DINO training")
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad():
                features = backbone(images)
            logits = head(features.float())
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * labels.numel()
            count += int(labels.numel())
        if count != 27000:
            raise ValueError(f"DINO epoch used {count}, expected 27000 known rows")
        scheduler.step()
        metrics = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_ce": loss_sum / count, **metrics,
               "lr": float(optimizer.param_groups[0]["lr"])}
        history.append(row)
        print(f"[DINO] epoch={epoch:03d} train_ce={row['train_ce']:.4f} "
              f"val_acc={row['accuracy']:.4f} val_nll={row['nll']:.4f}", flush=True)
        if metrics["accuracy"] > best_acc:
            best_acc, best_epoch = metrics["accuracy"], epoch
            best_head = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            temp = CANDIDATE_DIR / "linear_head.pt.tmp"
            torch.save({
                "head": best_head, "known_classes": known_classes,
                "seed": SEED, "best_epoch": best_epoch,
                "best_val_known_acc": best_acc, "history": history,
                "dino_weight_sha256": DINO_WEIGHT_SHA256,
            }, temp)
            temp.replace(CANDIDATE_DIR / "linear_head.pt")
        (CANDIDATE_DIR / "history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
        state = {
            "signature": signature,
            "completed_epoch": epoch,
            "latest_head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_acc": best_acc,
            "best_epoch": best_epoch,
            "best_head": best_head,
            "history": history,
            "rng_state": capture_rng_state(train_loader.generator),
        }
        temp_state = latest_path.with_suffix(".pt.tmp")
        torch.save(state, temp_state)
        temp_state.replace(latest_path)
    if best_epoch == 0:
        raise RuntimeError("DINO head did not produce a validation checkpoint")
    return CANDIDATE_DIR / "linear_head.pt"


@torch.inference_mode()
def extract(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    features, logits, labels, indices = [], [], [], []
    for images, mapped, _raw, known, sample_indices in loader:
        if not bool(known.all()):
            raise ValueError("non-known row entered frozen audit")
        output = model(images.to(device, non_blocking=True))
        features.append(output["features"].float().cpu())
        logits.append(output["logits"].float().cpu())
        labels.append(mapped.cpu())
        indices.append(sample_indices.cpu())
    return {
        "features": torch.cat(features), "logits": torch.cat(logits).numpy(),
        "labels": torch.cat(labels).numpy(), "indices": torch.cat(indices).numpy(),
    }


def raw_train_indices(known_dataset: OpenSetCIFAR100, subset_indices: list[int]) -> list[int]:
    return [int(known_dataset.allowed_indices[i]) for i in subset_indices]


def build_audit_loader(root: Path, known_classes: list[int], indices: list[int], package: str):
    if package == "dino":
        transform = dino_transforms(False)
    else:
        transform = build_transforms(64, train=False, profile="cifar")
    dataset = make_dataset(root, known_classes, transform)
    return DataLoader(Subset(dataset, indices), batch_size=64, shuffle=False,
                      num_workers=4, pin_memory=torch.cuda.is_available())


def audit(device: torch.device, known_classes: list[int], train_indices: list[int], val_indices: list[int]) -> dict[str, Any]:
    dino_backbone = torch.hub.load(str(DINO_SOURCE), "dino_vits16", source="local", pretrained=True)
    dino_payload = torch.load(CANDIDATE_DIR / "linear_head.pt", map_location="cpu", weights_only=False)
    if dino_payload["known_classes"] != known_classes or dino_payload["dino_weight_sha256"] != DINO_WEIGHT_SHA256:
        raise ValueError("DINO checkpoint provenance mismatch")
    dino_head = nn.Linear(384, 60)
    dino_head.load_state_dict(dino_payload["head"], strict=True)
    candidate = DinoLinearClassifier(dino_backbone, dino_head).to(device).eval()

    control_config, control_payload, control_model = load_teacher(
        CONTROL_DIR / "train_teacher_config.json", CONTROL_DIR / "teacher.pt", device
    )
    if (control_config.get("backbone") != "resnet34"
            or int(control_config.get("seed", -1)) != SEED
            or control_payload.get("known_classes") != known_classes
            or float(control_config.get("teacher_ema_decay", -1)) != 0.0):
        raise ValueError("ResNet-34 control provenance mismatch")

    results = {}
    identity_sets = {}
    for name, model, package in (
        ("control", control_model, "resnet"),
        ("candidate", candidate, "dino"),
    ):
        bank = extract(model, build_audit_loader(ROOT / "data", known_classes, train_indices, package), device)
        query = extract(model, build_audit_loader(ROOT / "data", known_classes, val_indices, package), device)
        if len(bank["labels"]) != 27000 or len(query["labels"]) != 3000:
            raise ValueError(f"{name} audit row count mismatch")
        if set(bank["indices"].tolist()) & set(query["indices"].tolist()):
            raise ValueError(f"{name} known-train/validation overlap")
        identity_sets[name] = {"bank": bank["indices"].tolist(), "query": query["indices"].tolist()}
        if not np.array_equal(bank["labels"], results.get("control_bank_labels", bank["labels"])):
            raise ValueError(f"{name} train mapped-label order mismatch")
        if not np.array_equal(query["labels"], results.get("control_query_labels", query["labels"])):
            raise ValueError(f"{name} validation mapped-label order mismatch")
        if name == "control":
            results["control_bank_labels"] = bank["labels"]
            results["control_query_labels"] = query["labels"]
        normalized_bank = F.normalize(bank["features"], dim=-1).numpy()
        normalized_query = F.normalize(query["features"], dim=-1).numpy()
        neighbor_labels = ordered_neighbor_labels(
            normalized_query, normalized_bank, bank["labels"], k=5, batch_size=64
        )
        logits = query["logits"].astype(np.float64)
        labels = query["labels"].astype(np.int64)
        shifted = logits - logits.max(axis=1, keepdims=True)
        logsum = np.log(np.exp(shifted).sum(axis=1))
        nll = float(np.mean(logsum - shifted[np.arange(len(labels)), labels]))
        results[name] = {
            "accuracy": float((logits.argmax(axis=1) == labels).mean()),
            "nll": nll,
            "geometry": summarize_geometry(query["features"], torch.as_tensor(query["labels"]), 60),
            "neighbors": neighborhood_metrics(neighbor_labels, query["labels"]),
        }
    if identity_sets["control"] != identity_sets["candidate"]:
        raise ValueError("teacher arms have mismatched sample identities")
    metrics = {name: results[name] for name in ("control", "candidate")}
    gates = candidate_gates(metrics["candidate"], metrics["control"])
    return {
        "purpose": "known-only DINO-v1 frozen-feature teacher candidate screen",
        "seed": SEED,
        "known_train_samples": 27000,
        "known_validation_samples": 3000,
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "sample_identity_and_mapped_label_match": True,
        "dino_best_epoch": dino_payload["best_epoch"],
        "dino_best_validation_accuracy": dino_payload["best_val_known_acc"],
        "dino_weight_sha256": DINO_WEIGHT_SHA256,
        "checkpoint_sha256": {
            "control": sha256(CONTROL_DIR / "teacher.pt"),
            "candidate": sha256(CANDIDATE_DIR / "linear_head.pt"),
        },
        "metrics": metrics,
        "candidate_minus_control": {
            "accuracy": metrics["candidate"]["accuracy"] - metrics["control"]["accuracy"],
            "nll": metrics["candidate"]["nll"] - metrics["control"]["nll"],
            "macro_purity_at_5": metrics["candidate"]["neighbors"]["macro_purity_at_5"] - metrics["control"]["neighbors"]["macro_purity_at_5"],
            "hit_at_5": metrics["candidate"]["neighbors"]["hit_at_5"] - metrics["control"]["neighbors"]["hit_at_5"],
        },
        "registered_gates": gates,
        "screen_pass": all(gates.values()),
    }


def run(device_name: str) -> dict[str, Any]:
    if not PROTOCOL.is_file():
        raise FileNotFoundError("protocol registration JSON must exist before split generation")
    require_absent(REPORT)
    provenance = check_provenance()
    protocol_record = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    validate_protocol_record(protocol_record, provenance)
    split_bytes = SPLIT.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    split = json.loads(split_bytes)
    known_classes, novel_classes = validate_split_record(split)
    device = torch.device("cuda" if device_name == "cuda" or
                          (device_name == "auto" and torch.cuda.is_available()) else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cuda" and torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise RuntimeError("less than 2 GiB free CUDA memory before training")

    control_checkpoint = CONTROL_DIR / "teacher.pt"
    control_config_path = CONTROL_DIR / "train_teacher_config.json"
    if CONTROL_DIR.exists() and not (control_checkpoint.is_file() and control_config_path.is_file()):
        raise FileExistsError("partial ResNet control directory exists; refusing to overwrite it")
    resume_dino = CANDIDATE_DIR.exists()
    if resume_dino and not (CANDIDATE_DIR / "latest_training_state.pt").is_file():
        raise FileExistsError(
            "DINO output exists without a complete-epoch resume state; refusing to restart or overwrite it"
        )

    control_command = [
        sys.executable, str(ROOT / "train.py"), "train_teacher",
        "--dataset", "cifar100", "--data-root", "data", "--split-path", str(SPLIT),
        "--num-known", "60", "--seed", str(SEED), "--image-size", "64",
        "--batch-size", "64", "--num-workers", "4", "--backbone", "resnet34",
        "--pretrained", "--transform-profile", "cifar", "--epochs", "15",
        "--lr", "0.001", "--weight-decay", "0.0001", "--alpha-unc", "0.1",
        "--teacher-ema-decay", "0", "--paired-teacher-loader-rng",
        "--known-only-teacher-data", "--work-dir", str(CONTROL_DIR),
        "--teacher-ckpt", str(CONTROL_DIR / "teacher.pt"), "--device", device_name,
    ]
    if not control_checkpoint.is_file():
        CONTROL_DIR.parent.mkdir(parents=True, exist_ok=True)
        print(f"[seed={SEED}] train registered ResNet-34 control", flush=True)
        subprocess.run(control_command, cwd=ROOT, check=True)
    else:
        print(f"[seed={SEED}] reuse completed registered ResNet-34 control", flush=True)
    print(f"[seed={SEED}] train or resume frozen DINO-v1 linear head", flush=True)
    run_dino_candidate(
        ROOT / "data", known_classes, device,
        split_sha256=split_sha, resume=resume_dino,
    )
    _, _, train_indices, val_indices = make_loaders(ROOT / "data", known_classes, SEED, "resnet")
    report = audit(device, known_classes, train_indices, val_indices)
    report["split_path"] = str(SPLIT)
    report["split_sha256"] = split_sha
    report["provenance"] = provenance
    report["protocol_sha256"] = sha256(PROTOCOL)
    report["control_command"] = control_command
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if REPORT.exists():
        raise FileExistsError(f"refusing to overwrite {REPORT}")
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "run"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    configure_seed(args.seed)
    if args.stage == "register":
        record = register_protocol(args.device)
        print(json.dumps({"status": record["status"], "protocol": str(PROTOCOL)}, indent=2))
    else:
        report = run(args.device)
        print(json.dumps({"screen_pass": report["screen_pass"],
                          "registered_gates": report["registered_gates"],
                          "report": str(REPORT)}, indent=2))


if __name__ == "__main__":
    main()
