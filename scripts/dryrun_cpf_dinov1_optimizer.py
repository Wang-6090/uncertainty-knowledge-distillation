"""One synthetic SGD step for the isolated CPF-DINOv1 feature adapter.

This is a local cache-only feasibility check. It refuses to run if the pinned
DINO source/checkpoint are absent or differ from the audited local files; it
never downloads weights or opens a dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from novel_discovery.cpf_vit_adapter import DinoCpfFeatureAdapter
from novel_discovery.cpf_views import TwoViewTransform, build_cpf_simgcd_transforms
from novel_discovery.simgcd_objective import SimGCDTwoViewObjective


DINO_REVISION = "7c446df5b9f45747937fb0d72314eb9f7b66930a"
DINO_CHECKPOINT_SHA256 = "bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e"
PINNED_SOURCE_FILES = {
    "hubconf.py": "fa80babf82c71d2123e23b05061eb1991a1fbc9877238f250b2a25023e910f72",
    "vision_transformer.py": "b1f998d5f49ab43666b9fc6d007c5f6540c3ead2e8645e144f74045f63ff44d7",
}


class SimGCDDiagnosticHead(nn.Module):
    """The upstream three-layer DINOHead shape, for synthetic dry-run only."""

    def __init__(self, in_dim: int = 768, out_dim: int = 100) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 2048),
            nn.GELU(),
            nn.Linear(2048, 2048),
            nn.GELU(),
            nn.Linear(2048, 256),
        )
        self.last_layer = nn.utils.weight_norm(nn.Linear(in_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1.0)
        self.last_layer.weight_g.requires_grad_(False)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projection = self.mlp(features)
        logits = self.last_layer(F.normalize(features, dim=-1))
        return projection, logits


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_source(torch_hub_dir: Path) -> Path:
    candidates = [
        torch_hub_dir / f"dino_pinned_{DINO_REVISION}",
        torch_hub_dir / f"facebookresearch_dino_{DINO_REVISION}",
    ]
    for candidate in candidates:
        if (candidate / "hubconf.py").is_file():
            return candidate
    raise FileNotFoundError(
        "Pinned DINO source is not cached. This dry-run is cache-only; "
        f"expected one of: {candidates}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size < 2:
        raise ValueError("batch-size must be at least 2")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    hub_dir = Path(torch.hub.get_dir())
    source = resolve_source(hub_dir)
    checkpoint = hub_dir / "checkpoints" / "dino_vitbase16_pretrain.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DINO checkpoint is not cached: {checkpoint}")
    source_hashes = {name: sha256(source / name) for name in PINNED_SOURCE_FILES}
    if source_hashes != PINNED_SOURCE_FILES:
        raise ValueError(f"cached DINO source hash mismatch: {source_hashes}")
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != DINO_CHECKPOINT_SHA256:
        raise ValueError(f"cached DINO checkpoint hash mismatch: {checkpoint_hash}")

    # source='local' and the preflight above ensure this does not fetch code or
    # weights. The official hubconf uses strict=True when loading the weights.
    backbone = torch.hub.load(
        str(source), "dino_vitb16", source="local", pretrained=True
    )
    adapter = DinoCpfFeatureAdapter(
        backbone,
        dim=768,
        use_cpf=True,
        num_primitives=16,
        num_heads=16,
        mlp_ratio=2.0,
        grad_from_block=11,
    ).to(device)
    control_adapter = DinoCpfFeatureAdapter(
        backbone,
        dim=768,
        use_cpf=False,
        grad_from_block=11,
    ).to(device)
    head = SimGCDDiagnosticHead().to(device)
    adapter.train()
    head.train()
    named_parameters = list(adapter.named_parameters()) + [
        (f"head.{name}", parameter) for name, parameter in head.named_parameters()
    ]
    regularized = [
        parameter
        for name, parameter in named_parameters
        if parameter.requires_grad and not name.endswith(".bias") and parameter.ndim > 1
    ]
    not_regularized = [
        parameter
        for name, parameter in named_parameters
        if parameter.requires_grad and (name.endswith(".bias") or parameter.ndim <= 1)
    ]
    trainable = regularized + not_regularized
    if not trainable:
        raise RuntimeError("no trainable parameters in the CPF dry-run")

    optimizer = torch.optim.SGD(
        [
            {"params": regularized, "weight_decay": 5e-5},
            {"params": not_regularized, "weight_decay": 0.0},
        ],
        lr=0.1,
        momentum=0.9,
    )
    train_transform, _ = build_cpf_simgcd_transforms(image_size=224)
    two_view_transform = TwoViewTransform(train_transform)
    synthetic_rng = np.random.default_rng(20261206)
    transformed_views = [[], []]
    for _ in range(args.batch_size):
        pixels = synthetic_rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        synthetic_image = Image.fromarray(pixels)
        first, second = two_view_transform(synthetic_image)
        transformed_views[0].append(first)
        transformed_views[1].append(second)
    view0 = torch.stack(transformed_views[0]).to(device)
    view1 = torch.stack(transformed_views[1]).to(device)
    images = torch.cat((view0, view1), dim=0)
    with torch.no_grad():
        control_features = control_adapter(images)
    labels = torch.arange(args.batch_size, device=device) % 100
    labeled_mask = torch.arange(args.batch_size, device=device) < max(1, args.batch_size // 2)
    objective = SimGCDTwoViewObjective(
        epochs=200,
        sup_weight=0.35,
        me_max_weight=4.0,
        student_temp=0.1,
        warmup_teacher_temp=0.07,
        teacher_temp=0.04,
        warmup_teacher_temp_epochs=30,
        contrastive_temp=1.0,
        supcon_temp=0.07,
    )
    watched_parameter = trainable[0]
    before = watched_parameter.detach().clone()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    features = adapter(images)
    projections, logits = head(features)
    loss, loss_components = objective(
        logits,
        projections,
        labels,
        labeled_mask,
        epoch=0,
        return_components=True,
    )
    if not torch.isfinite(loss):
        raise RuntimeError("synthetic loss is non-finite")
    loss.backward()
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable):
        raise RuntimeError("a trainable parameter has a missing or non-finite gradient")
    optimizer.step()
    if torch.equal(before, watched_parameter.detach()):
        raise RuntimeError("SGD did not update the watched trainable parameter")
    if not optimizer.state:
        raise RuntimeError("SGD momentum state was not initialized")
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise RuntimeError("optimizer state contains non-finite values")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
    else:
        peak_allocated = peak_reserved = None
    report = {
        "purpose": "synthetic CPF-DINOv1 upstream-view-transform/optimizer-state dry-run",
        "dino_revision": DINO_REVISION,
        "dino_source": str(source),
        "source_sha256": source_hashes,
        "checkpoint": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": checkpoint_hash,
        "device": str(device),
        "batch_size": args.batch_size,
        "image_shape": list(images.shape),
        "feature_shape": list(features.shape),
        "control_feature_shape": list(control_features.shape),
        "control_features_finite": bool(torch.isfinite(control_features).all()),
        "initial_cpf_control_feature_l2_mean": float(
            (features.detach() - control_features).norm(dim=-1).mean().cpu()
        ),
        "projection_shape": list(projections.shape),
        "logit_shape": list(logits.shape),
        "trainable_parameter_count": sum(p.numel() for p in trainable),
        "trainable_parameter_tensors": len(trainable),
        "optimizer_state_tensors": sum(
            1
            for state in optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        ),
        "loss": float(loss.detach().cpu()),
        "loss_components": {
            name: float(value.detach().cpu()) for name, value in loss_components.items()
        },
        "finite_forward_backward_and_sgd_step": True,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "limitations": [
            "synthetic images and labels only; no dataset or split opened",
            "one step with the upstream DINOHead shape and SimGCD loss composition",
            "two-view augmentation matches the pinned upstream transform; images remain synthetic",
            "not a full training run; omitted data-loader, evaluation, and scheduler state",
            "does not establish full-run throughput or method benefit",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
