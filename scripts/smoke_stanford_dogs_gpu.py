"""Real-data GPU smoke for the frozen Stanford Dogs four-arm pilot.

This script exists only to prove that the training-side plumbing works on the
local machine before any long run:

* it reads **training-side roles only** (teacher_fit / student_labeled /
  unlabeled_train_pool); selection and calibration labels are used solely for a
  shape check of the known-only metric loader, and ``final_evaluation`` is never
  constructed;
* it runs a couple of real batches through the *real* training functions
  (``train_one_epoch_teacher`` / ``train_one_epoch_student``) so the KD and
  NT-Xent code paths are exercised, not a stand-in;
* it saves no checkpoint, no optimizer state and no run directory;
* it reports input shape, two-view diversity, throughput, peak GPU memory,
  NaN/Inf status and the arm-difference summary.

Example:

    python scripts/smoke_stanford_dogs_gpu.py \
      --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST> \
      --audit-report <AUDIT_JSON> --seed 20261207 --device cuda \
      --output runs/dogs_pilot/gpu_smoke.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.models import build_model
from novel_discovery.pipeline import train_one_epoch_student, train_one_epoch_teacher
from novel_discovery.stanford_dogs import build_stanford_dogs_transforms
from novel_discovery.stanford_dogs_fingerprint import dataset_fingerprint
from novel_discovery.stanford_dogs_protocol import (
    StanfordDogsHiddenRoleDataset,
    StanfordDogsKnownRoleDataset,
    build_stanford_dogs_unlabeled_two_view_dataset,
    load_stanford_dogs_training_views,
)
from novel_discovery.stanford_dogs_recipe import (
    build_paired_recipe_template,
    paired_recipe_diff_summary,
)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _limited(dataset, limit: int, batch_size: int, shuffle: bool, workers: int):
    limit = min(limit, len(dataset))
    indices = list(range(limit))
    return DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        drop_last=False,
    )


def _finite(value) -> bool:
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(item) for item in value)
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--teacher-target-temperature", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    device = _device(args.device)
    if device.type != "cuda":
        raise SystemExit("this smoke is meant for the GPU; pass --device cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats(device)

    audit = json.loads(args.audit_report.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    pilot_c = manifest.get("protocol_id") == "dogs-four-arm-v1-pilot-c-tempcal"
    fingerprint_matches = (
        dataset_fingerprint(audit) == manifest["freeze_record"]["dataset_fingerprint"]
    )

    train_transform, eval_transform = build_stanford_dogs_transforms(224)
    views = load_stanford_dogs_training_views(
        args.data_root,
        args.manifest,
        train_transform=train_transform,
        evaluation_transform=eval_transform,
        require_teacher_temperature_fit=pilot_c,
    )

    report: dict = {
        "mode": "gpu_smoke",
        "training_started": False,
        "checkpoint_saved": False,
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "fingerprint_matches_manifest": fingerprint_matches,
        "teacher_target_temperature_exercised": args.teacher_target_temperature,
        "role_rows": {
            "teacher_fit": len(views.teacher_fit),
            "selection": len(views.selection),
            "calibration": len(views.calibration),
            "teacher_temperature_fit": (
                len(views.teacher_temperature_fit)
                if views.teacher_temperature_fit is not None else None
            ),
            "student_labeled": len(views.student_labeled),
            "student_hidden": len(views.student_hidden),
        },
        "hidden_view_has_targets": hasattr(views.student_hidden, "targets"),
        "hidden_view_has_labels": hasattr(views.student_hidden, "labels"),
    }

    # ---- two-view diversity on real images (no labels touched) -------------
    two_view = build_stanford_dogs_unlabeled_two_view_dataset(views)
    sample_count = min(64, len(two_view))
    identical_pairs = 0
    view_tensors = []
    for index in range(sample_count):
        view_a, view_b = two_view[index]
        view_tensors.append(tuple(view_a.shape))
        if torch.equal(view_a, view_b):
            identical_pairs += 1
    report["two_view"] = {
        "sampled_pairs": sample_count,
        "identical_pair_count": identical_pairs,
        "identical_pair_fraction": identical_pairs / max(sample_count, 1),
        "total_rows": len(two_view),
        "view_tensor_shape": list(view_tensors[0]) if view_tensors else None,
        "mean_abs_view_difference": float(
            sum(
                (two_view[i][0] - two_view[i][1]).abs().mean().item()
                for i in range(min(16, sample_count))
            )
            / max(min(16, sample_count), 1)
        ),
    }
    del view_tensors

    # ---- teacher forward/backward on real labeled batches -----------------
    fit_loader = _limited(
        StanfordDogsKnownRoleDataset(views.teacher_fit),
        args.batch_size * args.batches,
        args.batch_size,
        True,
        args.workers,
    )
    num_classes = len(views.known_classes)
    teacher = build_model(
        num_classes, backbone="resnet34", proj_dim=128, dropout=0.2, pretrained=False
    ).to(device)
    teacher_optimizer = torch.optim.AdamW(
        teacher.parameters(), lr=1e-3, weight_decay=1e-4
    )
    first_batch = next(iter(fit_loader))
    report["input_shape"] = list(first_batch[0].shape)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    teacher_stats = train_one_epoch_teacher(
        teacher, fit_loader, teacher_optimizer, device, alpha_unc=0.1
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    teacher_seconds = time.perf_counter() - start
    teacher_batches = len(fit_loader)
    report["teacher_smoke"] = {
        "batches": teacher_batches,
        "seconds": teacher_seconds,
        "images_per_second": args.batch_size * teacher_batches / teacher_seconds,
        "stats": teacher_stats,
        "finite": _finite(teacher_stats),
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / 2**20,
    }
    torch.cuda.reset_peak_memory_stats(device)

    # ---- student forward/backward with KD + two-view NT-Xent --------------
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    labeled_loader = _limited(
        StanfordDogsKnownRoleDataset(views.student_labeled),
        args.batch_size * args.batches,
        args.batch_size,
        True,
        args.workers,
    )
    discovery_loader = _limited(
        two_view, args.batch_size * args.batches, args.batch_size, True, args.workers
    )
    student = build_model(
        num_classes, backbone="resnet18", proj_dim=128, dropout=0.2, pretrained=False
    ).to(device)
    student_optimizer = torch.optim.AdamW(
        student.parameters(), lr=1e-3, weight_decay=1e-4
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    student_stats = train_one_epoch_student(
        student,
        teacher,
        labeled_loader,
        student_optimizer,
        device,
        alpha_unc=0.0,
        alpha_kd=1.0,
        alpha_supcon=0.0,
        alpha_proto=0.0,
        alpha_discovery=0.1,
        discovery_loss_mode="nt_xent",
        discovery_temperature=0.2,
        temperature=2.0,
        teacher_target_temperature=args.teacher_target_temperature,
        kd_mode="uncertainty",
        kd_uncertainty_source="mc_epistemic",
        kd_mc_samples=4,
        kd_logits_source="deterministic",
        uncertainty_weight_mode="mean_normalized",
        discovery_loader=discovery_loader,
        alpha_joint_discovery=0.0,
        alpha_joint_consistency=0.0,
        alpha_joint_balance=0.0,
        alpha_joint_information=0.0,
        alpha_joint_neighbor=0.0,
        alpha_joint_pseudo=0.0,
        alpha_joint_gate=0.0,
        alpha_joint_proto_repulsion=0.0,
        alpha_joint_known_ce=0.0,
        alpha_joint_memory_neighbor=0.0,
        alpha_joint_novel_margin=0.0,
        alpha_joint_known_consistency=0.0,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    student_seconds = time.perf_counter() - start
    report["student_smoke"] = {
        "labeled_batches": len(labeled_loader),
        "discovery_batches": len(discovery_loader),
        "seconds": student_seconds,
        "stats": student_stats,
        "finite": _finite(student_stats),
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / 2**20,
    }

    arms = build_paired_recipe_template(
        args.manifest,
        seed=args.seed,
        teacher_checkpoint="runs/dogs_pilot/teacher/teacher.pt",
        teacher_target_temperature=args.teacher_target_temperature,
    )
    report["arm_diff"] = paired_recipe_diff_summary(arms)
    report["residual_gpu_memory_mb"] = torch.cuda.memory_allocated(device) / 2**20

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
