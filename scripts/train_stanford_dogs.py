"""Train one Stanford Dogs teacher or one student arm from a frozen manifest.

This entry point intentionally has no discovery/evaluation command.  It only
reads the declared training-side roles and never constructs final evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.models import build_model
from novel_discovery.stanford_dogs import build_stanford_dogs_transforms
from novel_discovery.stanford_dogs_protocol import (
    StanfordDogsKnownRoleDataset,
    build_stanford_dogs_unlabeled_two_view_dataset,
    load_stanford_dogs_training_views,
)
from novel_discovery.stanford_dogs_recipe import (
    ARMS,
    build_paired_recipe_template,
    validate_paired_recipe,
)
from novel_discovery.pipeline import train_one_epoch_student, train_one_epoch_teacher


TEACHER_MIN_SELECTION_ACC = 0.20


def teacher_quality_gate(metrics: dict, num_classes: int) -> dict:
    """Apply the frozen known-only gate; no novel/final statistic is accepted."""
    if num_classes < 2:
        raise ValueError("teacher gate requires at least two known classes")
    gate = {
        "selection_accuracy_min": TEACHER_MIN_SELECTION_ACC,
        "selection_accuracy_above_uniform": metrics["known_acc"] > 1.0 / num_classes,
        "selection_nll_below_uniform": metrics["known_nll"] < math.log(num_classes),
        "selection_classes_covered": metrics["selection_classes_covered"] == num_classes,
    }
    gate["passed"] = (
        metrics["known_acc"] >= TEACHER_MIN_SELECTION_ACC
        and gate["selection_accuracy_above_uniform"]
        and gate["selection_nll_below_uniform"]
        and gate["selection_classes_covered"]
    )
    return gate


def validate_teacher_checkpoint(teacher_blob: dict, *, manifest_sha256: str,
                                seed: int, known_classes: list[str]) -> None:
    """Reject a teacher that cannot be paired with this exact frozen run."""
    if teacher_blob.get("manifest_sha256") != manifest_sha256:
        raise ValueError("teacher checkpoint manifest digest does not match student recipe")
    if int(teacher_blob.get("seed", -1)) != int(seed):
        raise ValueError("teacher checkpoint seed does not match paired student seed")
    if not teacher_blob.get("teacher_gate", {}).get("passed", False):
        raise ValueError("teacher checkpoint did not pass the known-only quality gate")
    if teacher_blob.get("known_classes") != list(known_classes):
        raise ValueError("teacher checkpoint known classes do not match the frozen manifest")


class RepeatToLength(Dataset):
    """Cycle a labeled dataset to cover one full unlabeled-pool epoch."""

    def __init__(self, dataset: Dataset, length: int) -> None:
        if len(dataset) <= 0 or length < len(dataset):
            raise ValueError("repeat target must cover a non-empty source dataset")
        self.dataset = dataset
        self.length = int(length)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        return self.dataset[index % len(self.dataset)]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json_once(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()


def _load_views(args):
    train_transform, eval_transform = build_stanford_dogs_transforms(224)
    return load_stanford_dogs_training_views(
        args.data_root,
        args.manifest,
        train_transform=train_transform,
        evaluation_transform=eval_transform,
    )


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def _known_metrics(model, loader, device, num_classes: int) -> dict:
    model.eval()
    nll_sum = 0.0
    correct = 0
    total = 0
    class_counts = torch.zeros(num_classes, dtype=torch.long)
    bin_count = torch.zeros(15, dtype=torch.float64)
    bin_confidence = torch.zeros(15, dtype=torch.float64)
    bin_accuracy = torch.zeros(15, dtype=torch.float64)
    with torch.no_grad():
        for images, labels, _raw, _known, _index in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)["logits"]
            probabilities = logits.softmax(dim=1)
            confidence, prediction = probabilities.max(dim=1)
            nll_sum += float(torch.nn.functional.cross_entropy(logits, labels, reduction="sum"))
            correct += int(prediction.eq(labels).sum())
            total += int(labels.numel())
            class_counts += torch.bincount(labels.cpu(), minlength=num_classes)
            bins = torch.clamp((confidence * 15).long(), max=14)
            for bin_index in range(15):
                mask = bins == bin_index
                if mask.any():
                    bin_count[bin_index] += int(mask.sum())
                    bin_confidence[bin_index] += float(confidence[mask].sum())
                    bin_accuracy[bin_index] += float(prediction[mask].eq(labels[mask]).sum())
    ece = 0.0
    if total:
        nonempty = bin_count > 0
        average_confidence = bin_confidence[nonempty] / bin_count[nonempty]
        average_accuracy = bin_accuracy[nonempty] / bin_count[nonempty]
        ece = float(((average_confidence - average_accuracy).abs() * bin_count[nonempty]).sum() / total)
    return {
        "known_acc": correct / max(total, 1),
        "known_nll": nll_sum / max(total, 1),
        "known_ece_15": ece,
        "known_rows": total,
        "selection_classes_covered": int((class_counts > 0).sum()),
        "selection_class_min_rows": int(class_counts.min()),
        "selection_class_max_rows": int(class_counts.max()),
    }


def _common_loader(dataset, *, batch_size: int, shuffle: bool, workers: int):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def train_teacher(args) -> Path:
    if args.output.exists():
        raise FileExistsError("teacher output already exists; use a new run directory")
    _seed_everything(args.seed)
    views = _load_views(args)
    train_data = StanfordDogsKnownRoleDataset(views.teacher_fit)
    selection_data = StanfordDogsKnownRoleDataset(views.selection)
    train_loader = _common_loader(
        train_data, batch_size=32, shuffle=True, workers=args.num_workers
    )
    selection_loader = _common_loader(
        selection_data, batch_size=32, shuffle=False, workers=args.num_workers
    )
    device = _device(args.device)
    model = build_model(
        len(views.known_classes), backbone="resnet34", proj_dim=128,
        dropout=0.2, pretrained=False,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    args.output.mkdir(parents=True)
    best_state = None
    best_metrics = None
    history = []
    for epoch in range(12):
        train_stats = train_one_epoch_teacher(
            model,
            train_loader,
            optimizer,
            device,
            alpha_unc=0.1,
            uncertainty_target_mode="confidence",
            freeze_bn_stats=False,
        )
        metrics = _known_metrics(model, selection_loader, device, len(views.known_classes))
        history.append({"epoch": epoch + 1, "train": train_stats, "selection": metrics})
        _append_jsonl(args.output / "epoch_history.jsonl", history[-1])
        if best_metrics is None or metrics["known_acc"] > best_metrics["known_acc"]:
            best_metrics = metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save({"state_dict": best_state, "epoch": epoch + 1}, args.output / "best_partial.pt")
        print(json.dumps(history[-1], sort_keys=True), flush=True)
    if best_state is None or best_metrics is None:
        raise RuntimeError("teacher training produced no checkpoint candidate")
    teacher_gate = teacher_quality_gate(best_metrics, len(views.known_classes))
    run_record = {
        "phase": "teacher",
        "seed": args.seed,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "teacher_recipe": build_paired_recipe_template(
            args.manifest, seed=args.seed, teacher_checkpoint=str(args.output / "teacher.pt")
        )["ce"]["teacher_recipe"],
        "best_selection": best_metrics,
        "teacher_gate": teacher_gate,
        "history": history,
        "final_evaluation_accessed": False,
    }
    torch.save(
        {
            "state_dict": best_state,
            "known_classes": list(views.known_classes),
            "teacher_gate": teacher_gate,
            "seed": args.seed,
            "manifest_sha256": run_record["manifest_sha256"],
        },
        args.output / "teacher.pt",
    )
    _write_json_once(args.output / "teacher_record.json", run_record)
    if not teacher_gate["passed"]:
        raise RuntimeError("teacher checkpoint saved as failed evidence; student training is gated")
    return args.output / "teacher.pt"


def train_student_arm(args) -> Path:
    if args.arm not in ARMS:
        raise ValueError(f"unknown arm {args.arm!r}")
    if args.output.exists():
        raise FileExistsError("student output already exists; use a new run directory")
    arms = build_paired_recipe_template(
        args.manifest, seed=args.seed, teacher_checkpoint=str(args.teacher_checkpoint)
    )
    validate_paired_recipe(arms)
    recipe = arms[args.arm]
    teacher_blob = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=False)
    expected_manifest = recipe["manifest_sha256"]
    _seed_everything(int(recipe["student_init_seed"]))
    views = _load_views(args)
    validate_teacher_checkpoint(
        teacher_blob,
        manifest_sha256=expected_manifest,
        seed=args.seed,
        known_classes=list(views.known_classes),
    )
    labeled_data = StanfordDogsKnownRoleDataset(views.student_labeled)
    selection_data = StanfordDogsKnownRoleDataset(views.selection)
    discovery_data = build_stanford_dogs_unlabeled_two_view_dataset(views)
    batch_size = int(recipe["batch_size"])
    steps_per_epoch = math.ceil(len(discovery_data) / batch_size)
    repeated_labeled = RepeatToLength(labeled_data, steps_per_epoch * batch_size)
    labeled_loader = _common_loader(
        repeated_labeled, batch_size=batch_size, shuffle=True, workers=args.num_workers
    )
    discovery_loader = _common_loader(
        discovery_data, batch_size=batch_size, shuffle=True, workers=args.num_workers
    )
    selection_loader = _common_loader(
        selection_data, batch_size=batch_size, shuffle=False, workers=args.num_workers
    )
    device = _device(args.device)
    teacher = build_model(
        len(views.known_classes), backbone="resnet34", proj_dim=128,
        dropout=0.2, pretrained=False,
    ).to(device)
    teacher.load_state_dict(teacher_blob["state_dict"])
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    student = build_model(
        len(views.known_classes), backbone="resnet18", proj_dim=128,
        dropout=0.2, pretrained=False,
    ).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-4)
    args.output.mkdir(parents=True)
    best_state = None
    best_metrics = None
    history = []
    for epoch in range(20):
        train_stats = train_one_epoch_student(
            student,
            teacher,
            labeled_loader,
            optimizer,
            device,
            alpha_unc=0.0,
            alpha_kd=float(recipe["alpha_kd"]),
            alpha_supcon=0.0,
            alpha_proto=0.0,
            alpha_discovery=0.1,
            discovery_loss_mode="nt_xent",
            discovery_temperature=0.2,
            temperature=2.0,
            kd_mode=recipe["kd_mode"],
            kd_uncertainty_source=recipe["kd_uncertainty_source"],
            kd_mc_samples=4,
            kd_logits_source="deterministic",
            uncertainty_weight_mode="mean_normalized",
            discovery_loader=discovery_loader,
            # The legacy pipeline has active defaults for its joint-discovery
            # family. Keep every joint objective explicitly off for this
            # controlled CE/KD + NT-Xent experiment.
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
        metrics = _known_metrics(student, selection_loader, device, len(views.known_classes))
        history.append({
            "epoch": epoch + 1,
            "train": train_stats,
            "selection": metrics,
            "steps_per_epoch": steps_per_epoch,
            "known_rows_exposed": len(repeated_labeled),
            "two_view_rows": len(discovery_data),
        })
        _append_jsonl(args.output / "epoch_history.jsonl", history[-1])
        if best_metrics is None or metrics["known_acc"] > best_metrics["known_acc"]:
            best_metrics = metrics
            best_state = {key: value.detach().cpu().clone() for key, value in student.state_dict().items()}
            torch.save({"state_dict": best_state, "epoch": epoch + 1}, args.output / "best_partial.pt")
        print(json.dumps(history[-1], sort_keys=True), flush=True)
    if best_state is None or best_metrics is None:
        raise RuntimeError("student training produced no checkpoint candidate")
    torch.save(
        {
            "state_dict": best_state,
            "known_classes": list(views.known_classes),
            "arm": args.arm,
            "teacher_checkpoint_sha256": hashlib.sha256(args.teacher_checkpoint.read_bytes()).hexdigest(),
            "manifest_sha256": expected_manifest,
        },
        args.output / "student.pt",
    )
    _write_json_once(
        args.output / "student_record.json",
        {
            "phase": "student",
            "arm": args.arm,
            "recipe": recipe,
            "best_selection": best_metrics,
            "history": history,
            "final_evaluation_accessed": False,
        },
    )
    return args.output / "student.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("teacher", "student"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--execute",
        action="store_true",
        required=True,
        help="Explicitly authorize the requested local training phase.",
    )
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--arm", choices=sorted(ARMS))
    args = parser.parse_args()
    if args.phase == "teacher":
        path = train_teacher(args)
    else:
        if args.teacher_checkpoint is None or args.arm is None:
            parser.error("student phase requires --teacher-checkpoint and --arm")
        path = train_student_arm(args)
    print(path.resolve())


if __name__ == "__main__":
    main()
