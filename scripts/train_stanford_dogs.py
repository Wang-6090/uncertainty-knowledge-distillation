"""Train one Stanford Dogs teacher or one student arm from a frozen manifest.

This entry point intentionally has no discovery/evaluation command.  It only
reads the declared training-side roles and never constructs final evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import numbers
import random
import subprocess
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
from novel_discovery.stanford_dogs_fingerprint import verify_dataset_fingerprint
from novel_discovery.pipeline import train_one_epoch_student, train_one_epoch_teacher
from novel_discovery.teacher_temperature import evaluate_teacher_gate


def teacher_quality_gate(metrics: dict, num_classes: int) -> dict:
    """Reject only chance-level or numerically invalid known-only teachers.

    This is a minimal sanity gate, not a teacher performance target or research
    endpoint. It intentionally has no arbitrary absolute accuracy cutoff.
    """
    if num_classes < 2:
        raise ValueError("teacher gate requires at least two known classes")
    _require_finite_scalars("teacher gate metrics", metrics)
    gate = {
        "selection_accuracy_above_uniform": metrics["known_acc"] > 1.0 / num_classes,
        "selection_nll_below_uniform": metrics["known_nll"] < math.log(num_classes),
    }
    gate["passed"] = (
        gate["selection_accuracy_above_uniform"]
        and gate["selection_nll_below_uniform"]
    )
    return gate


def _require_finite_scalars(name: str, values: dict) -> None:
    """Stop instead of persisting a run with NaN/Inf scalar metrics."""
    for key, value in values.items():
        if isinstance(value, bool) or value is None or not isinstance(value, numbers.Real):
            continue
        if not math.isfinite(float(value)):
            raise FloatingPointError(f"{name}.{key} is non-finite: {value!r}")


def validate_teacher_checkpoint(teacher_blob: dict, *, manifest_sha256: str,
                                seed: int, known_classes: list[str],
                                protocol_id: str | None = None) -> None:
    """Reject a teacher that cannot be paired with this exact frozen run."""
    if teacher_blob.get("manifest_sha256") != manifest_sha256:
        raise ValueError("teacher checkpoint manifest digest does not match student recipe")
    if int(teacher_blob.get("seed", -1)) != int(seed):
        raise ValueError("teacher checkpoint seed does not match paired student seed")
    if not teacher_blob.get("teacher_gate", {}).get("passed", False):
        raise ValueError("teacher checkpoint did not pass the known-only quality gate")
    if teacher_blob.get("known_classes") != list(known_classes):
        raise ValueError("teacher checkpoint known classes do not match the frozen manifest")
    if protocol_id is not None and teacher_blob.get("protocol_id") != protocol_id:
        raise ValueError("teacher checkpoint protocol does not match the frozen manifest")
    temperature = float(teacher_blob.get("teacher_target_temperature", 1.0))
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("teacher checkpoint target temperature must be finite and positive")
    if protocol_id == "dogs-four-arm-v1-pilot-c-tempcal":
        gate = teacher_blob.get("temperature_gate")
        if not isinstance(gate, dict) or gate.get("gate_passed") is not True:
            raise ValueError("Pilot-C teacher checkpoint is missing a passed OOF temperature gate")
        final_fit = gate.get("final_temperature_fit")
        if not isinstance(final_fit, dict) or float(final_fit.get("temperature", 0.0)) != temperature:
            raise ValueError("Pilot-C checkpoint target temperature differs from its OOF gate record")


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


def _load_views(args, *, require_teacher_temperature_fit: bool = False):
    train_transform, eval_transform = build_stanford_dogs_transforms(224)
    return load_stanford_dogs_training_views(
        args.data_root,
        args.manifest,
        train_transform=train_transform,
        evaluation_transform=eval_transform,
        require_teacher_temperature_fit=require_teacher_temperature_fit,
    )


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def _runtime_metadata(device: torch.device) -> dict:
    """Capture enough environment provenance to compare team-member runs."""
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {
        "git_commit": revision,
        "git_worktree_dirty": dirty,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def _verify_audit_binding(manifest_path: Path, audit_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    fingerprint = verify_dataset_fingerprint(manifest, audit)
    return {
        "dataset_fingerprint": fingerprint,
        "local_audit_report_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
    }


def _validate_worker_count(num_workers: int, recipe: dict) -> None:
    expected = int(recipe["num_workers"])
    if int(num_workers) != expected:
        raise ValueError(
            f"num_workers={num_workers} differs from frozen recipe value {expected}"
        )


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
            if not torch.isfinite(logits).all():
                raise FloatingPointError("selection logits contain NaN or Inf")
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


def _known_logits(model, dataset, device, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    loader = _common_loader(dataset, batch_size=batch_size, shuffle=False, workers=0)
    logits, labels = [], []
    model.eval()
    with torch.no_grad():
        for images, targets, _raw, _known, _index in loader:
            output = model(images.to(device))["logits"].detach().to(dtype=torch.float64, device="cpu")
            if not torch.isfinite(output).all():
                raise FloatingPointError("known-role logits contain NaN or Inf")
            logits.append(output)
            labels.append(targets.to(dtype=torch.long, device="cpu"))
    if not logits:
        raise ValueError("known role is empty")
    return torch.cat(logits), torch.cat(labels)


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
    arms = build_paired_recipe_template(
        args.manifest, seed=args.seed, teacher_checkpoint=str(args.output / "teacher.pt"),
        teacher_epochs=args.teacher_epochs,
    )
    validate_paired_recipe(arms, expected_teacher_epochs=args.teacher_epochs)
    _validate_worker_count(args.num_workers, arms["ce"])
    dataset_binding = _verify_audit_binding(args.manifest, args.audit_report)
    _seed_everything(args.seed)
    manifest_payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    pilot_c = manifest_payload.get("protocol_id") == "dogs-four-arm-v1-pilot-c-tempcal"
    views = _load_views(args, require_teacher_temperature_fit=pilot_c)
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
    for epoch in range(args.teacher_epochs):
        train_stats = train_one_epoch_teacher(
            model,
            train_loader,
            optimizer,
            device,
            alpha_unc=0.1,
            uncertainty_target_mode="confidence",
            freeze_bn_stats=False,
        )
        _require_finite_scalars("teacher training stats", train_stats)
        metrics = _known_metrics(model, selection_loader, device, len(views.known_classes))
        _require_finite_scalars("teacher selection metrics", metrics)
        if metrics["known_rows"] <= 0:
            raise RuntimeError("teacher selection role produced no rows")
        history.append({"epoch": epoch + 1, "train": train_stats, "selection": metrics})
        _append_jsonl(args.output / "epoch_history.jsonl", history[-1])
        if best_metrics is None or metrics["known_acc"] > best_metrics["known_acc"]:
            best_metrics = metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save({"state_dict": best_state, "epoch": epoch + 1}, args.output / "best_partial.pt")
        print(json.dumps(history[-1], sort_keys=True), flush=True)
    if best_state is None or best_metrics is None:
        raise RuntimeError("teacher training produced no checkpoint candidate")
    model.load_state_dict(best_state)
    protocol_id = manifest_payload.get("protocol_id")
    temperature_gate = None
    if pilot_c:
        if views.teacher_temperature_fit is None:
            raise RuntimeError("Pilot-C requires a validated teacher_temperature_fit role")
        try:
            selection_logits, selection_labels = _known_logits(
                model, selection_data, device, batch_size=32
            )
            temperature_logits, temperature_labels = _known_logits(
                model, StanfordDogsKnownRoleDataset(views.teacher_temperature_fit),
                device, batch_size=32,
            )
            temperature_gate = evaluate_teacher_gate(
                selection_logits,
                selection_labels,
                temperature_logits,
                temperature_labels,
                expected_classes=len(views.known_classes),
                n_splits=3,
                random_state=42,
                temperature_bounds=(0.05, 20.0),
            )
        except Exception as error:
            _write_json_once(
                args.output / "temperature_gate_failure.json",
                {
                    "phase": "pilot_c_teacher_temperature_gate",
                    "protocol_id": protocol_id,
                    "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    "failure_type": type(error).__name__,
                    "failure_message": str(error),
                    "best_selection": best_metrics,
                    "runtime": _runtime_metadata(device),
                    "dataset_binding": dataset_binding,
                    "history": history,
                    "final_evaluation_accessed": False,
                    "student_training_authorized": False,
                },
            )
            raise RuntimeError("Pilot-C temperature gate failed; failure evidence was saved") from error
        teacher_gate = {
            "passed": temperature_gate["gate_passed"],
            "selection_accuracy_above_uniform": temperature_gate["selection_accuracy_passed"],
            "pooled_oof_temperature_scaled_nll_below_uniform": temperature_gate["oof_nll_passed"],
            "all_values_finite": temperature_gate["all_values_finite"],
            "all_temperature_fits_interior": temperature_gate["all_temperature_fits_interior"],
            "protocol_id": "dogs-four-arm-v1-pilot-c-tempcal",
        }
        teacher_target_temperature = (
            float(temperature_gate["final_temperature_fit"]["temperature"])
            if temperature_gate["gate_passed"] else 1.0
        )
    else:
        teacher_gate = teacher_quality_gate(best_metrics, len(views.known_classes))
        teacher_target_temperature = 1.0
    run_record = {
        "phase": "teacher",
        "seed": args.seed,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "teacher_recipe": arms["ce"]["teacher_recipe"],
        "runtime": _runtime_metadata(device),
        "dataset_binding": dataset_binding,
        "best_selection": best_metrics,
        "teacher_gate": teacher_gate,
        "temperature_gate": temperature_gate,
        "teacher_target_temperature": teacher_target_temperature,
        "protocol_id": protocol_id,
        "history": history,
        "final_evaluation_accessed": False,
    }
    torch.save(
        {
            "state_dict": best_state,
            "known_classes": list(views.known_classes),
            "teacher_gate": teacher_gate,
            "temperature_gate": temperature_gate,
            "teacher_target_temperature": teacher_target_temperature,
            "protocol_id": protocol_id,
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
    dataset_binding = _verify_audit_binding(args.manifest, args.audit_report)
    teacher_blob = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=False)
    teacher_target_temperature = float(teacher_blob.get("teacher_target_temperature", 1.0))
    arms = build_paired_recipe_template(
        args.manifest,
        seed=args.seed,
        teacher_checkpoint=str(args.teacher_checkpoint),
        teacher_epochs=args.teacher_epochs,
        teacher_target_temperature=teacher_target_temperature,
    )
    validate_paired_recipe(arms, expected_teacher_epochs=args.teacher_epochs)
    recipe = arms[args.arm]
    _validate_worker_count(args.num_workers, recipe)
    expected_manifest = recipe["manifest_sha256"]
    _seed_everything(int(recipe["student_init_seed"]))
    student_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    protocol_id = student_manifest.get("protocol_id", "dogs-four-arm-v1-pilot-b")
    pilot_c = protocol_id == "dogs-four-arm-v1-pilot-c-tempcal"
    views = _load_views(args, require_teacher_temperature_fit=pilot_c)
    validate_teacher_checkpoint(
        teacher_blob,
        manifest_sha256=expected_manifest,
        seed=args.seed,
        known_classes=list(views.known_classes),
        protocol_id=("dogs-four-arm-v1-pilot-c-tempcal" if pilot_c else None),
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
            teacher_target_temperature=float(recipe["teacher_target_temperature"]),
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
        _require_finite_scalars("student training stats", train_stats)
        metrics = _known_metrics(student, selection_loader, device, len(views.known_classes))
        _require_finite_scalars("student selection metrics", metrics)
        if metrics["known_rows"] <= 0:
            raise RuntimeError("student selection role produced no rows")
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
            "teacher_target_temperature": float(recipe["teacher_target_temperature"]),
            "protocol_id": protocol_id,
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
            "runtime": _runtime_metadata(device),
            "dataset_binding": dataset_binding,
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
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--teacher-epochs", type=int, default=12)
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
