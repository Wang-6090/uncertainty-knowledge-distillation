"""Manifest-gated Stanford Dogs training views.

This module deliberately constructs only pre-evaluation views.  It is not a
generic ImageFolder adapter: the manifest fixes the role of every path and the
hidden pool never exposes class labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import json
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from .stanford_dogs import StanfordDogsImageView


def _record_paths(records: Iterable[Any], field: str) -> list[str]:
    paths: list[str] = []
    for record in records:
        value = record.get(field) if isinstance(record, dict) else record
        if not isinstance(value, str) or not value:
            raise ValueError(f"manifest record is missing a non-empty {field!r} path")
        paths.append(value)
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("manifest role is empty or contains duplicate paths")
    return paths


def _disjoint(*roles: set[str]) -> bool:
    seen: set[str] = set()
    for role in roles:
        if seen & role:
            return False
        seen.update(role)
    return True


def _paths_only_role(payload: dict[str, Any], role: str) -> set[str]:
    """Validate a label-free path role and return its distinct sample paths."""
    if payload.get("paths_only") is not True:
        raise ValueError(f"{role} must declare paths_only=true")
    if "records" in payload:
        raise ValueError(f"{role} must not contain labeled records")
    prohibited = {"labels", "targets", "classes", "class_names", "novel_classes"}
    present = prohibited & set(payload)
    if present:
        raise ValueError(f"{role} must not contain label metadata: {sorted(present)!r}")
    return set(_record_paths(payload.get("paths", ()), "image"))


def _validate_known_label_records(
    records: Iterable[Any], known_classes: tuple[str, ...], role: str
) -> list[str]:
    """Validate paths and contiguous known targets for a labeled known role."""
    label_map = {name: index for index, name in enumerate(known_classes)}
    paths: list[str] = []
    counts: Counter[str] = Counter()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{role} records must contain image and known_target fields")
        image = record.get("image")
        target = record.get("known_target")
        if not isinstance(image, str) or not image:
            raise ValueError(f"{role} record is missing a non-empty image path")
        normalized = PurePosixPath(image.replace("\\", "/"))
        if normalized.is_absolute() or ".." in normalized.parts or len(normalized.parts) != 2:
            raise ValueError(f"{role} contains an unsafe or malformed image path")
        breed = normalized.parts[0]
        if breed not in label_map:
            raise ValueError(f"{role} contains a path outside the known classes")
        if isinstance(target, bool) or not isinstance(target, int) or target != label_map[breed]:
            raise ValueError(f"{role} known_target does not match the frozen known-class map")
        paths.append(image)
        counts[breed] += 1
    if not paths or len(paths) != len(set(paths)):
        raise ValueError(f"{role} is empty or contains duplicate paths")
    if set(counts) != set(known_classes):
        raise ValueError(f"{role} must cover every known class")
    if len(set(counts.values())) != 1:
        raise ValueError(f"{role} must have the same number of rows per known class")
    return paths


def validate_training_manifest(
    payload: dict[str, Any], *, require_teacher_temperature_fit: bool = False
) -> None:
    """Reject malformed training roles before building any dataset view.

    This checks only path and role metadata.  It deliberately does not load
    images or inspect final-evaluation labels.
    """
    roles = payload.get("known_roles", {}).get("records", {})
    try:
        fit = set(_record_paths(roles["train"], "image"))
        selection = set(_record_paths(roles["selection"], "image"))
        calibration = set(_record_paths(roles["calibration"], "image"))
        labeled = set(_record_paths(payload["student_known_labeled"]["records"], "image"))
        hidden = _paths_only_role(payload["unlabeled_train_pool"], "unlabeled_train_pool")
        known_classes = tuple(payload["candidate_split"]["known_classes"])
        temperature_records = roles.get("teacher_temperature_fit")
        if require_teacher_temperature_fit and temperature_records is None:
            raise ValueError("manifest is missing teacher_temperature_fit role")
        temperature_fit = (
            set(_validate_known_label_records(
                temperature_records, known_classes, "teacher_temperature_fit"
            ))
            if temperature_records is not None else set()
        )
    except (KeyError, TypeError) as error:
        raise ValueError("manifest is missing required training role metadata") from error

    if not _disjoint(fit, selection, calibration, temperature_fit):
        raise ValueError("teacher fit, selection, calibration, and temperature-fit roles overlap")
    if not labeled <= fit:
        raise ValueError("student labeled paths must be a subset of teacher fit")
    if hidden & (selection | calibration | temperature_fit | labeled):
        raise ValueError("hidden pool overlaps a reserved known role or labeled paths")
    if not fit - labeled <= hidden:
        raise ValueError("hidden pool must contain every unlabeled teacher-fit path")

    final = payload.get("final_evaluation")
    if final is not None:
        if not isinstance(final, dict):
            raise ValueError("final_evaluation must be an object")
        final_paths = _paths_only_role(final, "final_evaluation")
        if final_paths & (fit | selection | calibration | temperature_fit | labeled | hidden):
            raise ValueError("final evaluation paths overlap a training-side role")


@dataclass(frozen=True)
class StanfordDogsTrainingViews:
    """Label-access-separated datasets for a frozen Stanford Dogs protocol."""

    teacher_fit: StanfordDogsImageView
    selection: StanfordDogsImageView
    calibration: StanfordDogsImageView
    student_labeled: StanfordDogsImageView
    student_hidden: StanfordDogsImageView
    known_classes: tuple[str, ...]
    manifest_path: Path
    teacher_temperature_fit: StanfordDogsImageView | None = None


class StanfordDogsKnownRoleDataset(Dataset):
    """Adapt an explicitly labeled known-only view to the pipeline batch contract."""

    def __init__(self, view: StanfordDogsImageView) -> None:
        if view.label_policy != "known_train":
            raise ValueError("known role adapter requires a known_train view")
        self.view = view

    def __len__(self) -> int:
        return len(self.view)

    def __getitem__(self, index: int):
        image, target = self.view[index]
        target = int(target)
        return image, target, target, 1, int(index)


class StanfordDogsHiddenRoleDataset(Dataset):
    """Adapt a hidden view without deriving or returning any class target."""

    def __init__(self, view: StanfordDogsImageView) -> None:
        if view.label_policy != "hidden":
            raise ValueError("hidden role adapter requires a hidden view")
        self.view = view

    def __len__(self) -> int:
        return len(self.view)

    def __getitem__(self, index: int):
        image = self.view[index]
        # -1 is a sentinel, never a dataset-derived novel label.
        return image, -1, -1, 0, int(index)


def build_stanford_dogs_unlabeled_two_view_dataset(
    views: StanfordDogsTrainingViews,
) -> Dataset:
    """Combine labeled-known and hidden images for a label-free two-view loss.

    The returned `TwoViewDataset` emits only `(view_a, view_b)`. It discards
    the known target as well as the hidden sentinel before the training loss,
    so this view is suitable only for label-free representation objectives.
    The ordinary labeled student loader must use `student_labeled` separately.
    """
    from .data import TwoViewDataset

    role_union = ConcatDataset(
        [
            StanfordDogsKnownRoleDataset(views.student_labeled),
            StanfordDogsHiddenRoleDataset(views.student_hidden),
        ]
    )
    return TwoViewDataset(role_union)


def load_stanford_dogs_final_evaluation_view(data_root, manifest_path, *, release=False, transform=None):
    """Return labeled final-test data only after an explicit sealed release."""
    if not release:
        raise ValueError("final evaluation is sealed; pass release=True only after training is frozen")
    manifest_path = Path(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not str(payload.get("status", "")).lower().startswith("frozen"):
        raise ValueError("final evaluation requires a frozen manifest")
    validate_training_manifest(payload)
    final = payload.get("final_evaluation", {})
    paths = sorted(_paths_only_role(final, "final_evaluation"))
    return StanfordDogsImageView(data_root, split="test", label_policy="evaluation", paths=paths, transform=transform)


def load_stanford_dogs_training_views(
    data_root: str | Path,
    manifest_path: str | Path,
    *,
    train_transform: Callable[[Image.Image], Any] | None = None,
    evaluation_transform: Callable[[Image.Image], Any] | None = None,
    require_frozen: bool = True,
    require_teacher_temperature_fit: bool = False,
) -> StanfordDogsTrainingViews:
    """Load only training-side views from a role manifest.

    A draft manifest is rejected by default.  Evaluation rows and novel-class
    targets are intentionally not returned; final evaluation requires a
    separate, explicit implementation after its protocol has been frozen.
    """
    manifest_path = Path(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    status = str(payload.get("status", ""))
    if require_frozen and not status.lower().startswith("frozen"):
        raise ValueError("Stanford Dogs manifest is not frozen; training is not authorized")

    partition = payload.get("candidate_split")
    if not isinstance(partition, dict):
        raise ValueError("manifest is missing candidate_split")
    known_classes = tuple(partition.get("known_classes", ()))
    if not known_classes or len(known_classes) != len(set(known_classes)):
        raise ValueError("manifest known_classes must be non-empty and unique")

    known_roles = payload.get("known_roles")
    if not isinstance(known_roles, dict) or not isinstance(known_roles.get("records"), dict):
        raise ValueError("manifest is missing known role records")
    validate_training_manifest(
        payload, require_teacher_temperature_fit=require_teacher_temperature_fit
    )
    records = known_roles["records"]
    try:
        fit_paths = _record_paths(records["train"], "image")
        selection_paths = _record_paths(records["selection"], "image")
        calibration_paths = _record_paths(records["calibration"], "image")
        temperature_records = records.get("teacher_temperature_fit")
        temperature_fit_paths = (
            _record_paths(temperature_records, "image")
            if temperature_records is not None else None
        )
        labeled_paths = _record_paths(payload["student_known_labeled"]["records"], "image")
        hidden_paths = _record_paths(payload["unlabeled_train_pool"]["paths"], "image")
    except KeyError as error:
        raise ValueError(f"manifest is missing training role {error.args[0]!r}") from error

    root = Path(data_root)
    return StanfordDogsTrainingViews(
        teacher_fit=StanfordDogsImageView(
            root, split="train", label_policy="known_train", known_classes=known_classes,
            paths=fit_paths, transform=train_transform,
        ),
        selection=StanfordDogsImageView(
            root, split="train", label_policy="known_train", known_classes=known_classes,
            paths=selection_paths, transform=evaluation_transform,
        ),
        calibration=StanfordDogsImageView(
            root, split="train", label_policy="known_train", known_classes=known_classes,
            paths=calibration_paths, transform=evaluation_transform,
        ),
        student_labeled=StanfordDogsImageView(
            root, split="train", label_policy="known_train", known_classes=known_classes,
            paths=labeled_paths, transform=train_transform,
        ),
        student_hidden=StanfordDogsImageView(
            root, split="train", label_policy="hidden", paths=hidden_paths,
            transform=train_transform,
        ),
        known_classes=known_classes,
        manifest_path=manifest_path.resolve(),
        teacher_temperature_fit=(
            StanfordDogsImageView(
                root, split="train", label_policy="known_train", known_classes=known_classes,
                paths=temperature_fit_paths, transform=evaluation_transform,
            )
            if temperature_fit_paths is not None else None
        ),
    )
