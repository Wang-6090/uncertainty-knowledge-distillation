import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from scipy.io import savemat
import torch
from torch.utils.data import DataLoader

from novel_discovery.data import TwoViewDataset
from novel_discovery.stanford_dogs_protocol import (
    StanfordDogsHiddenRoleDataset,
    StanfordDogsKnownRoleDataset,
    build_stanford_dogs_unlabeled_two_view_dataset,
    load_stanford_dogs_training_views,
    load_stanford_dogs_final_evaluation_view,
    validate_training_manifest,
)
from scripts.inspect_stanford_dogs_training_protocol import summarize_training_protocol


def _dogs_root_and_manifest(root: Path, *, status: str = "frozen; test only") -> Path:
    classes = [f"n0000000{index}-breed{index}" for index in range(120)]
    image_root = root / "images" / "Images"
    list_root = root / "lists"
    rows = []
    for name in classes:
        (image_root / name).mkdir(parents=True)
    for class_id, name in enumerate(classes[:2]):
        for sample_id in range(1, 6 if class_id == 0 else 3):
            filename = f"{name.rsplit('-', 1)[0]}_{sample_id:04d}.jpg"
            Image.new("RGB", (6, 6), color=(class_id * 50, sample_id * 20, 60)).save(image_root / name / filename)
            rows.append(f"{name}/{filename}")
    list_root.mkdir(parents=True)
    array = np.asarray(rows, dtype=object).reshape(-1, 1)
    savemat(list_root / "train_list.mat", {"file_list": array, "labels": np.arange(1, len(rows) + 1).reshape(-1, 1)})
    savemat(list_root / "test_list.mat", {"file_list": array, "labels": np.arange(1, len(rows) + 1).reshape(-1, 1)})

    known, novel = classes[:2]
    paths = {name: [path for path in rows if path.startswith(name + "/")] for name in (known, novel)}
    payload = {
        "status": status,
        "candidate_split": {"known_classes": [known]},
        "known_roles": {"records": {
            "train": [{"image": paths[known][0]}, {"image": paths[known][1]}],
            "selection": [{"image": paths[known][2]}],
            "calibration": [{"image": paths[known][3]}],
            "teacher_temperature_fit": [{"image": paths[known][4], "known_target": 0}],
        }},
        "student_known_labeled": {"records": [{"image": paths[known][0], "known_target": 0}]},
        "unlabeled_train_pool": {"paths_only": True, "paths": [paths[known][1], paths[novel][0]]},
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path


def test_training_views_enforce_role_and_label_isolation(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path)
    views = load_stanford_dogs_training_views(tmp_path, manifest_path)

    assert len(views.teacher_fit) == 2
    assert len(views.selection) == 1
    assert len(views.calibration) == 1
    assert len(views.student_labeled) == 1
    assert len(views.student_hidden) == 2
    assert views.student_labeled[0][1] == 0
    assert not hasattr(views.student_hidden, "targets")
    assert not hasattr(views.student_hidden, "labels")
    assert views.teacher_temperature_fit is not None


def test_temperature_fit_role_requires_explicit_opt_in_and_returns_known_labels(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["known_roles"]["records"].pop("teacher_temperature_fit")
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="missing teacher_temperature_fit"):
        load_stanford_dogs_training_views(tmp_path, manifest_path, require_teacher_temperature_fit=True)

    payload["known_roles"]["records"]["teacher_temperature_fit"] = [
        {"image": "n00000000-breed0/n00000000_0005.jpg", "known_target": 0}
    ]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    views = load_stanford_dogs_training_views(
        tmp_path, manifest_path, require_teacher_temperature_fit=True
    )
    assert views.teacher_temperature_fit is not None
    assert len(views.teacher_temperature_fit) == 1
    assert views.teacher_temperature_fit[0][1] == 0


@pytest.mark.parametrize("bad_record", [
    {"image": "n00000001-breed1/breed1_0001.jpg", "known_target": 0},
    {"image": "n00000000-breed0/bad_target.jpg", "known_target": 1},
])
def test_temperature_fit_role_rejects_unknown_paths_and_wrong_targets(tmp_path, bad_record):
    manifest_path = _dogs_root_and_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["known_roles"]["records"]["teacher_temperature_fit"] = [bad_record]
    with pytest.raises(ValueError, match="teacher_temperature_fit"):
        validate_training_manifest(payload, require_teacher_temperature_fit=True)


def test_temperature_fit_role_must_be_disjoint_from_student_pool(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["unlabeled_train_pool"]["paths"].append(
        payload["known_roles"]["records"]["teacher_temperature_fit"][0]["image"]
    )
    with pytest.raises(ValueError, match="hidden pool overlaps"):
        validate_training_manifest(payload, require_teacher_temperature_fit=True)


def test_draft_manifest_is_rejected_by_default(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path, status="draft; no training authorized")
    with pytest.raises(ValueError, match="not frozen"):
        load_stanford_dogs_training_views(tmp_path, manifest_path)


def test_path_only_hidden_pool_is_supported_without_targets(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    views = load_stanford_dogs_training_views(tmp_path, manifest_path)
    assert len(views.student_hidden) == 2
    assert not hasattr(views.student_hidden, "targets")


def test_hidden_overlap_is_rejected(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["unlabeled_train_pool"]["paths"][0] = payload["student_known_labeled"]["records"][0]["image"]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="hidden pool overlaps"):
        load_stanford_dogs_training_views(tmp_path, manifest_path)


def test_hidden_role_rejects_explicit_label_metadata(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["unlabeled_train_pool"]["labels"] = [0, 1]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="label metadata"):
        load_stanford_dogs_training_views(tmp_path, manifest_path)


def test_pipeline_adapters_preserve_known_and_hidden_label_boundaries(tmp_path):
    views = load_stanford_dogs_training_views(tmp_path, _dogs_root_and_manifest(tmp_path))
    known = StanfordDogsKnownRoleDataset(views.student_labeled)
    hidden = StanfordDogsHiddenRoleDataset(views.student_hidden)

    _image, target, raw_target, is_known, source_index = known[0]
    assert (target, raw_target, is_known, source_index) == (0, 0, 1, 0)
    _image, target, raw_target, is_known, source_index = hidden[0]
    assert (target, raw_target, is_known, source_index) == (-1, -1, 0, 0)
    assert not hasattr(hidden.view, "targets")

    first_view, second_view = TwoViewDataset(hidden)[0]
    assert isinstance(first_view, Image.Image)
    assert isinstance(second_view, Image.Image)


def test_preflight_reports_only_training_side_readiness_facts(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path)
    report = summarize_training_protocol(tmp_path, manifest_path)
    assert report["known_classes"] == 1
    assert report["teacher_fit_rows"] == 2
    assert report["teacher_temperature_fit_rows"] == 1
    assert report["student_hidden_rows"] == 2
    assert report["hidden_view_has_targets"] is False
    assert report["hidden_view_has_labels"] is False
    assert "manifest_path" not in report
    assert report["read_only_preflight"] is True
    assert report["training_started"] is False


def test_final_evaluation_requires_explicit_release_and_frozen_manifest(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path, status="draft; no training authorized")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    known = payload["candidate_split"]["known_classes"][0]
    novel = next(name for name in [f"n0000000{index}-breed{index}" for index in range(120)] if name != known)
    payload["final_evaluation"] = {
        "paths_only": True,
        "role": "sealed",
        "paths": [f"{novel}/{novel.split('-')[0]}_0002.jpg"],
    }
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="sealed"):
        load_stanford_dogs_final_evaluation_view(tmp_path, manifest_path)
    with pytest.raises(ValueError, match="frozen manifest"):
        load_stanford_dogs_final_evaluation_view(tmp_path, manifest_path, release=True)

    payload["status"] = "frozen; post-training release only"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    evaluation = load_stanford_dogs_final_evaluation_view(tmp_path, manifest_path, release=True)
    assert len(evaluation) == 1
    assert evaluation.label_policy == "evaluation"


def test_final_evaluation_metadata_must_be_paths_only(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    known = payload["candidate_split"]["known_classes"][0]
    payload["final_evaluation"] = {
        "paths_only": True,
        "paths": [f"{known}/{known.split('-')[0]}_0001.jpg"],
        "labels": [0],
    }
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="final_evaluation must not contain label metadata"):
        load_stanford_dogs_training_views(tmp_path, manifest_path)


def test_final_evaluation_loader_enforces_paths_only_independently(tmp_path):
    manifest_path = _dogs_root_and_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    known = payload["candidate_split"]["known_classes"][0]
    payload["status"] = "frozen; post-training release only"
    payload["final_evaluation"] = {
        "paths": [f"{known}/{known.split('-')[0]}_0001.jpg"],
    }
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="must declare paths_only=true"):
        load_stanford_dogs_final_evaluation_view(tmp_path, manifest_path, release=True)


def test_pipeline_adapters_collate_known_and_hidden_batches_without_labels(tmp_path):
    transform = lambda image: torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)
    views = load_stanford_dogs_training_views(
        tmp_path, _dogs_root_and_manifest(tmp_path), train_transform=transform
    )
    known_batch = next(iter(DataLoader(StanfordDogsKnownRoleDataset(views.student_labeled), batch_size=1)))
    assert len(known_batch) == 5
    assert tuple(known_batch[0].shape) == (1, 3, 6, 6)
    assert known_batch[1].tolist() == [0]

    hidden_batch = next(iter(DataLoader(TwoViewDataset(StanfordDogsHiddenRoleDataset(views.student_hidden)), batch_size=2)))
    assert len(hidden_batch) == 2
    assert tuple(hidden_batch[0].shape) == (2, 3, 6, 6)
    assert tuple(hidden_batch[1].shape) == (2, 3, 6, 6)

    combined = build_stanford_dogs_unlabeled_two_view_dataset(views)
    combined_batch = next(iter(DataLoader(combined, batch_size=3, shuffle=False)))
    assert len(combined_batch) == 2
    assert tuple(combined_batch[0].shape) == (3, 3, 6, 6)
    assert tuple(combined_batch[1].shape) == (3, 3, 6, 6)
