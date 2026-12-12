from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from scipy.io import savemat

from novel_discovery.stanford_dogs import StanfordDogsImageView, build_stanford_dogs_transforms


def _make_tiny_dogs_root(root: Path) -> tuple[str, str]:
    classes = [f"n0000000{index}-breed{index}" for index in range(120)]
    image_root = root / "images" / "Images"
    list_root = root / "lists"
    for name in classes:
        (image_root / name).mkdir(parents=True)
    list_root.mkdir(parents=True)
    rows = []
    for name in classes[:2]:
        filename = f"{name.rsplit('-', 1)[0]}_0001.jpg"
        Image.new("RGB", (6, 6), color=(20, 40, 60)).save(image_root / name / filename)
        rows.append(f"{name}/{filename}")
    array = np.asarray(rows, dtype=object).reshape(-1, 1)
    labels = np.asarray([[1], [2]], dtype=np.uint8)
    savemat(list_root / "train_list.mat", {"file_list": array, "labels": labels})
    savemat(list_root / "test_list.mat", {"file_list": array, "labels": labels})
    return classes[0], classes[1]


def test_hidden_view_returns_only_images_and_has_no_target_metadata(tmp_path):
    known, novel = _make_tiny_dogs_root(tmp_path)
    dataset = StanfordDogsImageView(
        tmp_path, split="train", label_policy="hidden", known_classes=[known]
    )
    sample = dataset[1]
    assert isinstance(sample, Image.Image)
    assert sample.mode == "RGB"
    assert not hasattr(dataset, "targets")
    assert not hasattr(dataset, "labels")
    assert not hasattr(dataset, "_known_label_map") or dataset._known_label_map == {}


def test_known_train_view_filters_novel_rows_and_maps_labels_contiguously(tmp_path):
    known_a, novel = _make_tiny_dogs_root(tmp_path)
    dataset = StanfordDogsImageView(
        tmp_path,
        split="train",
        label_policy="known_train",
        known_classes=[novel, known_a],
    )
    assert len(dataset) == 2
    assert [dataset[index][1] for index in range(len(dataset))] == [0, 1]


def test_evaluation_labels_are_explicit_and_test_only(tmp_path):
    known, _novel = _make_tiny_dogs_root(tmp_path)
    dataset = StanfordDogsImageView(
        tmp_path, split="test", label_policy="evaluation", known_classes=[known]
    )
    assert [dataset[index][1] for index in range(len(dataset))] == [0, 1]
    with pytest.raises(ValueError, match="official test list"):
        StanfordDogsImageView(tmp_path, split="train", label_policy="evaluation")


def test_known_train_cannot_read_test_labels(tmp_path):
    known, _novel = _make_tiny_dogs_root(tmp_path)
    with pytest.raises(ValueError, match="official train list"):
        StanfordDogsImageView(
            tmp_path, split="test", label_policy="known_train", known_classes=[known]
        )


def test_explicit_manifest_paths_restrict_each_view_to_its_role(tmp_path):
    known, novel = _make_tiny_dogs_root(tmp_path)
    known_path = f"{known}/{known.rsplit('-', 1)[0]}_0001.jpg"
    novel_path = f"{novel}/{novel.rsplit('-', 1)[0]}_0001.jpg"
    hidden = StanfordDogsImageView(
        tmp_path,
        split="train",
        label_policy="hidden",
        paths=[novel_path],
    )
    assert len(hidden) == 1
    assert isinstance(hidden[0], Image.Image)

    labeled = StanfordDogsImageView(
        tmp_path,
        split="train",
        label_policy="known_train",
        known_classes=[known],
        paths=[known_path],
    )
    assert len(labeled) == 1
    assert labeled[0][1] == 0

    with pytest.raises(ValueError, match="subset of the selected official split"):
        StanfordDogsImageView(
            tmp_path,
            split="train",
            label_policy="hidden",
            paths=["not-listed/bad.jpg"],
        )


def test_full_frame_transform_preserves_aspect_ratio_and_is_deterministic_for_eval():
    from PIL import Image
    import torch

    train_transform, evaluation_transform = build_stanford_dogs_transforms(224)
    source = Image.new("RGB", (80, 40), color=(255, 0, 0))
    first = evaluation_transform(source)
    second = evaluation_transform(source)
    assert tuple(first.shape) == (3, 224, 224)
    assert torch.equal(first, second)
    # A 2:1 source is resized to 224x112 and padded top/bottom, not stretched
    # or center-cropped; the center row retains the source red channel.
    assert first[0, 112, 112] > first[1, 112, 112]
    assert torch.allclose(first[:, 10, 112], torch.zeros(3), atol=0.06)
    assert tuple(train_transform(source).shape) == (3, 224, 224)
