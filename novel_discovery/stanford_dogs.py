"""Isolated Stanford Dogs image views with explicit label-access policies."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Literal

from PIL import Image, ImageOps
from scipy.io import loadmat
from torch.utils.data import Dataset
from torchvision import transforms


LabelPolicy = Literal["hidden", "known_train", "evaluation"]

STANFORD_DOGS_INPUT_PROTOCOL = {
    "source": "full_image_no_annotation_bbox",
    "geometry": "aspect_preserving_resize_and_center_pad",
    "image_size": 224,
    "train_augmentation": ["random_horizontal_flip"],
    "evaluation_augmentation": [],
    "normalization": "imagenet_mean_std",
}


class _ResizeAndPadSquare:
    def __init__(self, size: int) -> None:
        self.size = int(size)
        if self.size <= 0:
            raise ValueError("image size must be positive")

    def __call__(self, image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        resized = ImageOps.contain(
            image,
            (self.size, self.size),
            method=Image.Resampling.BICUBIC,
        )
        # Padding color approximates ImageNet RGB mean; after normalization it
        # is close to zero and retains the entire uncropped source frame.
        canvas = Image.new("RGB", (self.size, self.size), color=(124, 116, 104))
        offset = ((self.size - resized.width) // 2, (self.size - resized.height) // 2)
        canvas.paste(resized, offset)
        return canvas


def build_stanford_dogs_transforms(image_size: int = 224):
    """Build paired full-frame transforms without using annotation boxes."""
    resize_and_pad = _ResizeAndPadSquare(image_size)
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    train_transform = transforms.Compose(
        [resize_and_pad, transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize]
    )
    evaluation_transform = transforms.Compose(
        [resize_and_pad, transforms.ToTensor(), normalize]
    )
    return train_transform, evaluation_transform


def _read_file_paths(list_path: Path) -> list[str]:
    data = loadmat(list_path)
    if "file_list" not in data:
        raise ValueError(f"{list_path} does not contain file_list")
    paths = []
    for cell in data["file_list"].reshape(-1):
        while getattr(cell, "dtype", None) == object:
            cell = cell.reshape(-1)[0]
        if hasattr(cell, "item"):
            cell = cell.item()
        normalized = PurePosixPath(str(cell).replace("\\", "/"))
        if normalized.is_absolute() or ".." in normalized.parts or len(normalized.parts) != 2:
            raise ValueError(f"unsafe or malformed official list path: {cell}")
        paths.append(normalized.as_posix())
    if not paths or len(paths) != len(set(paths)):
        raise ValueError(f"official list is empty or contains duplicate paths: {list_path}")
    return paths


class StanfordDogsImageView(Dataset):
    """Dataset facade that exposes labels only under an explicit policy.

    `hidden` returns only an image for every row, including known classes.
    `known_train` filters to known breeds and returns their contiguous IDs.
    `evaluation` is the only mode that returns global breed IDs, and is only
    allowed for the official test list.
    """

    def __init__(
        self,
        data_root: str | Path,
        *,
        split: Literal["train", "test"],
        label_policy: LabelPolicy,
        known_classes: list[str] | tuple[str, ...] | None = None,
        paths: Iterable[str] | None = None,
        transform: Callable[[Image.Image], Any] | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.label_policy = label_policy
        self.transform = transform
        self.images_root = self.data_root / "images" / "Images"
        self.list_path = self.data_root / "lists" / ("train_list.mat" if split == "train" else "test_list.mat")
        if not self.images_root.is_dir() or not self.list_path.is_file():
            raise FileNotFoundError(f"Stanford Dogs images or {split} list are missing under {self.data_root}")

        class_names = sorted(path.name for path in self.images_root.iterdir() if path.is_dir())
        if len(class_names) != 120:
            raise ValueError(f"expected 120 class folders, found {len(class_names)}")
        self._known_label_map: dict[str, int] = {}
        self._global_label_map: dict[str, int] = {}
        official_paths = _read_file_paths(self.list_path)
        if paths is not None:
            selected_paths = [PurePosixPath(path.replace("\\", "/")).as_posix() for path in paths]
            if len(selected_paths) != len(set(selected_paths)):
                raise ValueError("explicit dataset paths contain duplicates")
            if not set(selected_paths).issubset(official_paths):
                raise ValueError("explicit dataset paths must be a subset of the selected official split")
        else:
            selected_paths = official_paths

        if label_policy == "known_train":
            if split != "train":
                raise ValueError("known_train label policy is restricted to the official train list")
            if not known_classes:
                raise ValueError("known_classes are required for known_train")
            known = sorted(known_classes)
            if len(known) != len(set(known)) or not set(known).issubset(class_names):
                raise ValueError("known_classes must be unique Stanford Dogs class folder names")
            self._known_label_map = {name: index for index, name in enumerate(known)}
            selected_paths = [path for path in selected_paths if PurePosixPath(path).parts[0] in self._known_label_map]
            if not selected_paths:
                raise ValueError("known_train view contains no images")
        elif label_policy == "evaluation":
            if split != "test":
                raise ValueError("evaluation label policy is restricted to the official test list")
            self._global_label_map = {name: index for index, name in enumerate(class_names)}
        elif label_policy != "hidden":
            raise ValueError(f"unsupported label_policy: {label_policy}")

        self._paths = selected_paths
        # Do not keep target arrays or raw class metadata in the hidden view.

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> Any:
        relative_path = self._paths[index]
        image_path = self.images_root.joinpath(*PurePosixPath(relative_path).parts)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        if self.label_policy == "hidden":
            return image
        breed = PurePosixPath(relative_path).parts[0]
        if self.label_policy == "known_train":
            return image, self._known_label_map[breed]
        return image, self._global_label_map[breed]

