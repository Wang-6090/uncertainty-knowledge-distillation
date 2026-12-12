"""Run the registered ResNet-34/50 known-only teacher screen on seed 2192."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from novel_discovery.data import OpenSetCIFAR100, build_transforms, split_known_indices  # noqa: E402

SEED = 2192
SPLIT = ROOT / "splits/semantic_hard/seed2192/cifar100_60_40_semantic_hard.json"
EXPECTED_SPLIT_SHA256 = "1385710C222A506D018485243FD733DBF0E82C982F02DCFED27C73E097B74214"
TAG = "team_a_resnet50_teacher_screen_20261203_s2192"
WEIGHTS = {
    "resnet34": ("resnet34-b627a593.pth", "https://download.pytorch.org/models/resnet34-b627a593.pth"),
    "resnet50": ("resnet50-11ad3fa6.pth", "https://download.pytorch.org/models/resnet50-11ad3fa6.pth"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def command_for(backbone: str, work_dir: Path, device: str) -> list[str]:
    return [
        sys.executable, str(ROOT / "train.py"), "train_teacher",
        "--dataset", "cifar100", "--data-root", "data", "--split-path", str(SPLIT),
        "--num-known", "60", "--seed", str(SEED), "--image-size", "64",
        "--batch-size", "64", "--num-workers", "4", "--backbone", backbone,
        "--pretrained", "--transform-profile", "cifar", "--epochs", "15",
        "--lr", "0.001", "--weight-decay", "0.0001", "--alpha-unc", "0.1",
        "--teacher-ema-decay", "0", "--paired-teacher-loader-rng",
        "--known-only-teacher-data", "--work-dir", str(work_dir),
        "--teacher-ckpt", str(work_dir / "teacher.pt"), "--device", device,
    ]


def build_record(device: str) -> dict[str, Any]:
    if not SPLIT.is_file():
        raise FileNotFoundError(SPLIT)
    split_sha = sha256(SPLIT)
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise ValueError("seed-2192 split hash mismatch")
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    if (split.get("protocol") != "semantic_hard"
            or int(split.get("metadata", {}).get("seed", -1)) != SEED
            or len(split.get("known_classes", [])) != 60
            or len(split.get("novel_classes", [])) != 40
            or set(split["known_classes"]) & set(split["novel_classes"])):
        raise ValueError("seed-2192 split is not a disjoint semantic-hard 60/40 split")

    raw_data = ROOT / "data/cifar-100-python"
    if not (raw_data / "train").is_file() or not (raw_data / "meta").is_file():
        raise FileNotFoundError("local CIFAR-100 train/meta files are required; download is disabled")
    known_data = OpenSetCIFAR100(
        str(ROOT / "data"), split["known_classes"], train=True,
        transform=build_transforms(64, train=False, profile="cifar"),
        download=False, include_unknown=False,
    )
    train_indices, val_indices = split_known_indices(len(known_data), 0.1, SEED)
    if (len(known_data), len(train_indices), len(val_indices)) != (30000, 27000, 3000):
        raise ValueError("known-only data count mismatch")

    cache = ROOT / ".torch_cache/hub/checkpoints"
    weight_provenance = {}
    for backbone, (filename, url) in WEIGHTS.items():
        path = cache / filename
        if not path.is_file():
            raise FileNotFoundError(f"official torchvision weight cache missing: {path}")
        weight_provenance[backbone] = {"path": str(path), "url": url, "sha256": sha256(path)}

    arms = {}
    for backbone in ("resnet34", "resnet50"):
        work_dir = ROOT / "runs" / f"{TAG}_{backbone}"
        if work_dir.exists():
            raise FileExistsError(f"refusing to overwrite teacher output: {work_dir}")
        arms[backbone] = {
            "backbone": backbone,
            "alpha_unc": 0.1,
            "teacher_ema_decay": 0.0,
            "work_dir": str(work_dir),
            "command": command_for(backbone, work_dir, device),
        }

    report_path = ROOT / "analysis" / f"{TAG}.json"
    protocol_path = ROOT / "analysis" / f"{TAG}_protocol.json"
    for path in (report_path, protocol_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite experiment record: {path}")
    return {
        "purpose": "known-only matched ResNet-34 versus ResNet-50 teacher candidate screen",
        "seed": SEED,
        "split_path": str(SPLIT),
        "split_sha256": split_sha,
        "known_train_samples": len(train_indices),
        "known_validation_samples": len(val_indices),
        "unknown_test_dataset_constructed": False,
        "unknown_test_metrics_used_for_selection": False,
        "shared_recipe": {
            "epochs": 15, "image_size": 64, "batch_size": 64, "num_workers": 4,
            "transform_profile": "cifar", "pretrained": True, "lr": 0.001,
            "weight_decay": 0.0001, "paired_teacher_loader_rng": True,
            "known_only_teacher_data": True, "teacher_ema_decay": 0.0,
            "only_declared_treatment": "backbone",
        },
        "weights": weight_provenance,
        "arms": arms,
        "audit_command": [
            sys.executable, str(ROOT / "scripts/audit_resnet50_teacher_candidate.py"),
            "--seed", str(SEED), "--split-path", str(SPLIT),
            "--expected-split-sha256", EXPECTED_SPLIT_SHA256,
            "--control-config", str(ROOT / "runs" / f"{TAG}_resnet34" / "train_teacher_config.json"),
            "--control-checkpoint", str(ROOT / "runs" / f"{TAG}_resnet34" / "teacher.pt"),
            "--candidate-config", str(ROOT / "runs" / f"{TAG}_resnet50" / "train_teacher_config.json"),
            "--candidate-checkpoint", str(ROOT / "runs" / f"{TAG}_resnet50" / "teacher.pt"),
            "--output", str(report_path), "--device", device,
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    record = build_record(args.device)
    if args.dry_run:
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return

    protocol_path = ROOT / "analysis" / f"{TAG}_protocol.json"
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for backbone in ("resnet34", "resnet50"):
        command = record["arms"][backbone]["command"]
        print(f"[seed={SEED}] train {backbone}: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    print("[seed=2192] auditing the fixed known-validation screen", flush=True)
    subprocess.run(record["audit_command"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
