"""Validate real CIFAR known-only student epoch-boundary resume by exact replay.

The parent process runs two independent child processes: uninterrupted 15
epochs, and 4 epochs followed by a fresh-process resume to epoch 15. Only
known CIFAR-100 train/validation rows are constructed by the student path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_teacher_budget_student_transfer import (  # noqa: E402
    build_student_config,
    make_args,
    read_json,
    write_json,
)
from train import fit_student  # noqa: E402

SEED = 2190
EPOCHS = 15
SPLIT = ROOT / "splits/semantic_hard/seed2190/cifar100_60_40_semantic_hard.json"
TEACHER_DIR = ROOT / "runs/team_a_student_resume_replay_20261203_s2190_teacher"
TEACHER_CONFIG = TEACHER_DIR / "train_teacher_config.json"
TEACHER_CHECKPOINT = TEACHER_DIR / "teacher.pt"
STUDENT_SOURCE_CONFIG = ROOT / (
    "runs/team_a_ema_teacher_student_transfer_20261201_s2189_ce_only/"
    "train_student_config.json"
)
FULL_DIR = ROOT / "runs/team_a_student_resume_replay_20261203_s2190_full"
RESUMED_DIR = ROOT / "runs/team_a_student_resume_replay_20261203_s2190_resumed"
REPORT = ROOT / "analysis/team_a_student_resume_replay_20261203_s2190.json"
EXPECTED_SPLIT_SHA256 = "23AC875E0625F793A5C26F98606613401C914FCB235AA9BBDDC0085DF6845481"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest().upper()


def deterministic_settings() -> dict[str, Any]:
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if workspace not in {":4096:8", ":16:8"}:
        raise ValueError("CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return {
        "torch_use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cublas_workspace_config": workspace,
        "runtime_signature": {
            "torch_version": str(torch.__version__),
            "numpy_version": str(np.__version__),
            "cuda_version": torch.version.cuda,
            "cuda_device_names": (
                [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if torch.cuda.is_available() else []
            ),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        },
    }


def validate_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    required = [SPLIT, TEACHER_CONFIG, TEACHER_CHECKPOINT, STUDENT_SOURCE_CONFIG]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing registered replay input(s): " + ", ".join(missing))
    split_hash = digest(SPLIT)
    if split_hash != EXPECTED_SPLIT_SHA256:
        raise ValueError("split content hash differs from the registered seed-2190 split")
    split = read_json(SPLIT)
    known, novel = list(split.get("known_classes", [])), list(split.get("novel_classes", []))
    if (split.get("protocol") != "semantic_hard"
            or int(split.get("metadata", {}).get("seed", -1)) != SEED
            or len(known) != 60 or len(novel) != 40
            or len(set(known)) != 60 or len(set(novel)) != 40
            or set(known) & set(novel) or set(known) | set(novel) != set(range(100))):
        raise ValueError("split is not a disjoint semantic-hard CIFAR-100 60/40 seed-2190 split")

    teacher_config = read_json(TEACHER_CONFIG)
    teacher_payload = torch.load(TEACHER_CHECKPOINT, map_location="cpu", weights_only=False)
    if (teacher_config.get("dataset") != "cifar100"
            or int(teacher_config.get("seed", -1)) != SEED
            or Path(teacher_config.get("split_path", "")).resolve() != SPLIT.resolve()
            or int(teacher_config.get("epochs", -1)) != EPOCHS
            or teacher_config.get("known_only_teacher_data") is not True
            or float(teacher_config.get("teacher_ema_decay", -1.0)) != 0.0
            or float(teacher_config.get("alpha_unc", -1.0)) != 0.1
            or teacher_payload.get("known_classes") != known
            or teacher_payload.get("novel_classes") != novel):
        raise ValueError("teacher provenance/config/checkpoint does not match the protocol")
    active_teacher_alphas = {
        key: value for key, value in teacher_config.items()
        if key.startswith("alpha_") and key != "alpha_unc"
        and isinstance(value, (int, float)) and not isinstance(value, bool)
        and float(value) != 0.0
    }
    if active_teacher_alphas:
        raise ValueError(f"teacher has unregistered active losses: {active_teacher_alphas}")

    source = read_json(STUDENT_SOURCE_CONFIG)
    if (source.get("dataset") != "cifar100"
            or source.get("student_backbone") != "resnet18"
            or source.get("transform_profile") != "cifar"
            or int(source.get("batch_size", -1)) != 64):
        raise ValueError("student source config does not match the registered recipe")
    config = build_student_config(source, SEED, SPLIT, 1.0)
    config.update({
        "epochs": EPOCHS,
        "num_workers": 0,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "known_only_student_data": True,
        "dedicated_student_loader_rng": True,
        "student_ema_decay": 0.0,
        "open_val_ratio": 0.0,
        "calibration_ratio": 0.0,
        "discovery_pool": False,
        "matched_discovery_pool": False,
        "matched_pool_size": 0,
        "teacher_ckpt": str(TEACHER_CHECKPOINT),
    })
    return split, teacher_config, config


def exact_equal(left: Any, right: Any, path: str = "root") -> None:
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or not torch.equal(left, right):
            raise AssertionError(f"tensor mismatch at {path}")
        return
    if isinstance(left, np.ndarray):
        if not isinstance(right, np.ndarray) or not np.array_equal(left, right):
            raise AssertionError(f"array mismatch at {path}")
        return
    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise AssertionError(f"mapping keys mismatch at {path}")
        for key in left:
            exact_equal(left[key], right[key], f"{path}.{key}")
        return
    if isinstance(left, (list, tuple)):
        if type(left) is not type(right) or len(left) != len(right):
            raise AssertionError(f"sequence shape mismatch at {path}")
        for index, (a, b) in enumerate(zip(left, right)):
            exact_equal(a, b, f"{path}[{index}]")
        return
    if left != right:
        raise AssertionError(f"value mismatch at {path}: {left!r} != {right!r}")


def child(phase: str) -> None:
    deterministic_settings()
    _split, _teacher_config, config = validate_inputs()
    run_dir = FULL_DIR if phase == "full" else RESUMED_DIR
    resume_state = None
    if phase == "resume":
        resume_state = RESUMED_DIR / "student_training_state.pt"
        if not resume_state.is_file():
            raise FileNotFoundError(f"missing epoch-4 resume state: {resume_state}")
        config["epochs"] = EPOCHS
    elif phase == "first":
        config["epochs"] = 4
    elif phase != "full":
        raise ValueError(f"unknown child phase {phase}")
    args = make_args(config, run_dir, TEACHER_CHECKPOINT)
    args.known_only_student_data = True
    args.dedicated_student_loader_rng = True
    args.num_workers = 0
    args.save_student_training_state = True
    args.resume_student_training_state = str(resume_state) if resume_state else None
    fit_student(args)


def run(dry_run: bool) -> dict[str, Any]:
    split, teacher_config, config = validate_inputs()
    settings = deterministic_settings()
    if not torch.cuda.is_available():
        raise RuntimeError("registered replay requires CUDA on this host")
    if config["device"] != "cuda":
        raise RuntimeError("student config did not resolve to CUDA")
    existing = [path for path in (FULL_DIR, RESUMED_DIR, REPORT) if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite replay artifacts: " + ", ".join(map(str, existing)))
    report = {
        "purpose": "fresh-split CIFAR known-only epoch-boundary resume exact replay",
        "seed": SEED,
        "split": {"path": str(SPLIT), "sha256": digest(SPLIT)},
        "teacher": {
            "config_path": str(TEACHER_CONFIG),
            "config_sha256": digest(TEACHER_CONFIG),
            "checkpoint_path": str(TEACHER_CHECKPOINT),
            "checkpoint_sha256": digest(TEACHER_CHECKPOINT),
            "known_only": teacher_config["known_only_teacher_data"],
        },
        "student_recipe": config,
        "determinism": settings,
        "known_train_samples": 27000,
        "known_validation_samples": 3000,
        "unknown_test_dataset_constructed": False,
        "downstream_discovery_run": False,
        "trajectories": {"full_15_epoch": str(FULL_DIR), "resume_4_to_15": str(RESUMED_DIR)},
    }
    if dry_run:
        return {"dry_run": True, **report}

    child_env = dict(os.environ)
    child_env["CUBLAS_WORKSPACE_CONFIG"] = settings["cublas_workspace_config"]
    for phase in ("full", "first", "resume"):
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", phase],
            cwd=ROOT, env=child_env, check=True,
        )

    full_state_path = FULL_DIR / "student_training_state.pt"
    resumed_state_path = RESUMED_DIR / "student_training_state.pt"
    full_history = read_json(FULL_DIR / "train_history.json")
    resumed_history = read_json(RESUMED_DIR / "train_history.json")
    if len(full_history) != EPOCHS or len(resumed_history) != EPOCHS:
        raise AssertionError("a trajectory did not produce all 15 epoch records")
    exact_equal(full_history, resumed_history, "history")
    full_state = torch.load(full_state_path, map_location="cpu", weights_only=False)
    resumed_state = torch.load(resumed_state_path, map_location="cpu", weights_only=False)
    exact_equal(full_state, resumed_state, "resume_state")
    full_model = torch.load(FULL_DIR / "student.pt", map_location="cpu", weights_only=False)
    resumed_model = torch.load(RESUMED_DIR / "student.pt", map_location="cpu", weights_only=False)
    exact_equal(full_model, resumed_model, "selected_checkpoint")
    report.update({
        "replay_pass": True,
        "epochs_compared": EPOCHS,
        "history_exact": True,
        "final_resume_state_exact": True,
        "selected_checkpoint_exact": True,
        "full_resume_state_sha256": digest(full_state_path),
        "resumed_resume_state_sha256": digest(resumed_state_path),
        "known_validation_accuracy": float(full_state["best_acc"]),
        "best_epoch": int(full_state["best_epoch"]),
        "interpretation": "engineering replay evidence only; no KD or discovery performance claim",
    })
    write_json(REPORT, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--child", choices=["full", "first", "resume"], default=None)
    args = parser.parse_args()
    if args.child:
        child(args.child)
        return
    result = run(args.dry_run)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
