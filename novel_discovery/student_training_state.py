"""Opt-in epoch-boundary resume state for the narrow known-only student path."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def validate_resume_configuration(args: Any) -> None:
    """Reject configurations whose training state is not fully serialized."""
    if not (getattr(args, "save_student_training_state", False)
            or getattr(args, "resume_student_training_state", None)):
        return
    if (not getattr(args, "known_only_student_data", False)
            or str(getattr(args, "dataset", "")).lower() != "cifar100"):
        raise ValueError("student resume currently requires known-only CIFAR-100 data")
    if int(getattr(args, "num_workers", -1)) != 0:
        raise ValueError("student resume currently requires --num-workers 0")
    if not getattr(args, "dedicated_student_loader_rng", False):
        raise ValueError("student resume requires --dedicated-student-loader-rng")
    if float(getattr(args, "student_ema_decay", 0.0)) != 0.0:
        raise ValueError("student resume does not yet support student EMA")
    if (getattr(args, "discovery_pool", None)
            or getattr(args, "joint_discovery", False)
            or float(getattr(args, "open_val_ratio", 0.0)) != 0.0
            or float(getattr(args, "calibration_ratio", 0.0)) != 0.0):
        raise ValueError("student resume does not support discovery/open validation/calibration")
    if getattr(args, "kd_mode", "standard") != "standard":
        raise ValueError("student resume currently supports only standard logits KD")
    if getattr(args, "checkpoint_selection", "known_acc") != "known_acc":
        raise ValueError("student resume currently requires known-accuracy checkpoint selection")
    active_auxiliary = {
        key: value for key, value in vars(args).items()
        if key.startswith("alpha_") and key != "alpha_kd"
        and isinstance(value, (int, float)) and float(value) != 0.0
    }
    if active_auxiliary:
        raise ValueError(
            "student resume currently supports CE and optional standard KD only; "
            f"active auxiliary coefficients: {active_auxiliary}"
        )
    unsupported_flags = (
        "paired_classification_views", "joint_prior_aware_assignments",
        "joint_pseudo_ema_target", "joint_novel_ema_weights",
        "mixup_alpha",
    )
    active_flags = [
        name for name in unsupported_flags
        if bool(getattr(args, name, False))
    ]
    if active_flags:
        raise ValueError(f"student resume does not support active options: {active_flags}")


_NON_RECIPE_FIELDS = {
    "epochs", "work_dir", "student_ckpt", "save_student_training_state",
    "resume_student_training_state", "command",
}


def recipe_fingerprint(args: Any) -> str:
    recipe = {
        key: value for key, value in vars(args).items()
        if key not in _NON_RECIPE_FIELDS
    }
    encoded = json.dumps(recipe, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest().upper()


def capture_rng_state(loader_generator: torch.Generator) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": loader_generator.get_state(),
    }


def restore_rng_state(state: dict[str, Any], loader_generator: torch.Generator) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda", "loader_generator"}
    if not isinstance(state, dict) or set(state) != required:
        raise ValueError("student resume RNG state is incomplete or has unexpected fields")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        if not torch.cuda.is_available():
            raise ValueError("resume state contains CUDA RNG but CUDA is unavailable")
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("resume CUDA device count differs from saved training state")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    loader_generator.set_state(state["loader_generator"].cpu())


def runtime_signature() -> dict[str, Any]:
    return {
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "cuda_version": torch.version.cuda,
        "cuda_device_names": (
            [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
            if torch.cuda.is_available() else []
        ),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }


def write_resume_state(path: str | Path, state: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
