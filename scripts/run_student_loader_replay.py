"""Run two fixed known-only CE student fits to audit train-loader replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_frozen_student_classification_impact import resolved_path  # noqa: E402
from scripts.run_teacher_budget_student_transfer import (  # noqa: E402
    build_student_config,
    make_args,
    read_json,
)
from train import fit_student  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def history_signature(path: Path) -> list[dict[str, float]]:
    rows = read_json(path)
    return [{
        "epoch": int(row["epoch"]),
        "known_acc": float(row["validation"]["known_acc"]),
        "train_ce": float(row["train"]["ce"]),
        "train_kd": float(row["train"]["kd"]),
    } for row in rows]


def model_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = payload.get("model") if isinstance(payload, dict) else None
    if not isinstance(model, dict):
        raise ValueError(f"unsupported student checkpoint format: {path}")
    return model


def run(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolved_path(args.split_path)
    source_path = resolved_path(args.student_source_config)
    teacher_checkpoint = resolved_path(args.teacher_checkpoint)
    paths = (split_path, source_path, teacher_checkpoint)
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("registered input missing: " + ", ".join(map(str, missing)))
    split_sha = sha256(split_path)
    if split_sha != args.expected_split_sha256.upper():
        raise ValueError("registered semantic-hard split SHA-256 mismatch")
    split = read_json(split_path)
    if (split.get("protocol") != "semantic_hard"
            or int(split.get("metadata", {}).get("seed", -1)) != args.seed
            or len(split.get("known_classes", [])) != 60
            or len(split.get("novel_classes", [])) != 40):
        raise ValueError("expected the registered seed-matched semantic-hard CIFAR-100 60/40 split")

    source = read_json(source_path)
    if (source.get("dataset") != "cifar100" or int(source.get("num_known", -1)) != 60
            or source.get("backbone") != "resnet18" or int(source.get("epochs", -1)) != 4
            or source.get("transform_profile") != "cifar"
            or source.get("checkpoint_selection") != "known_acc"):
        raise ValueError("student source config is not the registered four-epoch CIFAR recipe")

    config = build_student_config(source, args.seed, split_path, 0.0)
    config.update({
        "epochs": 4,
        "known_only_student_data": True,
        "dedicated_student_loader_rng": True,
    })
    if any(float(value) != 0.0 for key, value in config.items()
           if key.startswith("alpha_") and key != "alpha_kd"
           and isinstance(value, (int, float)) and not isinstance(value, bool)):
        raise ValueError("replay config unexpectedly enables an auxiliary loss")
    run_dirs = [ROOT / "runs" / f"{args.tag}_s{args.seed}_replay_{label}" for label in ("a", "b")]
    protocol_path = ROOT / "analysis" / f"{args.tag}_s{args.seed}_protocol.json"
    report_path = resolved_path(args.output)
    existing = [path for path in [*run_dirs, protocol_path, report_path] if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite replay artifacts: " + ", ".join(map(str, existing)))

    dry_run = {
        "dry_run": True,
        "purpose": "same-config known-only CE replay; no method comparison",
        "seed": args.seed,
        "split_sha256": split_sha,
        "epochs_per_replay": 4,
        "batch_size": int(config["batch_size"]),
        "num_workers": int(config["num_workers"]),
        "device": config.get("device"),
        "backbone": config["backbone"],
        "deterministic_kernels": bool(args.deterministic_kernels),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "arms": [str(path) for path in run_dirs],
        "alpha_kd": 0.0,
        "dedicated_student_loader_rng": True,
        "known_only_student_data": True,
        "unknown_test_dataset_constructed": False,
        "teacher_fit_calls": 0,
        "would_create": [str(protocol_path), *[str(path) for path in run_dirs], str(report_path)],
    }
    if args.dry_run:
        return dry_run

    if args.deterministic_kernels:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
            raise ValueError(
                "deterministic replay requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8 "
                "set before Python starts"
            )
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True)

    protocol = {
        "purpose": "same-config known-only CE replay; no method comparison",
        "seed": args.seed,
        "split": {"path": str(split_path), "sha256": split_sha},
        "source_config": {"path": str(source_path), "sha256": sha256(source_path)},
        "teacher_checkpoint": {"path": str(teacher_checkpoint), "sha256": sha256(teacher_checkpoint)},
        "student_config": config,
        "arms": [str(path) for path in run_dirs],
        "epochs": 4,
        "known_only_student_data": True,
        "unknown_test_dataset_constructed": False,
        "teacher_fit_calls": 0,
        "metrics_compared": ["known_acc", "train_ce", "train_kd"],
        "history_tolerance": args.tolerance,
        "checkpoint_comparison": "exact tensor equality",
        "deterministic_kernels": bool(args.deterministic_kernels),
        "determinism_settings": ({
            "torch_use_deterministic_algorithms": True,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "cudnn_allow_tf32": False,
            "cuda_matmul_allow_tf32": False,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        } if args.deterministic_kernels else None),
    }
    write_json(protocol_path, protocol)
    for label, run_dir in zip(("a", "b"), run_dirs):
        print(
            f"[replay {label}] 4-epoch known-only CE fit; dedicated loader RNG; "
            f"deterministic_kernels={args.deterministic_kernels}", flush=True,
        )
        fit_student(make_args(config, run_dir, teacher_checkpoint))
        required = [run_dir / "student.pt", run_dir / "train_history.json", run_dir / "train_student_config.json"]
        absent = [path for path in required if not path.is_file()]
        if absent:
            raise FileNotFoundError("training artifact missing: " + ", ".join(map(str, absent)))
        saved = read_json(required[2])
        if (len(read_json(required[1])) != 4 or not saved.get("known_only_student_data")
                or not saved.get("dedicated_student_loader_rng") or float(saved.get("alpha_kd", -1)) != 0.0):
            raise ValueError(f"saved run config/history violates the replay protocol: {label}")

    histories = [history_signature(path / "train_history.json") for path in run_dirs]
    deltas = [
        {key: right[key] - left[key] for key in ("known_acc", "train_ce", "train_kd")}
        for left, right in zip(histories[0], histories[1])
    ]
    state_a, state_b = model_state(run_dirs[0] / "student.pt"), model_state(run_dirs[1] / "student.pt")
    if state_a.keys() != state_b.keys():
        raise ValueError("replayed student checkpoints have different parameter keys")
    tensor_equal = all(torch.equal(state_a[key], state_b[key]) for key in state_a)
    max_abs_checkpoint_delta = max(
        (float((state_a[key].float() - state_b[key].float()).abs().max())
         for key in state_a if state_a[key].is_floating_point()),
        default=0.0,
    )
    history_match = all(abs(value) <= args.tolerance for row in deltas for value in row.values())
    report = {
        "purpose": protocol["purpose"],
        "seed": args.seed,
        "split_sha256": split_sha,
        "known_only_student_data": True,
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "teacher_fit_calls": 0,
        "histories": histories,
        "history_deltas_replay_b_minus_a": deltas,
        "history_tolerance": args.tolerance,
        "history_replay_pass": history_match,
        "checkpoint_tensors_exactly_equal": tensor_equal,
        "checkpoint_max_abs_delta": max_abs_checkpoint_delta,
        "deterministic_kernels": bool(args.deterministic_kernels),
        "replay_pass": history_match and tensor_equal,
    }
    write_json(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2189)
    parser.add_argument("--split-path", default="splits/semantic_hard/seed2189/cifar100_60_40_semantic_hard.json")
    parser.add_argument("--expected-split-sha256", default="28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67")
    parser.add_argument("--student-source-config", default="runs/team_a_frozen_encoder_student_transfer_20261128_s2184_ce_only/train_student_config.json")
    parser.add_argument("--teacher-checkpoint", default="runs/team_a_teacher_ema_20261201_s2189_confirmation/teacher.pt")
    parser.add_argument("--tag", default="team_a_student_loader_replay_20261202")
    parser.add_argument("--output", default=None)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--deterministic-kernels", action="store_true")
    args = parser.parse_args()
    if args.seed != 2189 or args.tolerance < 0.0:
        parser.error("this replay protocol fixes seed 2189 and requires a non-negative tolerance")
    if args.output is None:
        args.output = str(ROOT / "analysis" / f"{args.tag}_s{args.seed}.json")
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
