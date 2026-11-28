"""Run the pre-registered alpha_unc teacher ablation on fresh seed 2183."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_cifar100_splits import build_protocols, read_cifar100_taxonomy  # noqa: E402


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ensure_split(seed: int, split_path: Path, data_root: Path) -> None:
    if split_path.exists():
        raise FileExistsError(f"refusing to overwrite existing split: {split_path}")
    fine_names, coarse_names, mapping = read_cifar100_taxonomy(data_root)
    split = build_protocols(fine_names, coarse_names, mapping, seed)["semantic_hard"]
    write_json(split_path, split)


def command_for(seed: int, split_path: Path, work_dir: Path, teacher_ckpt: Path, alpha_unc: float, device: str) -> list[str]:
    return [
        sys.executable, str(ROOT / "train.py"), "train_teacher",
        "--dataset", "cifar100", "--data-root", "data", "--split-path", str(split_path),
        "--num-known", "60", "--seed", str(seed), "--image-size", "64",
        "--batch-size", "64", "--num-workers", "0", "--backbone", "resnet34",
        "--pretrained", "--transform-profile", "cifar", "--epochs", "15",
        "--lr", "0.001", "--weight-decay", "0.0001", "--alpha-unc", str(alpha_unc),
        "--alpha-proto", "0.0", "--work-dir", str(work_dir),
        "--teacher-ckpt", str(teacher_ckpt), "--device", device,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2183)
    parser.add_argument("--split-path", type=Path, default=Path("splits/semantic_hard/seed2183/cifar100_60_40_semantic_hard.json"))
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument("--protocol-output", type=Path, default=Path("analysis/team_a_teacher_uncertainty_shared_encoder_ablation_s2183_protocol.json"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    split_path = resolve(args.split_path)
    output_root = resolve(args.output_root)
    protocol_path = resolve(args.protocol_output)
    if split_path.exists() or protocol_path.exists():
        raise FileExistsError("refusing to overwrite an existing split or protocol record")
    data_root = ROOT / "data"
    if not data_root.exists():
        raise FileNotFoundError(data_root)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_split(args.seed, split_path, data_root)
    arms = {
        "unc_off": {"alpha_unc": 0.0},
        "unc_on": {"alpha_unc": 0.1},
    }
    commands: dict[str, list[str]] = {}
    for arm, values in arms.items():
        work_dir = output_root / f"team_a_teacher_uncertainty_shared_encoder_s{args.seed}_{arm}"
        if work_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing run: {work_dir}")
        commands[arm] = command_for(args.seed, split_path, work_dir, work_dir / "teacher.pt", values["alpha_unc"], args.device)
    protocol = {
        "purpose": "fresh known-class teacher alpha_unc ablation",
        "seed": args.seed,
        "split_path": str(split_path),
        "arms": arms,
        "only_declared_treatment": "alpha_unc",
        "student_trained": False,
        "unknown_test_metrics_used_for_selection": False,
        "commands": {arm: command for arm, command in commands.items()},
    }
    write_json(protocol_path, protocol)
    for arm, command in commands.items():
        print(f"[seed={args.seed}] train {arm}: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    print(json.dumps({"protocol": str(protocol_path), "split": str(split_path), "arms": list(arms)}, indent=2))


if __name__ == "__main__":
    main()
