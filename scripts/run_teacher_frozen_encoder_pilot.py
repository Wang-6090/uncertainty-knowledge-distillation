"""Compare fine-tuned and frozen-pretrained teachers on fresh seed 2184."""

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


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def command_for(seed: int, split: Path, run_dir: Path, frozen: bool, device: str) -> list[str]:
    command = [
        sys.executable, str(ROOT / "train.py"), "train_teacher",
        "--dataset", "cifar100", "--data-root", "data", "--split-path", str(split),
        "--num-known", "60", "--seed", str(seed), "--image-size", "64",
        "--batch-size", "64", "--num-workers", "0", "--backbone", "resnet34",
        "--pretrained", "--transform-profile", "cifar", "--epochs", "15",
        "--lr", "0.001", "--weight-decay", "0.0001", "--alpha-unc", "0.1",
        "--alpha-proto", "0.0", "--work-dir", str(run_dir),
        "--teacher-ckpt", str(run_dir / "teacher.pt"), "--device", device,
    ]
    if frozen:
        command.append("--freeze-encoder")
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2184)
    parser.add_argument("--split-path", default="splits/semantic_hard/seed2184/cifar100_60_40_semantic_hard.json")
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--protocol-output", default="analysis/team_a_teacher_frozen_encoder_s2184_protocol.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    split_path = resolve(args.split_path)
    output_root = resolve(args.output_root)
    protocol_path = resolve(args.protocol_output)
    if split_path.exists() or protocol_path.exists():
        raise FileExistsError("refusing to overwrite an existing split or protocol")
    data_root = ROOT / "data"
    if not data_root.exists():
        raise FileNotFoundError(data_root)

    arms = {"finetune": {"freeze_encoder": False}, "frozen_encoder": {"freeze_encoder": True}}
    commands = {}
    for name, treatment in arms.items():
        run_dir = output_root / f"team_a_teacher_frozen_encoder_s{args.seed}_{name}"
        if run_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing run: {run_dir}")
        commands[name] = command_for(args.seed, split_path, run_dir, treatment["freeze_encoder"], args.device)

    fine_names, coarse_names, mapping = read_cifar100_taxonomy(data_root)
    split = build_protocols(fine_names, coarse_names, mapping, args.seed)["semantic_hard"]
    protocol = {
        "purpose": "frozen ImageNet encoder teacher transfer pilot",
        "seed": args.seed,
        "split_path": str(split_path),
        "arms": arms,
        "only_declared_treatment": "encoder parameter and BatchNorm-stat freezing",
        "alpha_unc": 0.1,
        "student_trained": False,
        "unknown_test_metrics_used_for_selection": False,
        "commands": commands,
    }
    print(json.dumps({"protocol_preview": protocol, "known_classes": split["known_classes"]}, indent=2))
    if args.dry_run:
        return

    split_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(split_path, split)
    write_json(protocol_path, protocol)
    for name, command in commands.items():
        print(f"[seed={args.seed}] train {name}: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
