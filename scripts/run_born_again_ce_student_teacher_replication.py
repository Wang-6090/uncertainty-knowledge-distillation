"""Run the registered seed-2201 Born-Again CE student-teacher screen."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_born_again_ce_student_teacher as screen


SEED = 2201
TAG = "team_a_born_again_student_teacher_20261206_s2201"
screen.SEED = SEED
screen.TAG = TAG
screen.SPLIT_PATH = ROOT / f"splits/semantic_hard/seed{SEED}/cifar100_60_40_semantic_hard.json"
screen.PROTOCOL_PATH = ROOT / "analysis" / f"{TAG}_protocol.json"
screen.REPORT_PATH = ROOT / "analysis" / f"{TAG}.json"
screen.RUN_DIRS = {
    "g0_ce_teacher": ROOT / "runs" / f"{TAG}_g0_ce_teacher",
    "g1_ce_only": ROOT / "runs" / f"{TAG}_g1_ce_only",
    "g1_born_again_kd": ROOT / "runs" / f"{TAG}_g1_born_again_kd",
}

_base_args = screen._base_args
_validate_recipe = screen._validate_recipe


def _registered_base_args(command: str, role: str, alpha_kd: float = 0.0):
    args = _base_args(command, role, alpha_kd)
    args.encoder_lr_scale = 0.1
    args.fail_on_collapsed_known_features = True
    return args


screen._base_args = _registered_base_args


def _validate_registered_recipe(args, role: str, alpha_kd: float = 0.0):
    _validate_recipe(args, role, alpha_kd)
    if args.encoder_lr_scale != 0.1 or not args.fail_on_collapsed_known_features:
        raise ValueError("seed-2201 requires encoder LR scale 0.1 and the collapse guard")


screen._validate_recipe = _validate_registered_recipe


if __name__ == "__main__":
    screen.main()
