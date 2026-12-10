"""Run the registered seed-2200 replication of the CE encoder-LR screen."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_ce_encoder_lr_stability as screen


SEED = 2200
TAG = "team_a_ce_encoder_lr_stability_replication_20261206_s2200"

screen.SEED = SEED
screen.TAG = TAG
screen.SPLIT_PATH = screen.ROOT / f"splits/semantic_hard/seed{SEED}/cifar100_60_40_semantic_hard.json"
screen.RUN_ROOT = screen.ROOT / "runs" / TAG
screen.PROTOCOL_PATH = screen.ROOT / "analysis" / f"{TAG}_protocol.json"
screen.REPORT_PATH = screen.ROOT / "analysis" / f"{TAG}.json"


if __name__ == "__main__":
    screen.main()
