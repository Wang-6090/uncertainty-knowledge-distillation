"""Read-only inventory of historical Auto-K config and report eligibility.

This script reads JSON configs/reports only. It does not load checkpoints,
datasets, images, or labels, and it does not modify run artifacts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


HEAD_SCORE_MODES = {
    "novel_msp",
    "novel_entropy",
    "unified_novel_mass",
    "classwise_unified_novel_mass",
    "normalized_unified_novel_mass_entropy",
}


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def localize_checkpoint_path(raw_path: Any, repo_root: Path) -> Path:
    """Map historical absolute Windows paths back into this checkout."""
    raw = str(raw_path or "").replace("\\", "/")
    runs_marker = "/runs/"
    marker_index = raw.lower().find(runs_marker)
    if marker_index >= 0:
        return repo_root / "runs" / raw[marker_index + len(runs_marker) :]
    path = Path(raw)
    return path if path.is_absolute() else repo_root / path


def training_source(checkpoint_path: Path) -> tuple[str, dict[str, Any] | None]:
    """Return explicit joint flag from colocated canonical/fallback config."""
    canonical = checkpoint_path.parent / "train_student_config.json"
    if canonical.is_file():
        config = load_json(canonical)
    else:
        fallback = load_json(checkpoint_path.parent / "config.json")
        config = fallback if fallback and fallback.get("command") == "train_student" else None
    if config is None:
        return "no_training_config", None
    if "joint_discovery" not in config:
        return "missing_joint_flag", config
    if config["joint_discovery"] is True:
        return "joint_true", config
    if config["joint_discovery"] is False:
        return "joint_false", config
    return "invalid_joint_flag", config


def audit_runs(repo_root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for config_path in sorted((repo_root / "runs").rglob("discover_config.json")):
        config = load_json(config_path)
        if config is None or config.get("cluster_k") != "auto":
            continue

        checkpoint = localize_checkpoint_path(config.get("student_ckpt"), repo_root)
        source, _ = training_source(checkpoint)
        report = load_json(config_path.parent / "discovery_report.json")
        calibration = load_json(config_path.parent / "calibration_report.json")
        score_mode = str(config.get("score_mode", "<missing>"))
        result_k = report.get("cluster_k") if report else None
        rows.append(
            {
                "source": source,
                "checkpoint_exists": checkpoint.is_file(),
                "discovery_report": report is not None,
                "calibration_report": calibration is not None,
                "has_selected_k": isinstance(result_k, int) and not isinstance(result_k, bool),
                "clustering_skipped": bool(report.get("clustering_skipped")) if report else None,
                "score_mode": score_mode,
                "head_score": score_mode in HEAD_SCORE_MODES,
                "external_novel_head": bool(config.get("novel_head_ckpt")),
                "auto_score": score_mode == "auto",
                "auto_calibrate_score": bool(config.get("auto_calibrate_score")),
                "open_label_auto_selection": bool(
                    calibration and calibration.get("auto_score_selection_uses_open_labels")
                ),
            }
        )

    sources = defaultdict(Counter)
    for row in rows:
        source = row["source"]
        for key in (
            "checkpoint_exists",
            "discovery_report",
            "calibration_report",
            "has_selected_k",
            "clustering_skipped",
            "head_score",
            "external_novel_head",
            "auto_score",
            "auto_calibrate_score",
            "open_label_auto_selection",
        ):
            sources[source][key] += int(row[key])

    score_modes = Counter(row["score_mode"] for row in rows)
    return {
        "auto_discovery_configs": len(rows),
        "source_groups": {
            key: {"count": sum(1 for row in rows if row["source"] == key), **dict(value)}
            for key, value in sorted(sources.items())
        },
        "score_modes": dict(score_modes.most_common()),
        "head_score_modes_used": {
            key: value
            for key, value in score_modes.items()
            if key in HEAD_SCORE_MODES
        },
        "totals": {
            key: sum(int(row[key]) for row in rows)
            for key in (
                "checkpoint_exists",
                "discovery_report",
                "calibration_report",
                "has_selected_k",
                "clustering_skipped",
                "head_score",
                "external_novel_head",
                "auto_score",
                "auto_calibrate_score",
                "open_label_auto_selection",
            )
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(audit_runs(args.repo_root.resolve()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
