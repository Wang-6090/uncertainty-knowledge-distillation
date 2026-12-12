"""Descriptive matched-pair screen for historical Auto-K KD runs.

Reads run configs and aggregate JSON reports only. It does not load checkpoints,
raw labels, images, or datasets and does not select or rewrite any run result.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from audit_auto_k_historical_eligibility import (
    load_json,
    localize_checkpoint_path,
    localize_split_path,
    training_source,
)


KD_SPECIFIC_FIELDS = {
    "kd_mode",
    "alpha_kd",
    "alpha_feat_kd",
    "uncertainty_target_mode",
    "uncertainty_weight_mode",
    "kd_uncertainty_source",
    "kd_mc_samples",
    "kd_logits_source",
    "uncertainty_weight_min",
    "uncertainty_weight_max",
}
OUTCOME_FIELDS = {
    "student_ckpt",
    "work_dir",
    "command",
    "best_checkpoint_selection_score",
    "best_epoch",
    "best_val_known_acc",
}
METRICS = (
    "cluster_acc",
    "cluster_nmi",
    "cluster_ari",
    "auroc",
    "aupr",
    "fpr95",
    "known_accept_rate",
    "unknown_reject_rate",
)
HIGHER_IS_BETTER = {
    "cluster_acc",
    "cluster_nmi",
    "cluster_ari",
    "auroc",
    "aupr",
    "known_accept_rate",
    "unknown_reject_rate",
}


def config_signature(config: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Exact-match all recorded non-KD training settings and the teacher path."""
    return tuple(
        sorted(
            (key, json.dumps(value, sort_keys=True, ensure_ascii=False))
            for key, value in config.items()
            if key not in KD_SPECIFIC_FIELDS | OUTCOME_FIELDS
        )
    )


def collect_fixed_score_results(repo_root: Path) -> list[dict[str, Any]]:
    rows = []
    for config_path in sorted((repo_root / "runs").rglob("discover_config.json")):
        config = load_json(config_path)
        if config is None or config.get("cluster_k") != "auto":
            continue
        checkpoint = localize_checkpoint_path(config.get("student_ckpt"), repo_root)
        source, train_config = training_source(checkpoint)
        if source != "joint_false" or train_config is None:
            continue

        report = load_json(config_path.parent / "discovery_report.json")
        calibration = load_json(config_path.parent / "calibration_report.json")
        selected_k = report.get("cluster_k") if report else None
        if (
            report is None
            or not isinstance(selected_k, int)
            or isinstance(selected_k, bool)
            or calibration is None
            or calibration.get("auto_score_selection_uses_open_labels") is True
            or config.get("score_mode") == "auto"
        ):
            continue

        rows.append(
            {
                "run_dir": str(config_path.parent),
                "dataset": str(config.get("dataset", "<missing>")),
                "split": str(localize_split_path(config.get("split_path"), repo_root)).casefold(),
                "seed": config.get("seed"),
                "score_mode": str(config.get("score_mode", "<missing>")),
                "selector": str(report.get("cluster_selection", config.get("cluster_selection"))),
                "method": str(report.get("cluster_method", config.get("cluster_method"))),
                "checkpoint": str(checkpoint).casefold(),
                "kd_mode": str(train_config.get("kd_mode", "<missing>")),
                "train_config": train_config,
                "signature": config_signature(train_config),
                "teacher": str(train_config.get("teacher_ckpt", "<missing>")).casefold(),
                "num_novel": config.get("num_novel"),
                "report": report,
            }
        )
    return rows


def matched_pair_summary(repo_root: Path) -> dict[str, Any]:
    rows = collect_fixed_score_results(repo_root)
    groups: dict[tuple[Any, ...], dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        group_key = (
            row["dataset"],
            row["split"],
            row["seed"],
            row["score_mode"],
            row["selector"],
            row["method"],
        )
        groups[group_key].setdefault((row["kd_mode"], row["checkpoint"]), row)

    matched_pairs = []
    groups_with_both_modes = 0
    for group_key, group in groups.items():
        standard = [row for (mode, _), row in group.items() if mode == "standard"]
        uncertainty = [row for (mode, _), row in group.items() if mode == "uncertainty"]
        if standard and uncertainty:
            groups_with_both_modes += 1
        for std_row in standard:
            for unc_row in uncertainty:
                if std_row["teacher"] != unc_row["teacher"]:
                    continue
                if std_row["signature"] != unc_row["signature"]:
                    continue
                matched_pairs.append((group_key, std_row, unc_row))

    per_seed: dict[tuple[str, Any], dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: {"standard": defaultdict(list), "uncertainty": defaultdict(list)}
    )
    for group_key, std_row, unc_row in matched_pairs:
        seed_key = (group_key[1], group_key[2])
        std_novel = std_row["num_novel"]
        unc_novel = unc_row["num_novel"]
        if (
            isinstance(std_novel, int)
            and not isinstance(std_novel, bool)
            and std_novel == unc_novel
        ):
            std_k_error = abs(int(std_row["report"]["cluster_k"]) - std_novel)
            unc_k_error = abs(int(unc_row["report"]["cluster_k"]) - std_novel)
            per_seed[seed_key]["standard"]["k_abs_error"].append(float(std_k_error))
            per_seed[seed_key]["uncertainty"]["k_abs_error"].append(float(unc_k_error))
        for metric in METRICS:
            std_value = std_row["report"].get(metric)
            unc_value = unc_row["report"].get(metric)
            if isinstance(std_value, (int, float)) and isinstance(unc_value, (int, float)):
                per_seed[seed_key]["standard"][metric].append(float(std_value))
                per_seed[seed_key]["uncertainty"][metric].append(float(unc_value))

    macro_summary = {}
    for metric in ("k_abs_error", *METRICS):
        differences = []
        improved = worse = tied = 0
        std_macro = []
        unc_macro = []
        for modes in per_seed.values():
            std_values = modes["standard"].get(metric, [])
            unc_values = modes["uncertainty"].get(metric, [])
            if not std_values or not unc_values:
                continue
            std_mean = sum(std_values) / len(std_values)
            unc_mean = sum(unc_values) / len(unc_values)
            std_macro.append(std_mean)
            unc_macro.append(unc_mean)
            delta = unc_mean - std_mean
            differences.append(delta)
            better = delta > 0 if metric in HIGHER_IS_BETTER else delta < 0
            improved += int(better)
            worse += int(not better and delta != 0)
            tied += int(delta == 0)
        macro_summary[metric] = {
            "split_seed_blocks": len(differences),
            "standard_macro_mean": sum(std_macro) / len(std_macro) if std_macro else None,
            "uncertainty_macro_mean": sum(unc_macro) / len(unc_macro) if unc_macro else None,
            "uncertainty_minus_standard": (
                sum(differences) / len(differences) if differences else None
            ),
            "blocks_uncertainty_better": improved,
            "blocks_uncertainty_worse": worse,
            "blocks_tied": tied,
        }

    return {
        "fixed_score_non_openlabel_k_results": len(rows),
        "datasets": dict(Counter(row["dataset"] for row in rows)),
        "selector_counts": dict(Counter(row["selector"] for row in rows)),
        "unique_checkpoints": len({row["checkpoint"] for row in rows}),
        "unique_splits": len({row["split"] for row in rows}),
        "groups_with_standard_and_uncertainty": groups_with_both_modes,
        "matched_pair_cells": len(matched_pairs),
        "unique_checkpoint_pairs": len(
            {(std["checkpoint"], unc["checkpoint"]) for _, std, unc in matched_pairs}
        ),
        "split_seed_blocks": len({(key[1], key[2]) for key, _, _ in matched_pairs}),
        "true_novel_counts": sorted(
            {row["num_novel"] for _, std, unc in matched_pairs for row in (std, unc)}
        ),
        "macro_by_split_seed": macro_summary,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(matched_pair_summary(root), indent=2, ensure_ascii=False))
