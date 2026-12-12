"""Run a fresh-split no-KD / standard-KD / uncertainty-KD comparison.

The original two-arm comparison changes only ``kd_mode``. An optional third
arm disables logits KD (``alpha_kd=0``) while retaining the same auxiliary
training objective; it is deliberately not described as pure CE. Feature KD
and rejection-branch KD are disabled in all arms.

``--objective-profile ce_only`` adds a separate isolated objective ablation.
It creates CE-only, CE+standard-KD, and CE+uncertainty-KD arms by zeroing all
numeric ``alpha_*`` auxiliary coefficients, disabling discovery-pool training,
and evaluating every arm with ``max_softmax``. This profile is kept separate
from the current auxiliary-loss profile so the existing results remain
interpretable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_cifar100_splits import read_cifar100_taxonomy, build_protocols  # noqa: E402
from train import discover, fit_student, fit_teacher, parse_args  # noqa: E402


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (ROOT / path).resolve()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")


def artifact_path_matches(recorded: Any, expected: Path) -> bool:
    """Accept a historical absolute path when its repository-relative tail matches.

    Results created before the workspace was moved can retain the old machine
    prefix.  The artifact identity is the path below the repository root, so a
    prefix change from (for example) ``C:\\...\\dachuang`` to ``D:\\dachuang``
    should not invalidate an otherwise complete result.
    """
    if not isinstance(recorded, str):
        return False
    expected_abs = expected.resolve()
    recorded_norm = recorded.replace("\\", "/").rstrip("/").casefold()
    expected_norm = str(expected_abs).replace("\\", "/").rstrip("/").casefold()
    if recorded_norm == expected_norm:
        return True
    try:
        expected_rel = expected_abs.relative_to(ROOT.resolve()).as_posix().casefold()
    except ValueError:
        return False
    return recorded_norm.endswith("/" + expected_rel) or recorded_norm == expected_rel


def load_args(path: Path, command: str, work_dir: Path, seed: int):
    values = read_json(path)
    args = parse_args([command])
    for key, value in values.items():
        if hasattr(args, key):
            setattr(args, key, value)
    args.seed = int(seed)
    args.model_seed = None
    args.work_dir = str(work_dir)
    return args


def make_split(
    seed: int, split_dir: Path, data_root: Path, *, persist: bool = True
) -> tuple[Path, dict[str, Any]]:
    split_path = split_dir / "cifar100_60_40_semantic_hard.json"
    if split_path.exists():
        split = read_json(split_path)
        if split.get("metadata", {}).get("seed") != seed or split.get("protocol") != "semantic_hard":
            raise ValueError(f"existing split does not match requested protocol: {split_path}")
        return split_path, split
    fine_names, coarse_names, mapping = read_cifar100_taxonomy(data_root)
    split = build_protocols(fine_names, coarse_names, mapping, seed)["semantic_hard"]
    if persist:
        split_dir.mkdir(parents=True, exist_ok=True)
        write_json(split_path, split)
    return split_path, split


def config_differences(left: dict[str, Any], right: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    keys = sorted(set(left) | set(right))
    return {
        key: (left.get(key), right.get(key))
        for key in keys
        if left.get(key) != right.get(key)
    }


def discovery_score_mode_for_profile(objective_profile: str) -> str:
    """Return the score protocol that belongs to the training profile."""
    if objective_profile in {
        "ce_only",
        "ce_centered_feature_kd",
        "ce_class_center_feature_kd",
        "ce_class_holdout_proxy",
        "ce_selective_kd",
        "ce_srd",
        "ce_uncertainty_target_repair",
        "ce_uncertainty_error_repair",
        "ce_confidence_target_repair",
        "ce_classification_view_consistency",
    }:
        return "max_softmax"
    return "feature_rejector"


def make_ce_only_student_config(source: dict[str, Any]) -> dict[str, Any]:
    """Create an explicit CE/KD-only student objective from a saved config."""

    config = dict(source)
    for key, value in list(config.items()):
        if key.startswith("alpha_") and isinstance(value, (int, float)) and not isinstance(value, bool):
            config[key] = 0.0
    config.update(
        {
            "alpha_kd": 1.0,
            "alpha_feat_kd": 0.0,
            "alpha_rejection_kd": 0.0,
            "alpha_rejection_feat_kd": 0.0,
            "discovery_pool": False,
            "discovery_pool_mode": "unknown",
            # The saved auxiliary-pipeline config may carry a mixed-pool
            # candidate-gating choice even when every discovery coefficient
            # is zero.  Clear those declarative switches as well so the
            # CE/KD-only profile is internally valid and cannot accidentally
            # re-enable a discovery-path precondition.
            "discovery_feature_candidate_gating": False,
            "discovery_cross_view_gating": False,
            "discovery_single_view_candidate_gating": False,
            "discovery_feature_candidate_space": "shared",
            "joint_discovery": False,
            "joint_candidate_gating": False,
            "joint_mixed_known_consistency": False,
            "outlier_batch_size": 0,
            "rejection_feature_dim": 0,
            "independent_rejection_encoder": False,
            "checkpoint_selection": "known_acc",
            "open_val_ratio": 0.0,
        }
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2071, 2072, 2073])
    parser.add_argument("--source-teacher-config", type=Path, required=True)
    parser.add_argument("--source-student-config", type=Path, required=True)
    parser.add_argument("--source-discover-config", type=Path, required=True)
    parser.add_argument("--tag", default="uncertainty_kd_core")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate split/config/output paths and arm definitions without training or evaluation",
    )
    parser.add_argument(
        "--objective-profile",
        choices=[
            "current_auxiliary",
            "ce_only",
            "ua_dkd",
            "quality_aware",
            "ce_selective_kd",
            "ce_centered_feature_kd",
            "ce_class_center_feature_kd",
            "ce_class_holdout_proxy",
            "ce_srd",
            "ce_uncertainty_target_repair",
            "ce_uncertainty_error_repair",
            "ce_confidence_target_repair",
            "ce_classification_view_consistency",
        ],
        default="current_auxiliary",
        help=(
            "current_auxiliary compares the existing auxiliary-loss pipeline; "
            "ce_only compares CE-only, CE+standard-KD, and CE+uncertainty-KD; "
            "ua_dkd compares standard KL, unweighted DKD, and uncertainty-gated DKD; "
            "quality_aware compares standard KL, unweighted DKD, and quality-aware KL"
            "; ce_selective_kd compares standard KL, teacher-correct selective KL, and uncertainty-KD; "
            "ce_uncertainty_target_repair compares standard KL, uncertainty target repair, and uncertainty-KD; "
            "ce_uncertainty_error_repair compares standard KL, error-only uncertainty target repair, and uncertainty-KD; "
            "ce_confidence_target_repair compares standard KL, teacher-confidence target repair, and uncertainty-KD; "
            "ce_classification_view_consistency compares paired-view standard KL, fixed view consistency, and uncertainty-KD"
        ),
    )
    parser.add_argument(
        "--include-no-kd",
        action="store_true",
        help="also run a matched arm with alpha_kd=0; other auxiliary losses remain active",
    )
    parser.add_argument(
        "--kd-uncertainty-source",
        choices=["head", "mc_epistemic", "mc_predictive_entropy"],
        default="head",
        help="uncertainty source shared by both KD arms; only uncertainty mode applies its weights",
    )
    parser.add_argument(
        "--kd-mc-samples",
        type=int,
        default=4,
        help="teacher stochastic passes when an MC uncertainty source is selected",
    )
    parser.add_argument(
        "--kd-logits-source",
        choices=["source", "deterministic", "mc_mean"],
        default="source",
        help=(
            "KD target logits source; deterministic isolates uncertainty-weight "
            "source comparisons from MC target averaging."
        ),
    )
    options = parser.parse_args()

    if options.kd_uncertainty_source != "head" and options.kd_mc_samples < 2:
        raise ValueError("--kd-mc-samples must be at least 2 for MC uncertainty")
    if options.objective_profile in {"ua_dkd", "quality_aware", "ce_selective_kd", "ce_srd", "ce_uncertainty_target_repair", "ce_uncertainty_error_repair", "ce_confidence_target_repair", "ce_classification_view_consistency"} and options.include_no_kd:
        raise ValueError(
            f"{options.objective_profile} already defines a three-arm comparison; "
            "no-KD is not supported"
        )

    teacher_source = resolve(options.source_teacher_config)
    student_source = resolve(options.source_student_config)
    discover_source = resolve(options.source_discover_config)
    for path in (teacher_source, student_source, discover_source):
        if not path.is_file():
            raise FileNotFoundError(path)

    base_student = read_json(student_source)
    base_teacher = read_json(teacher_source)
    if base_student.get("checkpoint_selection") != "known_acc":
        raise ValueError("use known-only checkpoint selection for this experiment")
    if float(base_student.get("alpha_kd", 0.0)) <= 0.0:
        raise ValueError("logit KD must be active")
    if options.objective_profile in {"current_auxiliary", "ua_dkd", "quality_aware"}:
        if base_student.get("discovery_pool_mode") != "mixed":
            raise ValueError("student reference config must use a mixed discovery pool")
        if float(base_student.get("alpha_rejection_kd", 0.0)) != 0.0:
            raise ValueError("rejection-logit KD must remain disabled to isolate the main KD term")
        if float(base_student.get("alpha_rejection_feat_kd", 0.0)) != 0.0:
            raise ValueError("rejection-feature KD must remain disabled")
        if float(base_student.get("alpha_discovery_rejection_pu_feature_margin", 0.0)) <= 0.0:
            raise ValueError("the fixed new-class rejection objective must be active")
    else:
        base_student = make_ce_only_student_config(base_student)

    base_student["alpha_feat_kd"] = 0.0
    base_student["alpha_centered_feat_kd"] = 0.0
    base_student["alpha_class_center_feat_kd"] = 0.0
    base_student["alpha_class_holdout_proxy"] = 0.0
    base_student["class_holdout_proxy_fraction"] = 0.25
    base_student["class_holdout_proxy_margin"] = 0.2
    base_student["kd_mode"] = "standard"
    if options.objective_profile == "ce_classification_view_consistency":
        base_student["paired_classification_views"] = True
        base_student["alpha_classification_view_consistency"] = 0.0
    base_student["kd_uncertainty_source"] = options.kd_uncertainty_source
    base_student["kd_mc_samples"] = int(options.kd_mc_samples)
    base_student["kd_logits_source"] = options.kd_logits_source
    if options.objective_profile in {"ua_dkd", "quality_aware", "ce_selective_kd", "ce_srd", "ce_class_holdout_proxy", "ce_uncertainty_target_repair", "ce_uncertainty_error_repair", "ce_confidence_target_repair", "ce_classification_view_consistency"}:
        base_student["audit_loss_gradients"] = True
    base_student["open_val_ratio"] = 0.0
    base_discover = read_json(discover_source)
    if base_discover.get("threshold_policy") not in {"known_coverage", None}:
        raise ValueError("discovery reference config must use known-only calibration")

    all_results: dict[str, Any] = {}
    data_root = (ROOT / str(base_student.get("data_root", ".\\data"))).resolve()
    for seed in options.seeds:
        split_dir = ROOT / f"splits/semantic_hard/seed{seed}"
        prospective_split = split_dir / "cifar100_60_40_semantic_hard.json"
        split_path, split_metadata = make_split(
            seed, split_dir, data_root, persist=not options.dry_run
        )
        if len(split_metadata.get("known_classes", [])) != 60 or len(split_metadata.get("novel_classes", [])) != 40:
            raise ValueError("semantic-hard split must have 60 known and 40 novel classes")

        teacher_dir = ROOT / "runs" / f"{options.tag}_s{seed}_teacher"
        teacher_ckpt = teacher_dir / "teacher.pt"
        student_config_path = ROOT / "analysis" / f"{options.tag}_s{seed}_student_config.json"
        result_path = ROOT / "analysis" / f"{options.tag}_s{seed}.json"
        if options.objective_profile in {"ua_dkd", "quality_aware"}:
            arm_specs = [
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("decoupled", "decoupled", "mean_normalized", float(base_student["alpha_kd"])),
                (
                    "uncertainty_decoupled",
                    "uncertainty_decoupled",
                    "mean_normalized",
                    float(base_student["alpha_kd"]),
                ),
            ]
            if options.objective_profile == "quality_aware":
                arm_specs[-1] = (
                    "quality_aware",
                    "quality_aware",
                    "mean_normalized",
                    float(base_student["alpha_kd"]),
                )
        elif options.objective_profile == "ce_only":
            if options.include_no_kd:
                raise ValueError("--include-no-kd is only valid for current_auxiliary")
            arm_specs = [
                ("ce_only", "standard", "mean_normalized", 0.0),
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])),
            ]
        elif options.objective_profile == "ce_centered_feature_kd":
            if options.include_no_kd:
                raise ValueError("--include-no-kd is not supported for ce_centered_feature_kd")
            arm_specs = [
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("centered_feature", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])),
            ]
        elif options.objective_profile == "ce_class_center_feature_kd":
            if options.include_no_kd:
                raise ValueError("--include-no-kd is not supported for ce_class_center_feature_kd")
            arm_specs = [
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("class_center_feature", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])),
            ]
        elif options.objective_profile == "ce_class_holdout_proxy":
            if options.include_no_kd:
                raise ValueError("--include-no-kd is not supported for ce_class_holdout_proxy")
            arm_specs = [
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("class_holdout", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])),
            ]
        elif options.objective_profile == "ce_selective_kd":
            arm_specs = [
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("selective", "selective", "mean_normalized", float(base_student["alpha_kd"])),
                ("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])),
            ]
        elif options.objective_profile == "ce_srd":
            if options.include_no_kd:
                raise ValueError("--include-no-kd is not supported for ce_srd")
            arm_specs = [
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("srd", "srd", "mean_normalized", float(base_student["alpha_kd"])),
                ("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])),
            ]
        elif options.objective_profile == "ce_uncertainty_target_repair":
            arm_specs = [
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("target_repair", "uncertainty_target_repair", "mean_normalized", float(base_student["alpha_kd"])),
                ("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])),
            ]
        elif options.objective_profile == "ce_uncertainty_error_repair":
            arm_specs = [
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("hard_error_repair", "teacher_error_repair", "mean_normalized", float(base_student["alpha_kd"])),
                ("error_repair", "uncertainty_error_repair", "mean_normalized", float(base_student["alpha_kd"])),
                ("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])),
            ]
        elif options.objective_profile == "ce_confidence_target_repair":
            arm_specs = [
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("confidence_repair", "confidence_target_repair", "mean_normalized", float(base_student["alpha_kd"])),
                ("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])),
            ]
        elif options.objective_profile == "ce_classification_view_consistency":
            if options.include_no_kd:
                raise ValueError("--include-no-kd is not supported for ce_classification_view_consistency")
            arm_specs = [
                ("standard", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("view_consistency", "standard", "mean_normalized", float(base_student["alpha_kd"])),
                ("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])),
            ]
        else:
            arm_specs = [("standard", "standard", "mean_normalized", float(base_student["alpha_kd"]))]
            if options.include_no_kd:
                arm_specs.insert(0, ("no_kd", "standard", "mean_normalized", 0.0))
            arm_specs.append(("uncertainty", "uncertainty", "mean_normalized", float(base_student["alpha_kd"])))
        arm_names = [spec[0] for spec in arm_specs]
        centered_alpha_by_arm = {
            arm: (
                0.1
                if options.objective_profile == "ce_centered_feature_kd"
                and arm == "centered_feature"
                else 0.0
            )
            for arm in arm_names
        }
        class_center_alpha_by_arm = {
            arm: (
                0.1
                if options.objective_profile == "ce_class_center_feature_kd"
                and arm == "class_center_feature"
                else 0.0
            )
            for arm in arm_names
        }
        class_holdout_alpha_by_arm = {
            arm: (
                0.1
                if options.objective_profile == "ce_class_holdout_proxy"
                and arm == "class_holdout"
                else 0.0
            )
            for arm in arm_names
        }
        view_consistency_alpha_by_arm = {
            arm: (
                0.1
                if options.objective_profile == "ce_classification_view_consistency"
                and arm == "view_consistency"
                else 0.0
            )
            for arm in arm_names
        }
        run_dirs = [ROOT / "runs" / f"{options.tag}_s{seed}_{arm}" for arm in arm_names]
        discover_dirs = [ROOT / "runs" / f"{options.tag}_s{seed}_{arm}_discover" for arm in arm_names]
        if options.dry_run:
            protected_paths = [
                teacher_dir,
                student_config_path,
                result_path,
                ROOT / "analysis" / f"{options.tag}_summary.json",
                *run_dirs,
                *discover_dirs,
            ]
            existing = [path for path in protected_paths if path.exists()]
            if existing:
                raise FileExistsError(
                    "dry-run requires fresh output targets; existing paths: "
                    + ", ".join(str(path) for path in existing)
                )
            print(
                json.dumps(
                    {
                        "seed": int(seed),
                        "split": str(split_path),
                        "teacher": str(teacher_ckpt),
                        "arms": [
                            {
                                "name": arm,
                                "kd_mode": mode,
                                "alpha_kd": alpha,
                                "alpha_centered_feat_kd": centered_alpha_by_arm[arm],
                                "alpha_class_center_feat_kd": class_center_alpha_by_arm[arm],
                                "alpha_class_holdout_proxy": class_holdout_alpha_by_arm[arm],
                                "alpha_classification_view_consistency": view_consistency_alpha_by_arm[arm],
                                "paired_classification_views": bool(base_student.get("paired_classification_views", False)),
                                "class_holdout_proxy_fraction": base_student["class_holdout_proxy_fraction"],
                                "class_holdout_proxy_margin": base_student["class_holdout_proxy_margin"],
                            }
                            for arm, mode, _weight_mode, alpha in arm_specs
                        ],
                        "training_budget": base_student.get("epochs"),
                        "known_only_checkpoint_selection": (
                            base_student.get("checkpoint_selection") == "known_acc"
                        ),
                        "gradient_audit": bool(base_student.get("audit_loss_gradients")),
                    },
                    indent=2,
                ),
                flush=True,
            )
            all_results[str(seed)] = "dry_run"
            continue
        # Resume only from verifiable artifacts. Incomplete/unrecognized paths
        # are never overwritten.
        if result_path.exists():
            completed = read_json(result_path)
            if int(completed.get("seed", -1)) != int(seed):
                raise ValueError(f"existing result has a mismatched seed: {result_path}")
            completed_arms = completed.get("arms", {})
            if set(completed_arms) != set(arm_names):
                raise ValueError(f"existing result does not contain the requested arms: {result_path}")
            for arm, run_dir, discover_dir in zip(arm_names, run_dirs, discover_dirs):
                if not (run_dir / "student.pt").is_file():
                    raise FileNotFoundError(f"completed result is missing its student checkpoint: {run_dir}")
                if not (run_dir / "train_student_config.json").is_file():
                    raise FileNotFoundError(f"completed result is missing its saved training config: {run_dir}")
                if not (discover_dir / "discovery_report.json").is_file():
                    raise FileNotFoundError(f"completed result is missing its discovery report: {discover_dir}")
                if not artifact_path_matches(completed_arms[arm].get("train_dir"), run_dir):
                    raise ValueError(f"completed result points to a different {arm} run: {result_path}")
                if not artifact_path_matches(completed_arms[arm].get("discover_dir"), discover_dir):
                    raise ValueError(f"completed result points to a different {arm} discovery run: {result_path}")
                saved_config = read_json(run_dir / "train_student_config.json")
                recorded_config = completed_arms[arm].get("train_config", {})
                if saved_config != recorded_config:
                    raise ValueError(f"completed result training config disagrees with its run artifact: {arm}, {result_path}")
                expected_mode = next(spec[1] for spec in arm_specs if spec[0] == arm)
                expected_alpha = 0.0 if arm in {"no_kd", "ce_only"} else float(base_student["alpha_kd"])
                expected_centered_alpha = centered_alpha_by_arm[arm]
                expected_class_center_alpha = class_center_alpha_by_arm[arm]
                expected_class_holdout_alpha = class_holdout_alpha_by_arm[arm]
                expected_view_consistency_alpha = view_consistency_alpha_by_arm[arm]
                if (
                    saved_config.get("kd_mode") != expected_mode
                    or float(saved_config.get("alpha_kd", -1)) != expected_alpha
                    or float(saved_config.get("alpha_feat_kd", -1)) != 0.0
                    or float(saved_config.get("alpha_centered_feat_kd", -1)) != expected_centered_alpha
                    or float(saved_config.get("alpha_class_center_feat_kd", -1)) != expected_class_center_alpha
                    or float(saved_config.get("alpha_class_holdout_proxy", -1)) != expected_class_holdout_alpha
                    or float(saved_config.get("alpha_classification_view_consistency", -1)) != expected_view_consistency_alpha
                    or bool(saved_config.get("paired_classification_views", False)) != (options.objective_profile == "ce_classification_view_consistency")
                    or float(saved_config.get("class_holdout_proxy_fraction", -1)) != 0.25
                    or float(saved_config.get("class_holdout_proxy_margin", -1)) != 0.2
                    or saved_config.get("kd_uncertainty_source") != options.kd_uncertainty_source
                    or int(saved_config.get("kd_mc_samples", -1)) != int(options.kd_mc_samples)
                    or saved_config.get("kd_logits_source", "source") != options.kd_logits_source
                ):
                    raise ValueError(f"completed result arm has an unexpected KD treatment: {arm}, {result_path}")
            print(f"[seed={seed}] reuse verified completed result", flush=True)
            all_results[str(seed)] = str(result_path)
            continue
        for run_dir in run_dirs:
            if run_dir.exists() and not (run_dir / "student.pt").is_file():
                raise FileExistsError(f"refusing to overwrite incomplete student run: {run_dir}")
        for discover_dir in discover_dirs:
            if discover_dir.exists() and not (discover_dir / "discovery_report.json").is_file():
                raise FileExistsError(f"refusing to overwrite incomplete discover run: {discover_dir}")
        if teacher_dir.exists() and not teacher_ckpt.is_file():
            raise FileExistsError(f"refusing to overwrite incomplete teacher run: {teacher_dir}")

        teacher_args = load_args(teacher_source, "train_teacher", teacher_dir, seed)
        teacher_args.split_path = str(split_path)
        teacher_args.teacher_ckpt = str(teacher_ckpt)
        teacher_args.open_val_ratio = 0.0
        if not teacher_ckpt.is_file():
            print(f"[seed={seed}] train split-matched teacher", flush=True)
            fit_teacher(teacher_args)
        else:
            print(f"[seed={seed}] reuse existing split-matched teacher", flush=True)

        student_config = dict(base_student)
        student_config.update({
            "split_path": str(split_path),
            "seed": int(seed),
            "alpha_feat_kd": 0.0,
            "alpha_centered_feat_kd": 0.0,
            "alpha_class_center_feat_kd": 0.0,
            "alpha_class_holdout_proxy": 0.0,
            "alpha_classification_view_consistency": 0.0,
            "paired_classification_views": options.objective_profile == "ce_classification_view_consistency",
            "kd_mode": "standard",
            "open_val_ratio": 0.0,
        })
        if not student_config_path.exists():
            write_json(student_config_path, student_config)
        else:
            saved_student_config = read_json(student_config_path)
            config_diffs = config_differences(saved_student_config, student_config)
            if config_diffs:
                raise ValueError(
                    "existing paired student reference config does not match the "
                    f"requested objective profile: {student_config_path}; differences={config_diffs}"
                )

        arms: dict[str, Any] = {}
        for arm, kd_mode, weight_mode, alpha_kd in arm_specs:
            run_dir = ROOT / "runs" / f"{options.tag}_s{seed}_{arm}"
            discover_dir = ROOT / "runs" / f"{options.tag}_s{seed}_{arm}_discover"
            train_args = load_args(student_config_path, "train_student", run_dir, seed)
            train_args.split_path = str(split_path)
            train_args.teacher_ckpt = str(teacher_ckpt)
            train_args.student_ckpt = str(run_dir / "student.pt")
            train_args.kd_mode = kd_mode
            train_args.alpha_kd = alpha_kd
            train_args.alpha_centered_feat_kd = centered_alpha_by_arm[arm]
            train_args.alpha_class_center_feat_kd = class_center_alpha_by_arm[arm]
            train_args.alpha_class_holdout_proxy = class_holdout_alpha_by_arm[arm]
            train_args.alpha_classification_view_consistency = view_consistency_alpha_by_arm[arm]
            train_args.paired_classification_views = options.objective_profile == "ce_classification_view_consistency"
            train_args.class_holdout_proxy_fraction = 0.25
            train_args.class_holdout_proxy_margin = 0.2
            # Match the mean KD scale to standard KL; only redistribute
            # per-example mass according to teacher uncertainty.
            train_args.uncertainty_weight_mode = weight_mode
            existing_run = run_dir / "student.pt"
            if existing_run.is_file():
                if not (run_dir / "train_history.json").is_file():
                    raise FileNotFoundError(
                        f"refusing to reuse checkpoint without training history: {run_dir}"
                    )
                saved_train_config = read_json(run_dir / "train_student_config.json")
                if (
                    saved_train_config.get("kd_mode") != kd_mode
                    or float(saved_train_config.get("alpha_feat_kd", -1)) != 0.0
                    or float(saved_train_config.get("alpha_centered_feat_kd", -1)) != centered_alpha_by_arm[arm]
                    or float(saved_train_config.get("alpha_class_center_feat_kd", -1)) != class_center_alpha_by_arm[arm]
                    or float(saved_train_config.get("alpha_class_holdout_proxy", -1)) != class_holdout_alpha_by_arm[arm]
                    or float(saved_train_config.get("alpha_classification_view_consistency", -1)) != view_consistency_alpha_by_arm[arm]
                    or bool(saved_train_config.get("paired_classification_views", False)) != (options.objective_profile == "ce_classification_view_consistency")
                    or float(saved_train_config.get("class_holdout_proxy_fraction", -1)) != 0.25
                    or float(saved_train_config.get("class_holdout_proxy_margin", -1)) != 0.2
                    or saved_train_config.get("uncertainty_weight_mode") != weight_mode
                    or float(saved_train_config.get("alpha_kd", -1)) != alpha_kd
                ):
                    raise ValueError(f"existing arm configuration is not the requested treatment: {run_dir}")
                print(f"[seed={seed}] reuse verified arm={arm}", flush=True)
            else:
                print(f"[seed={seed}] train arm={arm} kd_mode={kd_mode}", flush=True)
                fit_student(train_args)

            discover_args = load_args(discover_source, "discover", discover_dir, seed)
            discover_args.split_path = str(split_path)
            discover_args.student_ckpt = str(run_dir / "student.pt")
            discover_args.score_mode = discovery_score_mode_for_profile(
                options.objective_profile
            )
            if options.objective_profile in {
                "ce_only",
                "ce_centered_feature_kd",
                "ce_class_center_feature_kd",
                "ce_class_holdout_proxy",
                "ce_selective_kd",
                "ce_srd",
                "ce_uncertainty_target_repair",
                "ce_confidence_target_repair",
                "ce_classification_view_consistency",
            }:
                # These isolated representation/KD evaluations deliberately
                # do not fit or use a rejector.  Clear the inherited rejector
                # feature ablation so validation cannot reject an otherwise
                # valid max-softmax run, and make the evaluation architecture
                # match the checkpoint produced by the CE-only student recipe.
                discover_args.rejector_feature_mode = "embedding"
                # The discovery source config belongs to the historical
                # rejector pipeline and may request an independent rejection
                # encoder; leaving that request active makes checkpoint
                # loading fail before max-softmax evaluation starts.
                discover_args.rejection_feature_dim = 0
                discover_args.independent_rejection_encoder = False
            discover_args.threshold_policy = "known_coverage"
            discover_args.target_known_coverage = 0.95
            discover_args.skip_clustering = False
            discover_args.cluster_k = "auto"
            discover_args.open_val_ratio = 0.0
            if not (discover_dir / "discovery_report.json").is_file():
                print(f"[seed={seed}] discover arm={arm}, automatic K", flush=True)
                discover(discover_args)
            else:
                print(f"[seed={seed}] reuse existing discovery report arm={arm}", flush=True)

            training = read_json(run_dir / "train_student_config.json")
            metrics = read_json(discover_dir / "discovery_report.json")
            history = read_json(run_dir / "train_history.json")
            train_stats = [entry.get("train", {}) for entry in history]
            arms[arm] = {
                "train_dir": str(run_dir),
                "discover_dir": str(discover_dir),
                "train_config": training,
                "discover_config": read_json(discover_dir / "discover_config.json"),
                "metrics": metrics,
                "best_epoch": training.get("best_epoch"),
                "training_epochs": len(history),
                "kd_loss_by_epoch": [stats.get("kd") for stats in train_stats],
                "kd_target_by_epoch": [stats.get("kd_target") for stats in train_stats],
                "kd_non_target_by_epoch": [stats.get("kd_non_target") for stats in train_stats],
                "kd_non_target_weighted_by_epoch": [stats.get("kd_non_target_weighted") for stats in train_stats],
                "kd_gradient_norm_by_epoch": [
                    stats.get("gradient_audit_grad_norm_kd")
                    for stats in train_stats
                ],
                "student_classifier_update_norm_by_epoch": [
                    stats.get("student_classifier_update_norm")
                    for stats in train_stats
                ],
                "feature_kd_loss_by_epoch": [stats.get("feat_kd") for stats in train_stats],
                "centered_feature_kd_loss_by_epoch": [
                    stats.get("centered_feat_kd") for stats in train_stats
                ],
                "centered_feature_kd_active_fraction_by_epoch": [
                    stats.get("centered_feat_kd_active_fraction") for stats in train_stats
                ],
                "centered_feature_kd_gradient_norm_by_epoch": [
                    stats.get("gradient_audit_grad_norm_centered_feat_kd_term")
                    for stats in train_stats
                ],
                "class_center_feature_kd_loss_by_epoch": [
                    stats.get("class_center_feat_kd") for stats in train_stats
                ],
                "class_center_feature_kd_active_fraction_by_epoch": [
                    stats.get("class_center_feat_kd_active_fraction") for stats in train_stats
                ],
                "class_center_feature_kd_gradient_norm_by_epoch": [
                    stats.get("gradient_audit_grad_norm_class_center_feat_kd_term")
                    for stats in train_stats
                ],
                "class_holdout_proxy_loss_by_epoch": [
                    stats.get("class_holdout_proxy") for stats in train_stats
                ],
                "class_holdout_proxy_active_fraction_by_epoch": [
                    stats.get("class_holdout_proxy_active_fraction") for stats in train_stats
                ],
                "class_holdout_proxy_gradient_norm_by_epoch": [
                    stats.get("gradient_audit_grad_norm_class_holdout_proxy_term")
                    for stats in train_stats
                ],
                "classification_view_consistency_loss_by_epoch": [
                    stats.get("classification_view_consistency") for stats in train_stats
                ],
                "classification_view_consistency_gradient_norm_by_epoch": [
                    stats.get("gradient_audit_grad_norm_classification_view_consistency_term")
                    for stats in train_stats
                ],
                "classification_view_consistency_applied_by_epoch": [
                    stats.get("classification_view_consistency_applied") for stats in train_stats
                ],
                "paired_classification_views_by_epoch": [
                    stats.get("paired_classification_views") for stats in train_stats
                ],
                "kd_weight_applied_by_epoch": [stats.get("kd_uncertainty_weight_applied") for stats in train_stats],
                "kd_quality_weight_applied_by_epoch": [stats.get("kd_quality_weight_applied") for stats in train_stats],
                "kd_weight_std_by_epoch": [stats.get("kd_weight_std") for stats in train_stats],
                "kd_weight_ess_fraction_by_epoch": [stats.get("kd_weight_ess_fraction") for stats in train_stats],
                "kd_selective_applied_by_epoch": [stats.get("kd_selective_applied") for stats in train_stats],
                "kd_selective_active_fraction_by_epoch": [stats.get("kd_selective_active_fraction") for stats in train_stats],
                "kd_target_repair_applied_by_epoch": [stats.get("kd_target_repair_applied") for stats in train_stats],
                "kd_target_repair_mean_by_epoch": [stats.get("kd_target_repair_mean") for stats in train_stats],
                "kd_error_repair_applied_by_epoch": [stats.get("kd_error_repair_applied") for stats in train_stats],
                "kd_error_repair_active_fraction_by_epoch": [stats.get("kd_error_repair_active_fraction") for stats in train_stats],
                "kd_error_repair_mean_by_epoch": [stats.get("kd_error_repair_mean") for stats in train_stats],
                "kd_confidence_target_repair_applied_by_epoch": [stats.get("kd_confidence_target_repair_applied") for stats in train_stats],
                "kd_confidence_target_repair_mean_by_epoch": [stats.get("kd_confidence_target_repair_mean") for stats in train_stats],
                "kd_confidence_target_repair_applied_by_epoch": [stats.get("kd_confidence_target_repair_applied") for stats in train_stats],
                "kd_confidence_target_repair_mean_by_epoch": [stats.get("kd_confidence_target_repair_mean") for stats in train_stats],
                "kd_gradient_norm_by_epoch": [
                    stats.get("gradient_audit_grad_norm_kd")
                    for stats in train_stats
                ],
                "student_classifier_update_norm_by_epoch": [
                    stats.get("student_classifier_update_norm")
                    for stats in train_stats
                ],
            }

        diff = {}
        ignored_differences = {
            "kd_mode", "work_dir", "student_ckpt", "best_epoch",
            "best_val_known_acc", "best_checkpoint_selection_score",
            "best_open_checkpoint_stats", "transform_profile_requested",
        }
        for arm in arm_names:
            if arm == "standard":
                continue
            arm_diff = config_differences(
                arms["standard"]["train_config"], arms[arm]["train_config"]
            )
            allowed_differences = set(ignored_differences)
            # In the isolated CE/KD-only profile, the control arm is defined
            # by alpha_kd=0 while the two KD arms use the common positive
            # coefficient.  This is an intentional treatment difference,
            # not evidence that the remaining training conditions diverged.
            if options.objective_profile == "ce_only" and arm == "ce_only":
                allowed_differences.add("alpha_kd")
            if options.objective_profile == "ce_centered_feature_kd":
                allowed_differences.add("alpha_centered_feat_kd")
            if options.objective_profile == "ce_class_center_feature_kd":
                allowed_differences.add("alpha_class_center_feat_kd")
            if options.objective_profile == "ce_class_holdout_proxy":
                allowed_differences.add("alpha_class_holdout_proxy")
            if options.objective_profile == "ce_classification_view_consistency":
                allowed_differences.add("alpha_classification_view_consistency")
            if options.objective_profile == "ce_srd" and arm == "srd":
                allowed_differences.add("kd_mode")
            algorithm_diffs = {
                key: values for key, values in arm_diff.items()
                if key not in allowed_differences
            }
            if algorithm_diffs:
                raise RuntimeError(
                    f"unexpected training config differences for standard vs {arm}, "
                    f"seed {seed}: {algorithm_diffs}"
                )
            diff[arm] = arm_diff
        control_arm = "ce_only" if options.objective_profile == "ce_only" else "no_kd"
        if options.include_no_kd or options.objective_profile == "ce_only":
            no_kd_diffs = config_differences(arms["standard"]["train_config"], arms[control_arm]["train_config"])
            allowed_no_kd_diffs = {
                key: values for key, values in no_kd_diffs.items()
                if key not in {"alpha_kd", "alpha_centered_feat_kd", "alpha_class_center_feat_kd", "alpha_class_holdout_proxy", "work_dir", "student_ckpt", "best_epoch", "best_val_known_acc", "best_checkpoint_selection_score", "best_open_checkpoint_stats", "transform_profile_requested"}
            }
            if allowed_no_kd_diffs:
                raise RuntimeError(f"unexpected control config differences for seed {seed}: {allowed_no_kd_diffs}")
        completed_epoch_counts = {arms[arm]["training_epochs"] for arm in arm_names}
        if len(completed_epoch_counts) != 1:
            raise RuntimeError(f"comparison arms did not complete the same number of epochs for seed {seed}: {completed_epoch_counts}")
        if any(float(arms[arm]["train_config"].get("alpha_feat_kd", -1)) != 0.0 for arm in arm_names):
            raise RuntimeError(f"feature KD coefficient was not zero for seed {seed}")
        for arm in arm_names:
            if float(arms[arm]["train_config"].get("alpha_centered_feat_kd", -1)) != centered_alpha_by_arm[arm]:
                raise RuntimeError(f"unexpected centered feature KD coefficient for {arm}, seed {seed}")
            if float(arms[arm]["train_config"].get("alpha_class_center_feat_kd", -1)) != class_center_alpha_by_arm[arm]:
                raise RuntimeError(f"unexpected class-center feature KD coefficient for {arm}, seed {seed}")
            if float(arms[arm]["train_config"].get("alpha_class_holdout_proxy", -1)) != class_holdout_alpha_by_arm[arm]:
                raise RuntimeError(f"unexpected class-holdout proxy coefficient for {arm}, seed {seed}")
            if float(arms[arm]["train_config"].get("alpha_classification_view_consistency", -1)) != view_consistency_alpha_by_arm[arm]:
                raise RuntimeError(f"unexpected view-consistency coefficient for {arm}, seed {seed}")
            if bool(arms[arm]["train_config"].get("paired_classification_views", False)) != (options.objective_profile == "ce_classification_view_consistency"):
                raise RuntimeError(f"unexpected paired-view setting for {arm}, seed {seed}")
        if options.include_no_kd or options.objective_profile == "ce_only":
            if float(arms[control_arm]["train_config"].get("alpha_kd", -1)) != 0.0:
                raise RuntimeError(f"control arm has a nonzero logits KD coefficient for seed {seed}")
        if options.objective_profile == "ce_only":
            for key, value in arms[control_arm]["train_config"].items():
                if (
                    key.startswith("alpha_")
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and float(value) != 0.0
                ):
                    raise RuntimeError(f"CE-only control has active auxiliary coefficient {key}={value}")
        standard_arm = "standard" if "standard" in arms else "no_kd"
        if any(arms[standard_arm]["kd_weight_applied_by_epoch"]):
            raise RuntimeError(f"standard-KD arm unexpectedly applied uncertainty weights for seed {seed}")
        weighted_arm = (
            "uncertainty_decoupled"
            if options.objective_profile == "ua_dkd"
            else "quality_aware"
            if options.objective_profile == "quality_aware"
            else "uncertainty"
        )
        weighted_flag = (
            "kd_quality_weight_applied_by_epoch"
            if options.objective_profile == "quality_aware"
            else "kd_weight_applied_by_epoch"
        )
        if not all(arms[weighted_arm][weighted_flag]):
            raise RuntimeError(f"weighted KD arm did not apply weights in every epoch for seed {seed}")
        if any(value is None or value <= 1e-8 for value in arms[weighted_arm]["kd_weight_std_by_epoch"]):
            raise RuntimeError(f"weighted KD weights have no measurable spread for seed {seed}")
        if any(value is None or value <= 0.0 for value in arms[weighted_arm]["kd_loss_by_epoch"]):
            raise RuntimeError(f"weighted KD loss path was not active for seed {seed}")
        if options.objective_profile in {"ua_dkd", "quality_aware"}:
            for arm in ("decoupled", weighted_arm):
                for key in (
                    "kd_target_by_epoch",
                    "kd_non_target_by_epoch",
                    "kd_non_target_weighted_by_epoch",
                    "kd_gradient_norm_by_epoch",
                    "student_classifier_update_norm_by_epoch",
                ):
                    values = arms[arm][key]
                    if len(values) != arms[arm]["training_epochs"] or any(v is None for v in values):
                        raise RuntimeError(f"missing {key} mechanism audit for {arm}, seed {seed}")
                if any(value <= 0.0 for value in arms[arm]["kd_gradient_norm_by_epoch"]):
                    raise RuntimeError(f"{arm} KD has zero classifier gradient in seed {seed}")
                if any(value <= 0.0 for value in arms[arm]["student_classifier_update_norm_by_epoch"]):
                    raise RuntimeError(f"{arm} student classifier did not update in seed {seed}")
        if "standard" in arms and any(value is None or value <= 0.0 for value in arms["standard"]["kd_loss_by_epoch"]):
            raise RuntimeError(f"standard-KD loss path was not active for seed {seed}")
        if options.objective_profile == "ce_centered_feature_kd":
            centered_losses = arms["centered_feature"]["centered_feature_kd_loss_by_epoch"]
            centered_fractions = arms["centered_feature"]["centered_feature_kd_active_fraction_by_epoch"]
            centered_gradients = arms["centered_feature"]["centered_feature_kd_gradient_norm_by_epoch"]
            if any(value is None or value <= 0.0 for value in centered_losses):
                raise RuntimeError(f"centered feature KD loss path was not active in seed {seed}")
            if any(value is None or value <= 0.0 for value in centered_fractions):
                raise RuntimeError(f"centered feature KD had no repeated-class rows in seed {seed}")
            if any(value is None or value <= 0.0 for value in centered_gradients):
                raise RuntimeError(f"centered feature KD produced no audited gradient in seed {seed}")
        if options.objective_profile == "ce_class_center_feature_kd":
            class_center_losses = arms["class_center_feature"]["class_center_feature_kd_loss_by_epoch"]
            class_center_fractions = arms["class_center_feature"]["class_center_feature_kd_active_fraction_by_epoch"]
            class_center_gradients = arms["class_center_feature"]["class_center_feature_kd_gradient_norm_by_epoch"]
            if any(value is None or value <= 0.0 for value in class_center_losses):
                raise RuntimeError(f"class-center feature KD loss path was not active in seed {seed}")
            if any(value is None or value <= 0.0 for value in class_center_fractions):
                raise RuntimeError(f"class-center feature KD had no labelled rows in seed {seed}")
            if any(value is None or value <= 0.0 for value in class_center_gradients):
                raise RuntimeError(f"class-center feature KD produced no audited gradient in seed {seed}")
        if options.objective_profile == "ce_class_holdout_proxy":
            holdout_losses = arms["class_holdout"]["class_holdout_proxy_loss_by_epoch"]
            holdout_fractions = arms["class_holdout"]["class_holdout_proxy_active_fraction_by_epoch"]
            holdout_gradients = arms["class_holdout"]["class_holdout_proxy_gradient_norm_by_epoch"]
            if any(value is None or value <= 0.0 for value in holdout_losses):
                raise RuntimeError(f"class-holdout proxy loss path was not active in seed {seed}")
            if any(value is None or value <= 0.0 for value in holdout_fractions):
                raise RuntimeError(f"class-holdout proxy had no held-out rows in seed {seed}")
            if any(value is None or value <= 0.0 for value in holdout_gradients):
                raise RuntimeError(f"class-holdout proxy produced no audited gradient in seed {seed}")
        if options.objective_profile == "ce_classification_view_consistency":
            for arm in arm_names:
                paired = arms[arm]["paired_classification_views_by_epoch"]
                if len(paired) != arms[arm]["training_epochs"] or not all(paired):
                    raise RuntimeError(f"paired view stream was not active for {arm}, seed {seed}")
            consistency_arm = arms["view_consistency"]
            losses = consistency_arm["classification_view_consistency_loss_by_epoch"]
            gradients = consistency_arm["classification_view_consistency_gradient_norm_by_epoch"]
            applied = consistency_arm["classification_view_consistency_applied_by_epoch"]
            if any(value is None or value <= 0.0 for value in losses + gradients):
                raise RuntimeError(f"view-consistency loss or gradient was inactive in seed {seed}")
            if not all(applied):
                raise RuntimeError(f"view-consistency treatment was not applied in every epoch in seed {seed}")
            for arm in ("standard", "uncertainty"):
                if any(arms[arm]["classification_view_consistency_applied_by_epoch"]):
                    raise RuntimeError(f"view-consistency leaked into control arm {arm}, seed {seed}")
        if options.objective_profile == "ce_selective_kd":
            selective_active = arms["selective"]["kd_selective_active_fraction_by_epoch"]
            selective_applied = arms["selective"]["kd_selective_applied_by_epoch"]
            if any(value is None or value <= 0.0 for value in selective_active):
                raise RuntimeError(f"selective KD had no teacher-correct samples in seed {seed}")
            if not all(selective_applied):
                raise RuntimeError(f"selective KD was not applied in every epoch for seed {seed}")
            for key in ("kd_gradient_norm_by_epoch", "student_classifier_update_norm_by_epoch"):
                values = arms["selective"][key]
                if any(value is None or value <= 0.0 for value in values):
                    raise RuntimeError(f"selective KD missing effective {key} in seed {seed}")
        if options.objective_profile == "ce_srd":
            srd_losses = arms["srd"]["kd_loss_by_epoch"]
            srd_gradients = arms["srd"]["kd_gradient_norm_by_epoch"]
            if any(value is None or value <= 0.0 for value in srd_losses):
                raise RuntimeError(f"SRD loss path was not active in seed {seed}")
            if any(value is None or value <= 0.0 for value in srd_gradients):
                raise RuntimeError(f"SRD produced no student-encoder gradient in seed {seed}")
        if options.objective_profile == "ce_uncertainty_target_repair":
            repair_applied = arms["target_repair"]["kd_target_repair_applied_by_epoch"]
            repair_mean = arms["target_repair"]["kd_target_repair_mean_by_epoch"]
            repair_gradients = arms["target_repair"]["kd_gradient_norm_by_epoch"]
            repair_updates = arms["target_repair"]["student_classifier_update_norm_by_epoch"]
            if not all(repair_applied):
                raise RuntimeError(f"uncertainty target repair was not applied in every epoch in seed {seed}")
            if any(value is None or value <= 0.0 for value in repair_mean):
                raise RuntimeError(f"uncertainty target repair had zero strength in seed {seed}")
            if any(value is None or value <= 0.0 for value in repair_gradients + repair_updates):
                raise RuntimeError(f"uncertainty target repair produced no effective student update in seed {seed}")
        if options.objective_profile == "ce_uncertainty_error_repair":
            for arm_name in ("hard_error_repair", "error_repair"):
                repair = arms[arm_name]
                applied = repair["kd_error_repair_applied_by_epoch"]
                active = repair["kd_error_repair_active_fraction_by_epoch"]
                means = repair["kd_error_repair_mean_by_epoch"]
                gradients = repair["kd_gradient_norm_by_epoch"]
                updates = repair["student_classifier_update_norm_by_epoch"]
                if not all(applied):
                    raise RuntimeError(f"{arm_name} was not applied in every epoch in seed {seed}")
                if any(value is None or value <= 0.0 for value in active + means):
                    raise RuntimeError(f"{arm_name} had no active teacher-error rows in seed {seed}")
                if any(value is None or value <= 0.0 for value in gradients + updates):
                    raise RuntimeError(f"{arm_name} produced no effective student update in seed {seed}")
        if options.objective_profile == "ce_confidence_target_repair":
            repair = arms["confidence_repair"]
            applied = repair["kd_confidence_target_repair_applied_by_epoch"]
            means = repair["kd_confidence_target_repair_mean_by_epoch"]
            gradients = repair["kd_gradient_norm_by_epoch"]
            updates = repair["student_classifier_update_norm_by_epoch"]
            if not all(applied):
                raise RuntimeError(f"confidence target repair was not applied every epoch in seed {seed}")
            if any(value is None or value <= 0.0 for value in means + gradients + updates):
                raise RuntimeError(f"confidence target repair had no strength or effective update in seed {seed}")
        for arm in arm_names:
            report = arms[arm]["metrics"]
            if report.get("cluster_k") is None or report.get("clustering_skipped"):
                raise RuntimeError(f"automatic-K clustering did not complete for {arm}, seed {seed}")
            coverage = report.get("calibration_known_accept_rate")
            if coverage is None or abs(float(coverage) - 0.95) > 0.02:
                raise RuntimeError(f"known-validation calibration missed target coverage for {arm}, seed {seed}: {coverage}")

        result = {
            "question": (
                "Does MC-epistemic weighting of logits KD improve semantic-hard novel-class discovery over unweighted KL on the same MC-mean teacher logits?"
                if options.kd_uncertainty_source == "mc_epistemic"
                else "Does quality-aware teacher true-class confidence weighting improve semantic-hard novel-class discovery over standard KL?"
                if options.objective_profile == "quality_aware"
                else "Does class-centered feature KD improve student representation and novel-class discovery over standard logits KD, with uncertainty-KD retained as the existing comparison?"
                if options.objective_profile == "ce_centered_feature_kd"
                else "Does class-center feature KD improve between-class student representation and novel-class discovery over standard logits KD, with uncertainty-KD retained as the existing comparison?"
                if options.objective_profile == "ce_class_center_feature_kd"
                else "Does a known-only class-holdout support proxy improve student representation and novel-class discovery over standard logits KD, with uncertainty-KD retained as the existing comparison?"
                if options.objective_profile == "ce_class_holdout_proxy"
                else "Does teacher-correct selective logits KD improve student representation and novel-class discovery over standard logits KD, with uncertainty-KD retained as the existing comparison?"
                if options.objective_profile == "ce_selective_kd"
                else "Does semantic representational distillation through the frozen teacher classifier improve student representation and novel-class discovery over standard logits KD?"
                if options.objective_profile == "ce_srd"
                else "Does uncertainty target repair improve student representation and novel-class discovery over standard logits KD, with uncertainty-KD retained as the existing comparison?"
                if options.objective_profile == "ce_uncertainty_target_repair"
                else "Does teacher-error-only uncertainty target repair improve student representation and novel-class discovery over standard logits KD, with uncertainty-KD retained as the existing comparison?"
                if options.objective_profile == "ce_uncertainty_error_repair"
                else "Does teacher-confidence target repair improve student representation and novel-class discovery over standard logits KD, with uncertainty-KD retained as the existing comparison?"
                if options.objective_profile == "ce_confidence_target_repair"
                else "Does paired known-label classification view consistency improve student representation and novel-class discovery over standard logits KD?"
                if options.objective_profile == "ce_classification_view_consistency"
                else "Does teacher-uncertainty weighting of logits KD improve semantic-hard novel-class discovery over standard KL, conditional on the fixed current training pipeline?"
            ),
            "seed": int(seed),
            "split": str(split_path),
            "teacher_checkpoint": str(teacher_ckpt),
            "objective_profile": options.objective_profile,
            "kd_uncertainty_source": options.kd_uncertainty_source,
            "kd_mc_samples": int(options.kd_mc_samples),
            "kd_logits_source": options.kd_logits_source,
            "single_changed_factor": (
                "CE-only vs CE+standard logits KD vs CE+uncertainty-weighted logits KD"
                if options.objective_profile == "ce_only"
                else "standard logits KD vs standard logits KD + class-centered feature KD vs uncertainty-KD"
                if options.objective_profile == "ce_centered_feature_kd"
                else "standard logits KD vs standard logits KD + class-center feature KD vs uncertainty-KD"
                if options.objective_profile == "ce_class_center_feature_kd"
                else "standard logits KD vs standard logits KD + class-holdout support proxy vs uncertainty-KD"
                if options.objective_profile == "ce_class_holdout_proxy"
                else "standard logits KD vs teacher-correct selective logits KD vs uncertainty-KD"
                if options.objective_profile == "ce_selective_kd"
                else "standard logits KD vs SRD cross-network KL vs uncertainty-weighted logits KD"
                if options.objective_profile == "ce_srd"
                else "standard logits KD vs uncertainty target repair vs uncertainty-KD"
                if options.objective_profile == "ce_uncertainty_target_repair"
                else "standard logits KD vs teacher-error-only uncertainty target repair vs uncertainty-KD"
                if options.objective_profile == "ce_uncertainty_error_repair"
                else "standard logits KD vs teacher-confidence target repair vs uncertainty-KD"
                if options.objective_profile == "ce_confidence_target_repair"
                else "paired-view standard logits KD vs paired-view logits KD + fixed classification feature consistency vs paired-view uncertainty-KD"
                if options.objective_profile == "ce_classification_view_consistency"
                else "alpha_kd=0 vs standard logits KD vs uncertainty-weighted logits KD"
                if options.include_no_kd
                else "kd_mode: standard vs decoupled vs uncertainty_decoupled"
                if options.objective_profile == "ua_dkd"
                else "kd_mode: standard vs decoupled vs quality_aware"
                if options.objective_profile == "quality_aware"
                else "kd_mode: standard vs uncertainty"
            ),
            "feature_kd": "disabled in all arms to isolate logits KD",
            "centered_feature_kd": (
                "0.1 in centered_feature arm only; known-label class-centered backbone feature geometry"
                if options.objective_profile == "ce_centered_feature_kd" else "disabled"
            ),
            "class_center_feature_kd": (
                "0.1 in class_center_feature arm only; known-label class-center backbone geometry"
                if options.objective_profile == "ce_class_center_feature_kd" else "disabled"
            ),
            "class_holdout_proxy": (
                "0.1 in class_holdout arm only; known-label held-out-class support-margin proxy on shared student features"
                if options.objective_profile == "ce_class_holdout_proxy" else "disabled"
            ),
            "selective_kd": (
                "teacher-prediction-correct samples only in selective arm"
                if options.objective_profile == "ce_selective_kd" else "disabled"
            ),
            "srd": (
                "alpha_kd * KL(teacher logits || frozen teacher classifier applied to student backbone features); replaces standard logits KD in srd arm"
                if options.objective_profile == "ce_srd" else "disabled"
            ),
            "uncertainty_target_repair": (
                "q=(1-u) teacher_soft_target + u one_hot(known_label) in target_repair arm"
                if options.objective_profile == "ce_uncertainty_target_repair" else "disabled"
            ),
            "uncertainty_error_repair": (
                "soft repair uses u; hard_error_repair uses coefficient 1; both only where teacher argmax is wrong"
                if options.objective_profile == "ce_uncertainty_error_repair" else "disabled"
            ),
            "confidence_target_repair": (
                "q=p_teacher(y)*p_teacher_T + (1-p_teacher(y))*one_hot(y), with detached temperature-1 true-class confidence in confidence_repair arm only"
                if options.objective_profile == "ce_confidence_target_repair" else "disabled"
            ),
            "classification_view_consistency": (
                "0.1 in view_consistency arm only; cosine consistency on paired known-label shared student classification features"
                if options.objective_profile == "ce_classification_view_consistency" else "disabled"
            ),
            "no_kd_control_definition": ("alpha_kd=0; all other supervised and auxiliary objectives remain active" if options.include_no_kd else None),
            "ce_only_control_definition": ("all numeric alpha_* coefficients are zero, discovery/outlier training is disabled, and evaluation uses max_softmax" if options.objective_profile == "ce_only" else None),
            "other_training_conditions": ("CE/KD-only known-class training; identical config except declared KD treatment and run/result-derived fields" if options.objective_profile in {"ce_only", "ce_centered_feature_kd", "ce_class_center_feature_kd", "ce_class_holdout_proxy", "ce_selective_kd", "ce_srd", "ce_uncertainty_target_repair", "ce_uncertainty_error_repair", "ce_confidence_target_repair", "ce_classification_view_consistency"} else "matched mixed-pool uncertainty-PU and rejection feature-margin pipeline; identical config except declared KD treatment and run/result-derived fields"),
            "checkpoint_selection": "known validation accuracy only",
            "threshold_calibration": "known validation only, target 95% coverage",
            "clustering": "automatic K; K selected from unlabeled candidate geometry; oracle-K metrics are separate upper-bound diagnostics",
            "pool_or_test_labels_used_for_training_or_selection": False,
            "training_config_differences": diff,
            "arms": arms,
        }
        write_json(result_path, result)
        all_results[str(seed)] = str(result_path)

    if options.dry_run:
        print(
            json.dumps(
                {"dry_run": True, "validated_seeds": sorted(all_results)},
                indent=2,
            ),
            flush=True,
        )
        return

    summary_path = ROOT / "analysis" / f"{options.tag}_summary.json"
    previous_results = read_json(summary_path).get("seeds", {}) if summary_path.exists() else {}
    previous_results.update(all_results)
    expected_seeds = set(int(seed) for seed in options.seeds)
    completed_seeds = {int(seed) for seed in previous_results}
    status = "completed" if completed_seeds == expected_seeds else "partial"
    write_json(summary_path, {
        "seeds": previous_results,
        "planned_seeds": sorted(expected_seeds),
        "objective_profile": options.objective_profile,
        "kd_uncertainty_source": options.kd_uncertainty_source,
        "kd_mc_samples": int(options.kd_mc_samples),
        "kd_logits_source": options.kd_logits_source,
        "single_changed_factor": (
            "CE-only vs CE+standard logits KD vs CE+uncertainty-weighted logits KD"
            if options.objective_profile == "ce_only"
            else "standard logits KD vs standard logits KD + class-centered feature KD vs uncertainty-KD"
            if options.objective_profile == "ce_centered_feature_kd"
            else "standard logits KD vs standard logits KD + class-center feature KD vs uncertainty-KD"
            if options.objective_profile == "ce_class_center_feature_kd"
            else "standard logits KD vs standard logits KD + class-holdout support proxy vs uncertainty-KD"
            if options.objective_profile == "ce_class_holdout_proxy"
            else "standard logits KD vs teacher-correct selective logits KD vs uncertainty-KD"
            if options.objective_profile == "ce_selective_kd"
            else "standard logits KD vs SRD cross-network KL vs uncertainty-weighted logits KD"
            if options.objective_profile == "ce_srd"
            else "standard logits KD vs uncertainty target repair vs uncertainty-KD"
            if options.objective_profile == "ce_uncertainty_target_repair"
            else "paired-view standard logits KD vs paired-view logits KD + fixed classification feature consistency vs paired-view uncertainty-KD"
            if options.objective_profile == "ce_classification_view_consistency"
            else "alpha_kd and kd_mode"
            if options.include_no_kd
            else "kd_mode: standard vs decoupled vs uncertainty_decoupled"
            if options.objective_profile == "ua_dkd"
            else "kd_mode: standard vs decoupled vs quality_aware"
            if options.objective_profile == "quality_aware"
            else "kd_mode"
        ),
        "status": status,
    })
    print(json.dumps({"summary": str(summary_path), "results": all_results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
