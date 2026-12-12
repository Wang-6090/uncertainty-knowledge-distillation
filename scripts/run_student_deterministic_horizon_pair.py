"""Run a deterministic, known-only fixed-horizon CE versus standard-KD study.

The four-epoch CE replay is reused as an existing anchor. This runner first
fits a four-epoch KD anchor, then fresh 15-epoch CE and KD arms. It does not
resume checkpoints, fit a teacher, or construct unknown/test datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import OpenSetCIFAR100, build_transforms, split_known_indices  # noqa: E402
from scripts.audit_frozen_student_classification_impact import (  # noqa: E402
    classification_values,
    resolved_path,
)
from scripts.audit_srd_scale_geometry import summarize as summarize_geometry  # noqa: E402
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402
from scripts.run_teacher_budget_student_transfer import (  # noqa: E402
    build_student_config,
    extract,
    make_args,
    read_json,
)
from train import fit_student  # noqa: E402


SEED = 2189
EPOCHS = 15
EXPECTED_SPLIT_SHA256 = "28E70D4F056BEBFFC6B1B0AB87462EF4BDF0ED8322F89003BE51C0E3AC65BE67"
CE_REPLAY_DIRS = (
    ROOT / "runs/team_a_student_deterministic_replay_20261203_s2189_replay_a",
    ROOT / "runs/team_a_student_deterministic_replay_20261203_s2189_replay_b",
)
CE_REPLAY_REPORT = ROOT / "analysis/team_a_student_deterministic_replay_20261203_s2189.json"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def history_signature(path: Path) -> list[dict[str, float]]:
    history = read_json(path)
    return [
        {
            "epoch": int(row["epoch"]),
            "known_acc": float(row["validation"]["known_acc"]),
            "train_ce": float(row["train"]["ce"]),
            "train_kd": float(row["train"]["kd"]),
        }
        for row in history[:4]
    ]


def require_deterministic_environment() -> dict[str, Any]:
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if workspace not in {":4096:8", ":16:8"}:
        raise ValueError(
            "set CUBLAS_WORKSPACE_CONFIG=:4096:8 (or :16:8) before starting Python"
        )
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return {
        "torch_use_deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "cudnn_allow_tf32": False,
        "cuda_matmul_allow_tf32": False,
        "cublas_workspace_config": workspace,
    }


def validate_ce_replay(expected_config: dict[str, Any], teacher_checkpoint: Path) -> dict[str, Any]:
    if not CE_REPLAY_REPORT.is_file():
        raise FileNotFoundError(f"required deterministic CE replay report missing: {CE_REPLAY_REPORT}")
    report = read_json(CE_REPLAY_REPORT)
    if not report.get("replay_pass") or not report.get("deterministic_kernels"):
        raise ValueError("registered four-epoch deterministic CE replay did not pass")
    if report.get("split_sha256") != EXPECTED_SPLIT_SHA256:
        raise ValueError("CE replay report split hash differs from this protocol")
    signatures = []
    config_hashes = []
    run_specific_fields = {
        "epochs", "work_dir", "student_ckpt", "teacher_ckpt",
        "best_val_known_acc", "best_checkpoint_selection_score",
        "discovery_pool_known_proportion",
    }
    for replay_dir in CE_REPLAY_DIRS:
        config_path = replay_dir / "train_student_config.json"
        history_path = replay_dir / "train_history.json"
        checkpoint_path = replay_dir / "student.pt"
        if not all(path.is_file() for path in (config_path, history_path, checkpoint_path)):
            raise FileNotFoundError(f"incomplete registered CE replay: {replay_dir}")
        saved = read_json(config_path)
        if resolved_path(saved.get("teacher_ckpt", "")) != teacher_checkpoint:
            raise ValueError(f"CE replay teacher path mismatch: {replay_dir}")
        for field, expected in expected_config.items():
            if field in run_specific_fields:
                continue
            if saved.get(field) != expected:
                raise ValueError(f"CE replay config mismatch for {field}: {replay_dir}")
        if int(saved.get("epochs", -1)) != 4 or float(saved.get("alpha_kd", -1)) != 0.0:
            raise ValueError(f"CE replay config has unexpected horizon/objective: {replay_dir}")
        signatures.append(history_signature(history_path))
        config_hashes.append(digest(config_path))
    if signatures[0] != signatures[1]:
        raise ValueError("the two registered deterministic CE replay histories differ")
    return {
        "report_sha256": digest(CE_REPLAY_REPORT),
        "run_dirs": [str(path) for path in CE_REPLAY_DIRS],
        "config_sha256": config_hashes,
        "signature": signatures[0],
        "checkpoint_sha256": [digest(path / "student.pt") for path in CE_REPLAY_DIRS],
    }


def compare_early_history(reference: list[dict[str, float]], candidate_path: Path) -> dict[str, Any]:
    candidate = history_signature(candidate_path)
    if len(reference) != 4 or len(candidate) != 4:
        raise ValueError("early-history comparison requires exactly four epochs per arm")
    deltas = [
        {key: new[key] - old[key] for key in ("known_acc", "train_ce", "train_kd")}
        for old, new in zip(reference, candidate)
    ]
    passed = all(abs(delta) <= 1e-6 for row in deltas for delta in row.values())
    return {"reference": reference, "candidate": candidate, "deltas": deltas, "pass_1e_6": passed}


def run(args: argparse.Namespace) -> dict[str, Any]:
    split_path = resolved_path(args.split_path)
    source_path = resolved_path(args.student_source_config)
    teacher_dir = resolved_path(args.teacher_run_dir)
    teacher_config_path = teacher_dir / "train_teacher_config.json"
    teacher_history_path = teacher_dir / "train_history.json"
    teacher_checkpoint = teacher_dir / "teacher.pt"
    required = [split_path, source_path, teacher_config_path, teacher_history_path, teacher_checkpoint]
    absent = [path for path in required if not path.is_file()]
    if absent:
        raise FileNotFoundError("registered input missing: " + ", ".join(map(str, absent)))

    split_bytes = split_path.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest().upper()
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise ValueError("registered semantic-hard split SHA-256 mismatch")
    split = json.loads(split_bytes)
    known_classes, novel_classes = list(split["known_classes"]), list(split["novel_classes"])
    if (split.get("protocol") != "semantic_hard"
            or int(split.get("metadata", {}).get("seed", -1)) != SEED
            or len(known_classes) != 60 or len(novel_classes) != 40
            or len(set(known_classes)) != 60 or set(known_classes) & set(novel_classes)):
        raise ValueError("split must be the registered disjoint semantic-hard CIFAR-100 60/40 split")

    teacher_config = read_json(teacher_config_path)
    teacher_history = read_json(teacher_history_path)
    teacher_payload = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False)
    if (int(teacher_config.get("seed", -1)) != SEED
            or resolved_path(teacher_config.get("split_path", "")) != split_path
            or int(teacher_config.get("epochs", -1)) != 15
            or not teacher_config.get("known_only_teacher_data")
            or teacher_config.get("dataset") != "cifar100"
            or len(teacher_history) != 15
            or teacher_payload.get("known_classes") != known_classes
            or teacher_payload.get("novel_classes") != novel_classes):
        raise ValueError("online teacher is not the registered known-only seed-matched checkpoint")

    source = read_json(source_path)
    if (source.get("dataset") != "cifar100" or int(source.get("num_known", -1)) != 60
            or source.get("backbone") != "resnet18" or int(source.get("epochs", -1)) != 4
            or source.get("transform_profile") != "cifar"
            or source.get("checkpoint_selection") != "known_acc"
            or float(source.get("calibration_ratio", 0.0)) != 0.0):
        raise ValueError("student source config is not the registered four-epoch known-only recipe")
    for field in ("dataset", "data_root", "num_known", "image_size", "transform_profile", "batch_size"):
        if teacher_config.get(field) != source.get(field):
            raise ValueError(f"teacher/student mismatch for shared protocol field {field}")
    if teacher_config.get("backbone") != source.get("teacher_backbone"):
        raise ValueError("online teacher architecture does not match student teacher_backbone")

    configs = {
        "ce_15ep": build_student_config(source, SEED, split_path, 0.0),
        "kd_4ep_anchor": build_student_config(source, SEED, split_path, 1.0),
        "kd_15ep": build_student_config(source, SEED, split_path, 1.0),
    }
    for config in configs.values():
        config.update({"known_only_student_data": True, "dedicated_student_loader_rng": True})
    configs["ce_15ep"]["epochs"] = EPOCHS
    configs["kd_4ep_anchor"]["epochs"] = 4
    configs["kd_15ep"]["epochs"] = EPOCHS
    recipe_reference = {key: value for key, value in configs["ce_15ep"].items()
                        if key not in {"alpha_kd", "epochs"}}
    for name, config in configs.items():
        normalized = {key: value for key, value in config.items() if key not in {"alpha_kd", "epochs"}}
        if normalized != recipe_reference:
            raise ValueError(f"student arms differ outside registered KD activation/horizon: {name}")

    replay = validate_ce_replay(configs["ce_15ep"], teacher_checkpoint)
    run_dirs = {
        "kd_4ep_anchor": ROOT / "runs" / f"{args.tag}_s{SEED}_kd_4ep_anchor",
        "ce_15ep": ROOT / "runs" / f"{args.tag}_s{SEED}_ce_15ep",
        "kd_15ep": ROOT / "runs" / f"{args.tag}_s{SEED}_kd_15ep",
    }
    protocol_path = ROOT / "analysis" / f"{args.tag}_s{SEED}_protocol.json"
    output_path = resolved_path(args.output)
    existing = [path for path in [*run_dirs.values(), protocol_path, output_path] if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite experiment artifacts: " + ", ".join(map(str, existing)))

    data_root = Path(source["data_root"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    known_data = OpenSetCIFAR100(
        str(data_root), known_classes, train=True,
        transform=build_transforms(int(source["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    train_indices, val_indices = split_known_indices(len(known_data), 0.1, SEED)
    if (len(train_indices), len(val_indices)) != (27000, 3000):
        raise ValueError("expected exactly 27,000 known-train and 3,000 known-validation rows")
    requested_device = str(source.get("device", "auto"))
    resolved_device = (
        "cuda" if requested_device == "auto" and torch.cuda.is_available()
        else "cpu" if requested_device == "auto"
        else requested_device
    )

    dry_run = {
        "dry_run": True,
        "purpose": "deterministic fixed-horizon known-only CE versus standard-KD comparison",
        "seed": SEED,
        "split_sha256": split_sha,
        "known_train_samples": len(train_indices),
        "known_validation_samples": len(val_indices),
        "requested_device": requested_device,
        "resolved_device": resolved_device,
        "teacher_fit_calls": 0,
        "unknown_test_dataset_constructed": False,
        "arms": {name: {"epochs": config["epochs"], "alpha_kd": config["alpha_kd"],
                         "teacher": str(teacher_checkpoint), "config": config}
                 for name, config in configs.items()},
        "reused_ce_anchor": replay,
        "new_outputs": {name: str(path) for name, path in run_dirs.items()},
        "proposed_comparisons": {
            "ce_15ep_first_four_vs": str(CE_REPLAY_DIRS[0]),
            "kd_15ep_first_four_vs": str(run_dirs["kd_4ep_anchor"]),
        },
        "interpretation_boundary": "fixed fresh-fit horizon comparison; not checkpoint continuation and not population confirmation",
    }
    if args.dry_run:
        return dry_run

    deterministic_settings = require_deterministic_environment()
    protocol = {
        **{key: value for key, value in dry_run.items() if key != "dry_run"},
        "protocol_path": str(protocol_path),
        "source_config": {"path": str(source_path), "sha256": digest(source_path)},
        "teacher_config": {"path": str(teacher_config_path), "sha256": digest(teacher_config_path)},
        "teacher_checkpoint": {"path": str(teacher_checkpoint), "sha256": digest(teacher_checkpoint)},
        "split": {"path": str(split_path), "sha256": split_sha},
        "runner_sha256": digest(Path(__file__).resolve()),
        "determinism_settings": deterministic_settings,
        "primary_metric": "paired known-validation accuracy of each arm's best known_acc checkpoint",
        "secondary_metrics": ["known-validation NLL", "representation geometry"],
        "early_replay_gate": {"metrics": ["known_acc", "train_ce", "train_kd"], "absolute_tolerance": 1e-6},
        "stop_rules": [
            "if early replay fails, do not interpret 15-epoch differences as horizon effects",
            "do not scan epochs, seeds, learning rates, KD weights, or temperatures",
            "do not evaluate unknown/test data or run discovery from this split",
        ],
    }
    write_json(protocol_path, protocol)
    print(f"[registered] {protocol_path}", flush=True)
    for name in ("kd_4ep_anchor", "ce_15ep", "kd_15ep"):
        run_dir = run_dirs[name]
        print(f"[fit] {name}: epochs={configs[name]['epochs']} alpha_kd={configs[name]['alpha_kd']}", flush=True)
        fit_student(make_args(configs[name], run_dir, teacher_checkpoint))
        expected_epochs = int(configs[name]["epochs"])
        required_artifacts = [run_dir / "student.pt", run_dir / "train_history.json", run_dir / "train_student_config.json"]
        missing = [path for path in required_artifacts if not path.is_file()]
        if missing:
            raise FileNotFoundError("training artifact missing: " + ", ".join(map(str, missing)))
        if len(read_json(required_artifacts[1])) != expected_epochs:
            raise ValueError(f"training history length mismatch for {name}")
        saved = read_json(required_artifacts[2])
        if (not saved.get("known_only_student_data") or not saved.get("dedicated_student_loader_rng")
                or int(saved.get("epochs", -1)) != expected_epochs
                or float(saved.get("alpha_kd", -1)) != float(configs[name]["alpha_kd"])):
            raise ValueError(f"saved training config violates protocol: {name}")

    early_replay = {
        "ce_15ep": compare_early_history(replay["signature"], run_dirs["ce_15ep"] / "train_history.json"),
        "kd_15ep": compare_early_history(
            history_signature(run_dirs["kd_4ep_anchor"] / "train_history.json"),
            run_dirs["kd_15ep"] / "train_history.json",
        ),
    }
    validation_loader = DataLoader(
        Subset(known_data, val_indices), batch_size=int(source["batch_size"]),
        shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metrics, validation_ids = {}, {}
    for arm in ("ce_15ep", "kd_15ep"):
        model = load_teacher(
            run_dirs[arm] / "train_student_config.json", run_dirs[arm] / "student.pt", device,
        )[2]
        value = extract(model, validation_loader, device)
        validation_ids[arm] = value["indices"]
        cls = classification_values(value["logits"], value["labels"])
        metrics[arm] = {
            "samples": len(value["labels"]),
            "accuracy": float(cls["correct"].mean()),
            "nll": float(cls["nll"].mean()),
            "geometry": summarize_geometry(value["features"], torch.as_tensor(value["labels"]), 60),
        }
    if not torch.equal(validation_ids["ce_15ep"], validation_ids["kd_15ep"]):
        raise ValueError("CE and KD validation sample identities differ")

    histories = {arm: read_json(run_dirs[arm] / "train_history.json") for arm in ("ce_15ep", "kd_15ep")}
    kd_history = histories["kd_15ep"]
    kd_mechanism_valid = all(
        float(row["train"].get(key, 0.0)) > 0.0
        for row in kd_history
        for key in ("kd", "gradient_audit_grad_norm_kd", "student_classifier_update_norm")
    )
    delta = {
        "accuracy_kd_minus_ce": metrics["kd_15ep"]["accuracy"] - metrics["ce_15ep"]["accuracy"],
        "nll_kd_minus_ce": metrics["kd_15ep"]["nll"] - metrics["ce_15ep"]["nll"],
        "known_validation_sample_count": len(val_indices),
    }
    result = {
        "purpose": protocol["purpose"],
        "seed": SEED,
        "split_sha256": split_sha,
        "known_only_student_data": True,
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "teacher_fit_calls": 0,
        "determinism_settings": deterministic_settings,
        "metrics": metrics,
        "kd_minus_ce": delta,
        "early_replay": early_replay,
        "kd_mechanism_valid_every_epoch": kd_mechanism_valid,
        "histories": {
            arm: [{"epoch": int(row["epoch"]), "known_acc": float(row["validation"]["known_acc"]),
                  "train_ce": float(row["train"]["ce"]), "train_kd": float(row["train"]["kd"])}
                  for row in histories[arm]]
            for arm in histories
        },
        "valid_for_fixed_horizon_interpretation": all(item["pass_1e_6"] for item in early_replay.values()) and kd_mechanism_valid,
        "no_downstream_unknown_or_test_evaluation_authorized": True,
        "interpretation_boundary": "single registered split; fixed fresh-fit horizon contrast only, not a population estimate or checkpoint continuation",
    }
    write_json(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-path", default="splits/semantic_hard/seed2189/cifar100_60_40_semantic_hard.json")
    parser.add_argument("--student-source-config", default="runs/team_a_frozen_encoder_student_transfer_20261128_s2184_ce_only/train_student_config.json")
    parser.add_argument("--teacher-run-dir", default="runs/team_a_teacher_ema_20261201_s2189_confirmation")
    parser.add_argument("--tag", default="team_a_student_deterministic_horizon_20261203")
    parser.add_argument("--output", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = str(ROOT / "analysis" / f"{args.tag}_s{SEED}.json")
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
