"""Registered CE encoder-LR stability screen (seed 2199).

The runner is intentionally split into preflight and run modes. It refuses to
overwrite any split, report, or run directory and never opens sealed-monitor
rows unless every planned arm completes and all artifacts are frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.models import ResNet18_Weights

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import (  # noqa: E402
    OpenSetCIFAR100,
    build_transforms,
    split_known_train_selection_monitor_indices,
)
from scripts.make_cifar100_splits import build_protocols, read_cifar100_taxonomy  # noqa: E402
from train import (  # noqa: E402
    build_model,
    build_teacher_optimizer_groups,
    dataset_source_keys,
    fit_student,
    fit_teacher,
    load_checkpoint,
    parse_args,
    set_seed,
)

SEED = 2199
TAG = "team_a_ce_encoder_lr_stability_20261206_s2199"
SPLIT_PATH = ROOT / f"splits/semantic_hard/seed{SEED}/cifar100_60_40_semantic_hard.json"
RUN_ROOT = ROOT / "runs" / TAG
ANALYSIS_ROOT = ROOT / "analysis"
PROTOCOL_PATH = ANALYSIS_ROOT / f"{TAG}_protocol.json"
REPORT_PATH = ANALYSIS_ROOT / f"{TAG}.json"
SCALES = {"lr1": 1.0, "lr01": 0.1}
ARMS = ("teacher_lr01", "teacher_lr1", "student_lr01", "student_lr1")


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest().upper()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def candidate_split(data_root: Path):
    fine, coarse, mapping = read_cifar100_taxonomy(data_root)
    split = build_protocols(fine, coarse, mapping, SEED)["semantic_hard"]
    if len(split["known_classes"]) != 60 or len(split["novel_classes"]) != 40:
        raise ValueError("registered candidate is not 60/40")
    counts = {i: 0 for i in range(20)}
    for class_id in split["known_classes"]:
        counts[int(mapping[int(class_id)])] += 1
    if set(counts.values()) != {3}:
        raise ValueError("candidate violates semantic-hard 3-known-per-coarse rule")
    for existing in (ROOT / "splits/semantic_hard").glob("seed*/cifar100_60_40_semantic_hard.json"):
        if existing.resolve() == SPLIT_PATH.resolve():
            continue
        old = json.loads(existing.read_text(encoding="utf-8"))
        if set(map(int, old["known_classes"])) == set(map(int, split["known_classes"])):
            raise ValueError(f"seed {SEED} duplicates known classes from {existing}")
    return split


def _arm_dir(arm: str) -> Path:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    return RUN_ROOT / arm


def build_arm_args(arm: str):
    role = "teacher" if arm.startswith("teacher_") else "student"
    scale = 0.1 if arm.endswith("lr01") else 1.0
    flags = ["train_teacher" if role == "teacher" else "train_student", "--pretrained",
             "--known-monitor-split", "--fail-on-collapsed-known-features"]
    flags.append("--known-only-teacher-data" if role == "teacher" else "--known-only-student-data")
    flags.append("--paired-teacher-loader-rng" if role == "teacher" else "--dedicated-student-loader-rng")
    args = parse_args(flags)
    args.dataset = "cifar100"
    args.data_root = str(ROOT / "data")
    args.split_path = str(SPLIT_PATH)
    args.seed = SEED
    args.model_seed = 7319
    args.num_known = 60
    args.image_size = 64
    args.transform_profile = "cifar"
    args.batch_size = 64
    args.num_workers = 0
    args.backbone = "resnet18"
    args.teacher_backbone = "resnet18"
    if hasattr(args, "student_backbone"):
        args.student_backbone = "resnet18"
    args.epochs = 4
    args.lr = 1e-3
    args.encoder_lr_scale = scale
    args.encoder_lr_decay = 1.0
    args.weight_decay = 1e-4
    args.freeze_bn_stats = True
    args.proj_dim = 128
    args.dropout = 0.2
    args.rejection_feature_dim = 0
    args.structure_feature_dim = 0
    args.teacher_ema_decay = 0.0
    args.known_split_mode = "stratified"
    args.work_dir = str(_arm_dir(arm))
    args.teacher_ckpt = str(_arm_dir("teacher_lr01") / "teacher.pt")
    if role == "student":
        args.alpha_kd = 0.0
        args.kd_mode = "standard"
        args.temperature = 2.0
        args.audit_loss_gradients = False
    for key, value in vars(args).items():
        if key.startswith("alpha_") and isinstance(value, (int, float)):
            setattr(args, key, 0.0)
    if role == "student":
        args.alpha_kd = 0.0
        args.student_ckpt = str(_arm_dir(arm) / "student.pt")
    args.open_val_ratio = 0.0
    args.calibration_ratio = 0.0
    args.limit_train = args.limit_val = args.limit_test = args.limit_discovery = 0
    return args


def validate_recipes(recipes: dict[str, object]) -> None:
    for arm, args in recipes.items():
        active = {
            key: float(value) for key, value in vars(args).items()
            if key.startswith("alpha_") and isinstance(value, (int, float)) and float(value) != 0.0
        }
        if active:
            raise ValueError(f"{arm} has active loss coefficients: {active}")
        if not args.pretrained or args.backbone != "resnet18" or args.epochs != 4:
            raise ValueError(f"{arm} recipe drift")
        if args.encoder_lr_scale != (0.1 if arm.endswith("lr01") else 1.0):
            raise ValueError(f"{arm} has incorrect encoder LR scale")
        if not args.fail_on_collapsed_known_features or not args.known_monitor_split:
            raise ValueError(f"{arm} is missing the required isolation/health guards")
    for command in ("teacher", "student"):
        low = recipes[f"{command}_lr01"]
        high = recipes[f"{command}_lr1"]
        excluded = {"encoder_lr_scale", "work_dir", "student_ckpt"}
        low_values = {k: v for k, v in vars(low).items() if k not in excluded}
        high_values = {k: v for k, v in vars(high).items() if k not in excluded}
        if low_values != high_values:
            raise ValueError(f"{command} LR pair differs outside the registered scale/output paths")


def model_preflight() -> dict:
    weight = Path(torch.hub.get_dir()) / "checkpoints" / Path(ResNet18_Weights.DEFAULT.url).name
    if not weight.is_file():
        raise FileNotFoundError(f"pretrained ResNet-18 weights missing: {weight}")
    weight_hash = digest(weight)
    expected_prefix = Path(ResNet18_Weights.DEFAULT.url).name.split("-")[-1].split(".")[0].upper()
    if not weight_hash.startswith(expected_prefix):
        raise ValueError("pretrained ResNet-18 checksum does not match torchvision URL")

    def make_model():
        return build_model(60, backbone="resnet18", proj_dim=128, dropout=0.2,
                           pretrained=True, cifar_stem=False, rejection_feature_dim=0,
                           structure_feature_dim=0)

    set_seed(7319)
    teacher = make_model()
    set_seed(7319)
    student = make_model()
    left, right = teacher.state_dict(), student.state_dict()
    if left.keys() != right.keys() or any(left[k].shape != right[k].shape for k in left):
        raise ValueError("teacher/student synthetic checkpoint structure mismatch")
    student.load_state_dict(left, strict=True)

    optimizer_checks = {}
    for scale in (1.0, 0.1):
        groups = build_teacher_optimizer_groups(teacher, 1e-3, scale)
        mapping = {id(p): float(group["lr"]) for group in groups for p in group["params"]}
        enc_ids = {id(p) for p in teacher.encoder.parameters() if p.requires_grad}
        all_ids = {id(p) for p in teacher.parameters() if p.requires_grad}
        if set(mapping) != all_ids or len(mapping) != sum(len(g["params"]) for g in groups):
            raise ValueError("teacher optimizer groups do not cover trainable parameters exactly once")
        if any(mapping[p] != 1e-3 * scale for p in enc_ids):
            raise ValueError("teacher encoder optimizer LR scale was not applied")
        if any(mapping[p] != 1e-3 for p in all_ids - enc_ids):
            raise ValueError("teacher head optimizer LR changed unexpectedly")
        optimizer_checks[str(scale)] = {"unique_trainable_parameters": len(mapping),
                                        "encoder_lr": 1e-3 * scale, "head_lr": 1e-3}
    return {"pretrained_weights": str(weight), "pretrained_sha256": weight_hash,
            "strict_teacher_student_state_load": True, "optimizer_checks": optimizer_checks}


def role_manifest(split: dict) -> dict:
    source = OpenSetCIFAR100(
        str(ROOT / "data"), split["known_classes"], train=True,
        transform=build_transforms(64, train=False, profile="cifar", cifar_stats="cifar100"),
        download=False, include_unknown=False,
    )
    known_map = {int(raw): i for i, raw in enumerate(split["known_classes"])}
    labels = [known_map[int(source.base.targets[index])] for index in source.allowed_indices]
    train_idx, selection_idx, monitor_idx = split_known_train_selection_monitor_indices(labels, SEED)
    indices = {"train": train_idx, "selection": selection_idx, "monitor": monitor_idx}
    if {k: len(v) for k, v in indices.items()} != {"train": 27000, "selection": 1500, "monitor": 1500}:
        raise ValueError("role counts do not match registration")
    sets = {key: set(map(int, values)) for key, values in indices.items()}
    if sets["train"] & sets["selection"] or sets["train"] & sets["monitor"] or sets["selection"] & sets["monitor"]:
        raise ValueError("known data roles overlap")
    class_counts = {}
    for role, values in indices.items():
        per_class = {}
        for index in values:
            raw = known_map[int(source.base.targets[source.allowed_indices[int(index)]])]
            per_class[raw] = per_class.get(raw, 0) + 1
        class_counts[role] = sorted(per_class.values())
        expected = 450 if role == "train" else 25
        if len(per_class) != 60 or set(per_class.values()) != {expected}:
            raise ValueError(f"{role} is not class-balanced at {expected} per class")
    hashes = {}
    for role, values in indices.items():
        keys = dataset_source_keys(Subset(source, values))
        payload = json.dumps(keys, ensure_ascii=False, separators=(",", ":"), default=str)
        # The training config calls the selection role "val"; retain that
        # canonical key so its provenance hash can be compared byte-for-byte.
        config_role = "val" if role == "selection" else role
        hashes[config_role] = hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()
    return {"source": source, "indices": indices, "hashes": hashes,
            "counts": {k: len(v) for k, v in indices.items()}, "class_count_check": True}


def monitor_metrics(model, source, monitor_indices, device) -> dict:
    dataset = Subset(source, monitor_indices)
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    logits_rows, feature_rows, label_rows = [], [], []
    model.eval()
    with torch.inference_mode():
        for images, labels, *_ in loader:
            output = model(images.to(device))
            logits_rows.append(output["logits"].float().cpu())
            feature_rows.append(output["features"].float().cpu())
            label_rows.append(labels.long().cpu())
    logits, features, labels = torch.cat(logits_rows), torch.cat(feature_rows), torch.cat(label_rows)
    probs = torch.softmax(logits, dim=1)
    onehot = F.one_hot(labels, num_classes=logits.shape[1]).float()
    confidence, prediction = probs.max(dim=1)
    ece = 0.0
    for bin_index in range(15):
        lower, upper = bin_index / 15.0, (bin_index + 1) / 15.0
        mask = (confidence >= lower) & ((confidence < upper) if bin_index < 14 else (confidence <= upper))
        if mask.any():
            ece += float(mask.float().mean() * (confidence[mask].mean() - prediction[mask].eq(labels[mask]).float().mean()).abs())
    normalized = F.normalize(features, dim=1)
    centers = []
    within = []
    for cls in range(logits.shape[1]):
        members = normalized[labels == cls]
        center = F.normalize(members.mean(dim=0, keepdim=True), dim=1)[0]
        centers.append(center)
        within.extend((1.0 - members @ center).tolist())
    centers = torch.stack(centers)
    similarities = centers @ centers.T
    similarities.fill_diagonal_(-torch.inf)
    within_mean = float(np.mean(within))
    nearest_distance = float((1.0 - similarities.max(dim=1).values).mean())
    return {"samples": int(labels.numel()), "accuracy": float(prediction.eq(labels).float().mean()),
            "nll": float(F.cross_entropy(logits, labels)),
            "brier": float(((probs - onehot) ** 2).sum(dim=1).mean()), "ece_15_bin": ece,
            "normalized_within_class_cosine_distance": within_mean,
            "nearest_center_distance": nearest_distance, "center_margin": nearest_distance - within_mean}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Run checks without writing split or training")
    parser.add_argument("--run", action="store_true", help="Execute the registered four-arm screen")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.preflight == args.run:
        parser.error("choose exactly one of --preflight or --run")
    if any(path.exists() for path in (SPLIT_PATH, RUN_ROOT, PROTOCOL_PATH, REPORT_PATH)):
        raise FileExistsError("refusing to overwrite an existing split/run/protocol/report")
    data_root = ROOT / "data"
    if not (data_root / "cifar-100-python/train").is_file() or not (data_root / "cifar-100-python/meta").is_file():
        raise FileNotFoundError("CIFAR-100 train/meta files are required")
    split = candidate_split(data_root)
    recipes = {arm: build_arm_args(arm) for arm in ARMS}
    validate_recipes(recipes)
    model_check = model_preflight()
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested but unavailable")
    result = {"registered_tag": TAG, "seed": SEED, "candidate_unique": True,
              "split_written": False, "training_started": False, "device": device,
              "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
              "model_preflight": model_check,
              "arm_scales": {arm: recipes[arm].encoder_lr_scale for arm in ARMS}}
    if args.preflight:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    split_sha, manifest = persist_and_verify_split(split)
    result.update({"split_written": True, "split_sha256": split_sha,
                   "role_counts": manifest["counts"], "role_source_key_sha256": manifest["hashes"],
                   "training_started": True, "monitor_accessed": False})
    write_json(PROTOCOL_PATH, result)
    RUN_ROOT.mkdir(parents=True, exist_ok=False)
    device_obj = torch.device(device)
    statuses = {}
    for arm in ARMS:
        arm_args = recipes[arm]
        if arm.startswith("student_"):
            teacher_path = _arm_dir("teacher_lr01") / "teacher.pt"
            if not teacher_path.is_file():
                raise FileNotFoundError("stable teacher checkpoint is required for student API input")
            arm_args.teacher_ckpt = str(teacher_path)
        try:
            if arm.startswith("teacher_"):
                fit_teacher(arm_args)
                checkpoint = _arm_dir(arm) / "teacher.pt"
                config_path = _arm_dir(arm) / "train_teacher_config.json"
            else:
                fit_student(arm_args)
                checkpoint = _arm_dir(arm) / "student.pt"
                config_path = _arm_dir(arm) / "train_student_config.json"
            history_path = _arm_dir(arm) / "train_history.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            history = json.loads(history_path.read_text(encoding="utf-8"))
            if config.get("known_monitor_role_source_key_sha256") != manifest["hashes"]:
                raise ValueError(f"{arm} saved data-role hashes differ from registration")
            if len(history) != 4 or not checkpoint.is_file():
                raise ValueError(f"{arm} did not complete four epochs/save its checkpoint")
            statuses[arm] = {"status": "complete", "checkpoint": str(checkpoint),
                             "checkpoint_sha256": digest(checkpoint), "config_sha256": digest(config_path),
                             "history_sha256": digest(history_path),
                             "best_epoch": config.get("best_epoch"),
                             "best_selection_accuracy": config.get("best_val_known_acc"),
                             "selection_geometry_by_epoch": [row.get("validation_geometry") for row in history],
                             "first_batch_ce_encoder_gradient_by_epoch": [row.get("train", {}).get("ce_encoder_gradient_norm_first_batch") for row in history]}
        except RuntimeError as exc:
            failure = _arm_dir(arm) / "known_representation_guard_failure.json"
            if not failure.is_file():
                raise
            statuses[arm] = json.loads(failure.read_text(encoding="utf-8"))
        result["arm_status"] = statuses
        write_json(PROTOCOL_PATH, result)

    all_complete = all(statuses.get(arm, {}).get("status") == "complete" for arm in ARMS)
    if all_complete:
        for arm, checkpoint_key in (("teacher_lr01", "teacher"), ("teacher_lr1", "teacher"),
                                    ("student_lr01", "student"), ("student_lr1", "student")):
            ckpt = _arm_dir(arm) / ("teacher.pt" if checkpoint_key == "teacher" else "student.pt")
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)
        result["all_checkpoints_frozen"] = True
        write_json(PROTOCOL_PATH, result)
        source = manifest["source"]
        metrics = {}
        for arm in ARMS:
            if arm.startswith("teacher_"):
                model = build_model(60, backbone="resnet18", proj_dim=128, dropout=0.2,
                                    pretrained=False, cifar_stem=False, rejection_feature_dim=0,
                                    structure_feature_dim=0)
                ckpt = _arm_dir(arm) / "teacher.pt"
            else:
                model = build_model(60, backbone="resnet18", proj_dim=128, dropout=0.2,
                                    pretrained=False, cifar_stem=False, rejection_feature_dim=0,
                                    structure_feature_dim=0)
                ckpt = _arm_dir(arm) / "student.pt"
            load_checkpoint(model, ckpt, device_obj,
                            expected_known_classes=split["known_classes"],
                            expected_novel_classes=split["novel_classes"])
            metrics[arm] = monitor_metrics(model.to(device_obj), source, manifest["indices"]["monitor"], device_obj)
        result["monitor_accessed"] = True
        result["monitor_metrics"] = metrics
    else:
        result["monitor_accessed"] = False
        result["monitor_metrics"] = None
    teacher_delta = None
    student_delta = None
    for command, low_arm, high_arm in (("teacher", "teacher_lr01", "teacher_lr1"),
                                       ("student", "student_lr01", "student_lr1")):
        lo, hi = statuses.get(low_arm, {}), statuses.get(high_arm, {})
        healthy = lambda status: status.get("status") == "complete" and all(
            row.get("feature_finite") and not row.get("feature_is_collapsed")
            for row in status.get("selection_geometry_by_epoch", [])
        ) and all((value is not None and np.isfinite(float(value)) and float(value) > 0.0)
                  for value in status.get("first_batch_ce_encoder_gradient_by_epoch", []))
        if command == "teacher":
            teacher_delta = {"scale_1_collapsed": hi.get("status") == "aborted_known_representation_collapse",
                             "scale_0.1_healthy": healthy(lo)}
            teacher_delta["narrow_support_for_scale_0.1"] = bool(teacher_delta["scale_1_collapsed"] and teacher_delta["scale_0.1_healthy"])
        else:
            student_delta = {"scale_1_collapsed": hi.get("status") == "aborted_known_representation_collapse",
                             "scale_0.1_healthy": healthy(lo)}
            student_delta["narrow_support_for_scale_0.1"] = bool(student_delta["scale_1_collapsed"] and student_delta["scale_0.1_healthy"])
    result["within_entry_point_lr_comparison"] = {"teacher": teacher_delta, "student": student_delta}
    write_json(REPORT_PATH, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def persist_and_verify_split(split: dict):
    if SPLIT_PATH.exists():
        raise FileExistsError(SPLIT_PATH)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=False)
    SPLIT_PATH.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    split_sha = digest(SPLIT_PATH)
    manifest = role_manifest(split)
    return split_sha, manifest


if __name__ == "__main__":
    main()
