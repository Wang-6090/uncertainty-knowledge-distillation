"""Registered known-only Born-Again CE student-teacher screen (seed 2198).

The runner refuses existing outputs. A dry run validates the fixed recipes and
model compatibility without writing a split or instantiating a dataset. Training
uses only known CIFAR-100 train images; the sealed monitor is opened only after
all three checkpoints and configs have been frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import (  # noqa: E402
    OpenSetCIFAR100,
    build_transforms,
    split_known_train_selection_monitor_indices,
)
from scripts.make_cifar100_splits import build_protocols, read_cifar100_taxonomy  # noqa: E402
from train import build_model, fit_student, fit_teacher, load_checkpoint, parse_args, set_seed  # noqa: E402
from torchvision.models import ResNet18_Weights  # noqa: E402

SEED = 2198
TAG = "team_a_born_again_student_teacher_20261206_s2198"
RUN_ROOT = ROOT / "runs"
SPLIT_PATH = ROOT / "splits/semantic_hard/seed2198/cifar100_60_40_semantic_hard.json"
ANALYSIS_ROOT = ROOT / "analysis"
PROTOCOL_PATH = ANALYSIS_ROOT / f"{TAG}_protocol.json"
REPORT_PATH = ANALYSIS_ROOT / f"{TAG}.json"
RUN_DIRS = {
    "g0_ce_teacher": RUN_ROOT / f"{TAG}_g0_ce_teacher",
    "g1_ce_only": RUN_ROOT / f"{TAG}_g1_ce_only",
    "g1_born_again_kd": RUN_ROOT / f"{TAG}_g1_born_again_kd",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _base_args(command: str, role: str, alpha_kd: float = 0.0):
    flags = [command, "--pretrained", "--known-monitor-split"]
    flags += ["--known-only-teacher-data" if role == "teacher" else "--known-only-student-data"]
    if role == "student":
        flags.append("--dedicated-student-loader-rng")
    args = parse_args(flags)
    args.dataset = "cifar100"
    args.data_root = str(ROOT / "data")
    args.split_path = str(SPLIT_PATH)
    args.seed = SEED
    args.model_seed = None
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
    args.lr = 0.001
    args.weight_decay = 0.0001
    args.freeze_bn_stats = True
    args.proj_dim = 128
    args.dropout = 0.2
    args.rejection_feature_dim = 0
    args.structure_feature_dim = 0
    args.teacher_ema_decay = 0.0 if role == "teacher" else getattr(args, "teacher_ema_decay", 0.0)
    args.work_dir = str(RUN_DIRS["g0_ce_teacher"] if role == "teacher" else RUN_DIRS["g1_ce_only"])
    args.teacher_ckpt = str(RUN_DIRS["g0_ce_teacher"] / "teacher.pt")
    if role == "student":
        args.student_ckpt = str(Path(args.work_dir) / "student.pt")
        args.temperature = 2.0
        args.kd_mode = "standard"
        args.alpha_kd = float(alpha_kd)
    # This project has accumulated many optional objectives. Make the effective
    # recipe robust to nonzero parser defaults, not merely to today's defaults.
    for name, value in vars(args).items():
        if name.startswith("alpha_") and isinstance(value, (int, float)):
            setattr(args, name, 0.0)
    if role == "student":
        args.alpha_kd = float(alpha_kd)
        args.audit_loss_gradients = True
    # Ensure no optional evaluation/training pool can be selected by a default.
    for name in ("discovery_pool", "joint_discovery", "matched_discovery_pool", "temperature_calibration"):
        if hasattr(args, name):
            setattr(args, name, False)
    args.limit_train = 0
    args.limit_val = 0
    args.limit_test = 0
    args.limit_discovery = 0
    args.open_val_ratio = 0.0
    args.calibration_ratio = 0.0
    return args


def _validate_recipe(args, role: str, alpha_kd: float = 0.0) -> None:
    active = {
        key: float(value)
        for key, value in vars(args).items()
        if key.startswith("alpha_") and isinstance(value, (int, float)) and float(value) != 0.0
    }
    allowed = {"alpha_kd": 1.0} if role == "student" and alpha_kd == 1.0 else {}
    if active != allowed:
        raise ValueError(f"unexpected active loss coefficients for {role}: {active}")
    if args.pretrained is not True or args.backbone != "resnet18" or args.epochs != 4:
        raise ValueError(f"recipe drift for {role}")
    if args.num_workers != 0 or args.image_size != 64 or not args.freeze_bn_stats:
        raise ValueError(f"data/runtime recipe drift for {role}")
    if role == "teacher" and args.teacher_ema_decay != 0.0:
        raise ValueError("G0 teacher EMA must be disabled")
    if role == "student" and (args.kd_mode != "standard" or args.temperature != 2.0):
        raise ValueError("G1 must use standard logits KD at T=2")


def build_recipes():
    g0 = _base_args("train_teacher", "teacher")
    g1_ce = _base_args("train_student", "student", 0.0)
    g1_kd = _base_args("train_student", "student", 1.0)
    g1_ce.work_dir = str(RUN_DIRS["g1_ce_only"])
    g1_ce.student_ckpt = str(RUN_DIRS["g1_ce_only"] / "student.pt")
    g1_kd.work_dir = str(RUN_DIRS["g1_born_again_kd"])
    g1_kd.student_ckpt = str(RUN_DIRS["g1_born_again_kd"] / "student.pt")
    for args, role, kd in ((g0, "teacher", 0.0), (g1_ce, "student", 0.0), (g1_kd, "student", 1.0)):
        _validate_recipe(args, role, kd)
    ref = {k: v for k, v in vars(g1_ce).items() if k not in {"alpha_kd", "work_dir", "student_ckpt"}}
    test = {k: v for k, v in vars(g1_kd).items() if k not in {"alpha_kd", "work_dir", "student_ckpt"}}
    if ref != test:
        raise ValueError("G1 recipes differ outside registered alpha_kd/output paths")
    return g0, g1_ce, g1_kd


def _ensure_model_compatibility() -> dict:
    weight_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(ResNet18_Weights.DEFAULT.url).name
    if not weight_path.is_file():
        raise FileNotFoundError(f"registered pretrained weights are not cached: {weight_path}")
    weight_sha = digest(weight_path)
    expected_sha = Path(ResNet18_Weights.DEFAULT.url).name.split("-")[-1].split(".")[0].upper()
    if not weight_sha.startswith(expected_sha):
        raise ValueError("cached ResNet-18 pretrained weights do not match the torchvision URL hash")
    set_seed(SEED)
    teacher = build_model(60, backbone="resnet18", proj_dim=128, dropout=0.2, pretrained=True,
                          cifar_stem=False, rejection_feature_dim=0, structure_feature_dim=0)
    set_seed(SEED)
    student = build_model(60, backbone="resnet18", proj_dim=128, dropout=0.2, pretrained=True,
                          cifar_stem=False, rejection_feature_dim=0, structure_feature_dim=0)
    left, right = teacher.state_dict(), student.state_dict()
    if left.keys() != right.keys() or any(left[k].shape != right[k].shape for k in left):
        raise ValueError("G0-to-G1 state-dict keys/shapes are not identical")
    if any(not torch.equal(left[k].cpu(), right[k].cpu()) for k in left):
        raise ValueError("paired G1 initialization does not reproduce from the fixed seed")
    student.load_state_dict(left, strict=True)
    return {"state_dict_entries": len(left), "keys_and_shapes_identical": True,
            "paired_initialization_identical": True, "synthetic_strict_load": True,
            "pretrained_weights": str(weight_path),
            "pretrained_weights_sha256": weight_sha}


def _load_split_or_build(data_root: Path, *, write: bool):
    fine, coarse, mapping = read_cifar100_taxonomy(data_root)
    candidate = build_protocols(fine, coarse, mapping, SEED)["semantic_hard"]
    if len(candidate["known_classes"]) != 60 or len(candidate["novel_classes"]) != 40:
        raise ValueError("seed 2198 does not define a 60/40 split")
    counts = {i: 0 for i in range(20)}
    for class_id in candidate["known_classes"]:
        counts[int(mapping[int(class_id)])] += 1
    if set(counts.values()) != {3}:
        raise ValueError("seed 2198 fails semantic-hard 3-known-per-coarse validation")
    for old in (ROOT / "splits/semantic_hard").glob("seed*/cifar100_60_40_semantic_hard.json"):
        if old.resolve() == SPLIT_PATH.resolve():
            continue
        value = json.loads(old.read_text(encoding="utf-8"))
        if set(map(int, value["known_classes"])) == set(map(int, candidate["known_classes"])):
            raise ValueError(f"seed 2198 duplicates existing known-class set: {old}")
    if write:
        if SPLIT_PATH.exists():
            raise FileExistsError(SPLIT_PATH)
        write_json(SPLIT_PATH, candidate)
    return candidate


def _path_guard() -> None:
    blocked = [path for path in [SPLIT_PATH, PROTOCOL_PATH, REPORT_PATH, *RUN_DIRS.values()] if path.exists()]
    if blocked:
        raise FileExistsError("refusing to overwrite: " + ", ".join(map(str, blocked)))


def _sha_roles(dataset, indices):
    # This operates on subset metadata only; it does not fetch images or labels.
    from train import dataset_source_keys
    result = {}
    for role, rows in indices.items():
        keys = dataset_source_keys(Subset(dataset, rows))
        payload = json.dumps(keys, ensure_ascii=False, separators=(",", ":"), default=str)
        result[role] = hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()
    return result


def _metrics(logits: torch.Tensor, features: torch.Tensor, labels: torch.Tensor) -> dict:
    logits = logits.float()
    labels = labels.long()
    probs = torch.softmax(logits, dim=1)
    nll = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    onehot = torch.nn.functional.one_hot(labels, num_classes=logits.shape[1]).float()
    confidence, pred = probs.max(dim=1)
    ece = torch.zeros((), dtype=torch.float64)
    for i in range(15):
        lo, hi = i / 15.0, (i + 1) / 15.0
        mask = (confidence >= lo) & ((confidence < hi) if i < 14 else (confidence <= hi))
        if mask.any():
            ece += mask.double().mean() * (confidence[mask].mean() - pred[mask].eq(labels[mask]).float().mean()).abs().double()
    normalized = torch.nn.functional.normalize(features.float(), dim=1)
    global_center = normalized.mean(dim=0)
    total_scatter = ((normalized - global_center) ** 2).sum()
    between_scatter = torch.zeros((), dtype=normalized.dtype)
    within_cosine = []
    for cls in labels.unique(sorted=True):
        members = normalized[labels == cls]
        mean = members.mean(dim=0)
        cosine_center = torch.nn.functional.normalize(mean.unsqueeze(0), dim=1)[0]
        within_cosine.extend((1.0 - members @ cosine_center).tolist())
        between_scatter += len(members) * ((mean - global_center) ** 2).sum()
    return {
        "accuracy": float(pred.eq(labels).float().mean()),
        "nll": float(nll.mean()),
        "brier": float(((probs - onehot) ** 2).sum(dim=1).mean()),
        "ece_15_bin": float(ece),
        "normalized_within_class_cosine_distance": float(np.mean(within_cosine)),
        "between_total_scatter_ratio": float(between_scatter / total_scatter.clamp_min(1e-12)),
        "samples": int(labels.numel()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate recipes, paths, data, and model compatibility only")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    _path_guard()
    g0, g1_ce, g1_kd = build_recipes()
    compatibility = _ensure_model_compatibility()
    data_root = ROOT / "data"
    candidate = _load_split_or_build(data_root, write=False)
    data_present = (data_root / "cifar-100-python/train").is_file() and (data_root / "cifar-100-python/meta").is_file()
    if not data_present:
        raise FileNotFoundError("CIFAR-100 train/meta files are required for the registered run")
    if not torch.cuda.is_available() and args.device == "cuda":
        raise RuntimeError("CUDA was explicitly requested but unavailable")
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    if args.dry_run:
        print(json.dumps({
            "dry_run": True, "seed": SEED, "semantic_hard": True,
            "known_classes": len(candidate["known_classes"]), "novel_classes": len(candidate["novel_classes"]),
            "duplicate_known_set": False, "split_written": False, "data_files_present": data_present,
            "device": device, "cuda_available": torch.cuda.is_available(), "torch": torch.__version__,
            "model_compatibility": compatibility,
            "arms": {"g0_ce_teacher": {"work_dir": str(RUN_DIRS["g0_ce_teacher"]), "alpha_unc": g0.alpha_unc,
                         "teacher_ema_decay": g0.teacher_ema_decay},
                     "g1_ce_only": {"alpha_kd": g1_ce.alpha_kd, "work_dir": str(RUN_DIRS["g1_ce_only"])},
                     "g1_born_again_kd": {"alpha_kd": g1_kd.alpha_kd, "work_dir": str(RUN_DIRS["g1_born_again_kd"])}},
            "monitor_image_reads": 0, "training_started": False,
        }, indent=2, ensure_ascii=False))
        return

    split = _load_split_or_build(data_root, write=True)
    split_sha = digest(SPLIT_PATH)
    transform = build_transforms(64, train=False, profile="cifar", cifar_stats="cifar100")
    source = OpenSetCIFAR100(str(data_root), split["known_classes"], train=True,
                             transform=transform, download=False, include_unknown=False)
    known_map = {int(raw): i for i, raw in enumerate(split["known_classes"])}
    labels = [known_map[int(source.base.targets[idx])] for idx in source.allowed_indices]
    train_idx, selection_idx, monitor_idx = split_known_train_selection_monitor_indices(labels, SEED)
    roles = {"train": train_idx, "val": selection_idx, "monitor": monitor_idx}
    role_hashes = _sha_roles(source, roles)
    if (len(train_idx), len(selection_idx), len(monitor_idx)) != (27000, 1500, 1500):
        raise ValueError("unexpected train/selection/monitor role sizes")
    protocol = {
        "purpose": "registered known-only Born-Again student-teacher screen",
        "seed": SEED, "split_path": str(SPLIT_PATH), "split_sha256": split_sha,
        "known_classes": split["known_classes"], "novel_classes": split["novel_classes"],
        "role_counts": {k: len(v) for k, v in roles.items()}, "role_source_key_sha256": role_hashes,
        "monitor_read_before_all_checkpoints_frozen": False,
        "unknown_or_test_datasets_constructed": False,
        "model_compatibility": compatibility, "device": device,
    }
    write_json(PROTOCOL_PATH, protocol)
    g0.work_dir = str(RUN_DIRS["g0_ce_teacher"])
    g0.teacher_ckpt = str(RUN_DIRS["g0_ce_teacher"] / "teacher.pt")
    fit_teacher(g0)
    g0_ckpt = RUN_DIRS["g0_ce_teacher"] / "teacher.pt"
    if not g0_ckpt.is_file():
        raise FileNotFoundError(g0_ckpt)
    protocol["g0_checkpoint_sha256"] = digest(g0_ckpt)
    write_json(PROTOCOL_PATH, protocol)
    g1_ce.teacher_ckpt = str(g0_ckpt)
    g1_kd.teacher_ckpt = str(g0_ckpt)
    fit_student(g1_ce)
    fit_student(g1_kd)
    checkpoints = {
        "g0_ce_teacher": g0_ckpt,
        "g1_ce_only": RUN_DIRS["g1_ce_only"] / "student.pt",
        "g1_born_again_kd": RUN_DIRS["g1_born_again_kd"] / "student.pt",
    }
    for name, path in checkpoints.items():
        if not path.is_file():
            raise FileNotFoundError(path)
    config_paths = {
        "g0_ce_teacher": RUN_DIRS["g0_ce_teacher"] / "train_teacher_config.json",
        "g1_ce_only": RUN_DIRS["g1_ce_only"] / "train_student_config.json",
        "g1_born_again_kd": RUN_DIRS["g1_born_again_kd"] / "train_student_config.json",
    }
    for name, path in config_paths.items():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("known_monitor_role_source_key_sha256") != role_hashes:
            raise ValueError(f"{name} saved role hashes do not match the registered split roles")
        if int(saved.get("best_epoch", 0)) not in range(1, 5):
            raise ValueError(f"{name} has invalid selection epoch")
    protocol["frozen_checkpoint_sha256"] = {name: digest(path) for name, path in checkpoints.items()}
    protocol["frozen_config_sha256"] = {name: digest(path) for name, path in config_paths.items()}
    protocol["all_checkpoints_frozen"] = True
    write_json(PROTOCOL_PATH, protocol)

    # This is the first point at which monitor pixels/labels are loaded.
    monitor = Subset(source, monitor_idx)
    loader = DataLoader(monitor, batch_size=128, shuffle=False, num_workers=0)
    models = {}
    for name in ("g0_ce_teacher", "g1_ce_only", "g1_born_again_kd"):
        config = g0 if name == "g0_ce_teacher" else (g1_ce if name == "g1_ce_only" else g1_kd)
        model = build_model(60, backbone="resnet18", proj_dim=128, dropout=0.2, pretrained=False,
                            cifar_stem=False, rejection_feature_dim=0, structure_feature_dim=0)
        load_checkpoint(model, checkpoints[name], torch.device(device), expected_known_classes=split["known_classes"],
                        expected_novel_classes=split["novel_classes"])
        model.to(device).eval()
        models[name] = model
    logits_by_arm, features_by_arm, labels_ref = {}, {}, None
    with torch.inference_mode():
        for name, model in models.items():
            rows = []
            feature_rows = []
            labels_arm = []
            for images, labels_batch, *_ in loader:
                output = model(images.to(device))
                rows.append(output["logits"].detach().cpu())
                feature_rows.append(output["features"].detach().cpu())
                labels_arm.append(labels_batch.cpu())
            logits_by_arm[name] = torch.cat(rows)
            features_by_arm[name] = torch.cat(feature_rows)
            target = torch.cat(labels_arm)
            if labels_ref is None:
                labels_ref = target
            elif not torch.equal(labels_ref, target):
                raise ValueError("monitor order/labels differ across arms")
    report = {
        "purpose": protocol["purpose"], "seed": SEED, "split_sha256": split_sha,
        "monitor_source_key_sha256": role_hashes["monitor"],
        "unknown_or_test_examples_iterated": False,
        "metrics": {name: _metrics(logits, features_by_arm[name], labels_ref) for name, logits in logits_by_arm.items()},
        "predeclared_gate_vs_g1_ce_only": {},
        "g0_vs_g1_ce_only_diagnostic_deltas": {},
    }
    m = report["metrics"]
    d = lambda x, y, key: m[x][key] - m[y][key]
    histories = {
        "g1_ce_only": json.loads((RUN_DIRS["g1_ce_only"] / "train_history.json").read_text(encoding="utf-8")),
        "g1_born_again_kd": json.loads((RUN_DIRS["g1_born_again_kd"] / "train_history.json").read_text(encoding="utf-8")),
    }
    kd_rows = [row.get("train", {}) for row in histories["g1_born_again_kd"]]
    ce_rows = [row.get("train", {}) for row in histories["g1_ce_only"]]
    kd_mechanism = (len(kd_rows) == 4 and all(
        row.get("kd", 0.0) > 0.0
        and row.get("gradient_audit_grad_norm_kd", 0.0) > 0.0
        and row.get("student_classifier_update_norm", 0.0) > 0.0
        for row in kd_rows
    ))
    ce_mechanism = (len(ce_rows) == 4 and all(
        0.0 * row.get("kd", 0.0) == 0.0
        and 0.0 * row.get("gradient_audit_grad_norm_kd", 0.0) == 0.0
        for row in ce_rows
    ))
    accuracy_delta = d("g1_born_again_kd", "g1_ce_only", "accuracy")
    nll_delta = d("g1_born_again_kd", "g1_ce_only", "nll")
    within_delta = d("g1_born_again_kd", "g1_ce_only", "normalized_within_class_cosine_distance")
    scatter_delta = d("g1_born_again_kd", "g1_ce_only", "between_total_scatter_ratio")
    report["g0_vs_g1_ce_only_diagnostic_deltas"] = {
        key: m["g0_ce_teacher"][key] - m["g1_ce_only"][key]
        for key in ("accuracy", "nll", "brier", "ece_15_bin",
                    "normalized_within_class_cosine_distance", "between_total_scatter_ratio")
    }
    report["predeclared_gate_vs_g1_ce_only"] = {
        "accuracy_delta": accuracy_delta, "nll_delta": nll_delta,
        "within_class_distance_delta": within_delta,
        "between_total_scatter_delta": scatter_delta,
        "kd_mechanism_verified": kd_mechanism,
        "ce_control_zero_weighted_kd_verified": ce_mechanism,
        "screen_pass": bool(accuracy_delta >= -0.01 and nll_delta <= 0.05
                             and within_delta <= 0.02 and scatter_delta >= -0.02
                             and (accuracy_delta >= 0.01 or nll_delta <= -0.05)
                             and kd_mechanism and ce_mechanism),
    }
    write_json(REPORT_PATH, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
