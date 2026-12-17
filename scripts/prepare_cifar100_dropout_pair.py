"""Export a fixed teacher-only dropout pair and verify it without optimization.

Uses historical CIFAR known-development data, not an independent confirmation.
No test/unknown dataset, student training, monitor evaluation or KD search.
"""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import build_known_only_teacher_bundle, fit_teacher, parse_args
from novel_discovery.data import dataset_source_keys, make_class_split
from novel_discovery.models import build_model
from novel_discovery.pipeline import build_loader
from novel_discovery.utils import set_seed

CONFIG_NAMES = {
    "t0": "CIFAR100_MC_DROPOUT_T0_CONFIG.json",
    "t1": "CIFAR100_MC_DROPOUT_T1_CONFIG.json",
}
RUN_ROOT = "runs/cifar100_dropout_teacher_dev_20261216"
INIT_FILE = "resnet34-b627a593.pth"
INIT_SHA = "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f"
OPERATIONAL_FIELDS = {"work_dir", "teacher_ckpt"}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def state_sha(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_pair(configs):
    left, right = configs["t0"], configs["t1"]
    expected_monitor = bool(left.get("known_monitor_split", False))
    if bool(right.get("known_monitor_split", False)) != expected_monitor:
        raise ValueError("paired roles must have identical monitor-split mode")
    expected_seed = int(left["seed"])
    if int(right["seed"]) != expected_seed:
        raise ValueError("paired arms must use the same run seed")
    expected_model_seed = int(left["model_seed"])
    if int(right["model_seed"]) != expected_model_seed:
        raise ValueError("paired arms must use the same model seed")
    differences = {key for key in set(left) | set(right) if left.get(key) != right.get(key)}
    if differences - OPERATIONAL_FIELDS != {"training_feature_dropout"}:
        raise ValueError(f"unexpected paired configuration differences: {sorted(differences)}")
    if left["training_feature_dropout"] is not False or right["training_feature_dropout"] is not True:
        raise ValueError("T0/T1 must disable/enable training feature dropout")
    for config in configs.values():
        required = {
            "command": "train_teacher", "dataset": "cifar100", "num_known": 60,
            "seed": expected_seed, "model_seed": expected_model_seed,
            "image_size": 64, "transform_profile": "cifar",
            "batch_size": 64, "num_workers": 4, "epochs": 15, "backbone": "resnet34",
            "pretrained": True, "dropout": 0.2, "lr": 0.001, "weight_decay": 0.0001,
            "encoder_lr_scale": 1.0, "encoder_lr_decay": 1.0,
            "alpha_unc": 0.1, "uncertainty_target_mode": "confidence",
            "teacher_ema_decay": 0.99, "paired_teacher_loader_rng": True,
            "known_only_teacher_data": True, "known_monitor_split": expected_monitor,
            "known_split_mode": "random", "freeze_bn_stats": False, "freeze_encoder": False,
            "mixup_alpha": 0.0, "cifar_randaugment_ops": 0, "calibration_ratio": 0.0,
            "limit_train": 0, "limit_val": 0,
        }
        for key, value in required.items():
            if config.get(key) != value:
                raise ValueError(f"fixed recipe mismatch: {key}")
        active = [key for key, value in config.items()
                  if key.startswith("alpha_") and key != "alpha_unc" and value != 0]
        if active:
            raise ValueError(f"unexpected auxiliary losses: {active}")
        if Path(config["teacher_ckpt"]) != Path(config["work_dir"]) / "teacher.pt":
            raise ValueError("teacher checkpoint must stay inside its arm output directory")
    if left["work_dir"] == right["work_dir"]:
        raise ValueError("paired output directories must differ")
    return sorted(differences)


def export_pair(source, directory, replication_seed=None):
    source = Path(source)
    original = json.loads(source.read_text(encoding="utf-8"))
    defaults = vars(parse_args(["train_teacher"]))
    common = {key: original.get(key, value) for key, value in defaults.items()}
    seed = 2196 if replication_seed is None else int(replication_seed)
    run_root = (RUN_ROOT if replication_seed is None else
                f"runs/cifar100_dropout_teacher_replication_s{seed}_20261217")
    split_path = (original.get("split_path") if replication_seed is None else
                  f"splits/semantic_hard/seed{seed}/cifar100_60_40_semantic_hard.json")
    if not Path(split_path).is_file():
        raise FileNotFoundError(f"requested class split does not exist: {split_path}")
    common.update(model_seed=seed, seed=seed,
                  known_monitor_split=(replication_seed is not None),
                  split_path=split_path,
                  data_root="data", device="cuda", training_feature_dropout=False)
    configs = {}
    for arm in CONFIG_NAMES:
        work_dir = f"{run_root}/{arm}"
        configs[arm] = dict(common, work_dir=work_dir,
                            teacher_ckpt=f"{work_dir}/teacher.pt",
                            training_feature_dropout=(arm == "t1"))
    validate_pair(configs)
    paths = [directory / name for name in CONFIG_NAMES.values()]
    if any(path.exists() for path in paths):
        raise FileExistsError("configuration exports already exist")
    for arm, name in CONFIG_NAMES.items():
        write_once(directory / name, configs[arm])
    return configs


def read_pair(directory):
    configs = {arm: json.loads((directory / name).read_text(encoding="utf-8"))
               for arm, name in CONFIG_NAMES.items()}
    validate_pair(configs)
    return configs


def portable_keys(dataset):
    keys = dataset_source_keys(dataset)
    if any(key[0] != "cifar100" or key[2] is not True for key in keys):
        raise ValueError("preflight roles must use CIFAR training source identities only")
    # Drop machine-specific data-root prefixes, retain dataset/split/source index.
    return [(key[0], key[2], key[3]) for key in keys]


def check_augmented_inputs(records):
    if records["t0"] != records["t1"]:
        raise ValueError("paired batch order, labels or augmented images differ")


def preflight(configs, directory, output):
    if output.exists():
        raise FileExistsError("preflight already exists; preserve previous evidence")
    differences = validate_pair(configs)
    if not torch.cuda.is_available():
        raise RuntimeError("fixed pilot uses CUDA; do not silently change the execution device")
    weights = Path(torch.hub.get_dir()) / "checkpoints" / INIT_FILE
    if not weights.is_file() or file_sha(weights) != INIT_SHA:
        raise ValueError("required cached pretrained initialization is missing or differs")
    for config in configs.values():
        if Path(config["work_dir"]).exists():
            raise FileExistsError("arm output already exists; do not reuse/overwrite a run")
    args = SimpleNamespace(**configs["t0"])
    bundle = build_known_only_teacher_bundle(args)
    role_keys = {"train": portable_keys(bundle.train), "selection": portable_keys(bundle.val)}
    expected_sizes = {"train": 27000, "selection": 1500 if configs["t0"]["known_monitor_split"] else 3000}
    if configs["t0"]["known_monitor_split"]:
        if getattr(bundle, "monitor", None) is None:
            raise ValueError("replication requires a separate known diagnostic role")
        role_keys["diagnostic"] = portable_keys(bundle.monitor)
        expected_sizes["diagnostic"] = 1500
    elif getattr(bundle, "monitor", None) is not None:
        raise ValueError("legacy pilot unexpectedly constructed a monitor role")
    if any(len(role_keys[role]) != size for role, size in expected_sizes.items()):
        raise ValueError(f"unexpected known role sizes: { {r: len(role_keys[r]) for r in role_keys} }")
    role_sets = {role: set(keys) for role, keys in role_keys.items()}
    for i, left in enumerate(role_sets):
        for right in list(role_sets)[i + 1:]:
            if role_sets[left] & role_sets[right]:
                raise ValueError(f"known roles overlap: {left}/{right}")
    previous_pilot_classes = set(map(int, make_class_split(
        list(range(100)), 60, 2196,
        ROOT / "splits/semantic_hard/seed2196/cifar100_60_40_semantic_hard.json",
    )[0]))
    current_known_classes = set(map(int, bundle.known_classes))
    new_classes_vs_previous_pilot = current_known_classes - previous_pilot_classes
    init_hashes, records, forward_checks = {}, {}, {}
    for arm in ("t0", "t1"):
        config = configs[arm]
        set_seed(config["model_seed"])
        model = build_model(
            len(bundle.known_classes), backbone=config["backbone"],
            proj_dim=config["proj_dim"], dropout=config["dropout"], pretrained=True,
            cifar_stem=config["cifar_stem"],
            training_feature_dropout=config["training_feature_dropout"],
        )
        init_hashes[arm] = state_sha(model)
        model.to("cuda").train()
        generator = torch.Generator().manual_seed(config["seed"] + 454545)
        loader = build_loader(bundle.train, config["batch_size"], True,
                              config["num_workers"], generator=generator)
        records[arm] = []
        finite = True
        # Deliberately exercise CUDA dropout between input batches. Training-side
        # worker RNGs must remain independent across batches and loader restarts.
        for epoch in range(2):
            iterator = iter(loader)
            for batch_number in range(3):
                batch = next(iterator)
                digest = hashlib.sha256()
                for tensor in batch:
                    digest.update(tensor.contiguous().numpy().tobytes())
                records[arm].append({"epoch": epoch, "batch": batch_number,
                                     "rows": len(batch[0]), "sha256": digest.hexdigest()})
                with torch.no_grad():
                    logits = model(batch[0].to("cuda"))["logits"]
                finite = finite and bool(torch.isfinite(logits).all())
            del iterator
        forward_checks[arm] = {"finite_logits": finite, "optimizer_steps": 0,
                               "checkpoint_saved": False}
        del model, loader
    if init_hashes["t0"] != init_hashes["t1"]:
        raise ValueError("initial model weights differ between arms")
    check_augmented_inputs(records)
    if not all(value["finite_logits"] for value in forward_checks.values()):
        raise ValueError("non-finite GPU smoke logits")
    result = {
        "protocol": ("cifar100-feature-dropout-teacher-dev-v1" if not configs["t0"]["known_monitor_split"]
                     else "cifar100-feature-dropout-teacher-seed-replication-v1"),
        "scope": ("historical_known_development_only_not_independent_confirmation"
                  if not configs["t0"]["known_monitor_split"] else
                  "new_seed_run_heldout_diagnostic_not_project_wide_fresh_image_confirmation"),
        "preflight_passed": True, "training_started": False,
        "configuration_differences": differences,
        "configs_sha256": {arm: file_sha(directory / name) for arm, name in CONFIG_NAMES.items()},
        "split_sha256": file_sha(args.split_path),
        "cifar_train_sha256": file_sha(Path(args.data_root) / "cifar-100-python" / "train"),
        "pretrained_sha256": INIT_SHA,
        "roles": {role: {"rows": len(keys), "ordered_source_sha256": json_sha(keys)}
                  for role, keys in role_keys.items()},
        "diagnostic_role": ("same_3000_known_selection_rows_exploratory_only"
                            if not configs["t0"]["known_monitor_split"] else
                            "1500_known_monitor_rows_not_used_for_checkpoint_selection"),
        "role_overlap": {f"{left}/{right}": 0 for i, left in enumerate(role_sets)
                         for right in list(role_sets)[i + 1:]},
        "class_split_comparison_to_20261216_pilot": {
            "prior_split_path": "splits/semantic_hard/seed2196/cifar100_60_40_semantic_hard.json",
            "known_class_overlap": len(current_known_classes & previous_pilot_classes),
            "current_known_previously_novel_class_count": len(new_classes_vs_previous_pilot),
            "current_known_previously_novel_global_ids": sorted(new_classes_vs_previous_pilot),
            "monitor_rows_in_previously_novel_classes": 25 * len(new_classes_vs_previous_pilot),
            "scope_note": "unseen by the 2026-12-16 known-only pilot teacher roles only; no project-wide exposure claim",
        },
        "initial_model_state_sha256": init_hashes,
        "paired_augmented_batches": records, "gpu_smoke": forward_checks,
        "future_diagnostics": {"teacher_source": "online_accuracy_best_only",
                               "mc_samples": 4,
                               "mc_seeds": ([2026121601, 2026121602, 2026121603]
                                            if not configs["t0"]["known_monitor_split"] else
                                            [2026121701, 2026121702, 2026121703]),
                               "temperature": 1.0, "comparison": "MI versus 1-max_softmax",
                               "automatic_student_promotion": False},
        "test_dataset_constructed": False, "unknown_view_constructed": False,
        "monitor_dataset_constructed": bool(configs["t0"]["known_monitor_split"]),
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(0)},
        "code_sha256": {name: file_sha(ROOT / name) for name in (
            "train.py", "novel_discovery/models.py", "novel_discovery/data.py",
            "novel_discovery/pipeline.py", "novel_discovery/uncertainty_kd.py",
            "scripts/prepare_cifar100_dropout_pair.py")},
    }
    write_once(output, result)
    print(json.dumps({"preflight_passed": True, "roles": result["roles"],
                      "matching_initialization": True, "matching_augmented_batches": True,
                      "training_started": False}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--fit-arm", choices=("t0", "t1"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--replication-seed", type=int, default=None,
                        help="Export a new 450/25/25 known-role pair for this seed; does not imply fresh images.")
    parser.add_argument("--config-dir", type=Path, default=Path("."))
    parser.add_argument("--source-config", type=Path, default=Path(
        "runs/team_a_teacher_ema_20261205_s2196/train_teacher_config.json"))
    parser.add_argument("--preflight-record", type=Path, default=Path(RUN_ROOT) / "preflight.json")
    args = parser.parse_args()
    if args.export:
        export_pair(args.source_config, args.config_dir, args.replication_seed)
        print("Exported two complete configurations; no dataset or model constructed.")
        return
    configs = read_pair(args.config_dir)
    if (configs["t0"]["known_monitor_split"] and
            args.preflight_record == Path(RUN_ROOT) / "preflight.json"):
        args.preflight_record = Path(configs["t0"]["work_dir"]).parent / "preflight.json"
    if args.preflight:
        preflight(configs, args.config_dir, args.preflight_record)
        return
    if not args.execute:
        parser.error("--fit-arm requires explicit --execute; preflight never trains")
    record = json.loads(args.preflight_record.read_text(encoding="utf-8"))
    if not record.get("preflight_passed") or record.get("training_started") is not False:
        raise ValueError("missing passing preparation record")
    for arm, name in CONFIG_NAMES.items():
        if file_sha(args.config_dir / name) != record["configs_sha256"][arm]:
            raise ValueError("configuration changed after preflight")
    for name, digest in record["code_sha256"].items():
        if file_sha(ROOT / name) != digest:
            raise ValueError("code changed after preflight")
    config = configs[args.fit_arm]
    if file_sha(config["split_path"]) != record["split_sha256"]:
        raise ValueError("split changed after preflight")
    if file_sha(Path(config["data_root"]) / "cifar-100-python" / "train") != record["cifar_train_sha256"]:
        raise ValueError("CIFAR training source changed after preflight")
    weights = Path(torch.hub.get_dir()) / "checkpoints" / INIT_FILE
    if not weights.is_file() or file_sha(weights) != record["pretrained_sha256"]:
        raise ValueError("pretrained initialization changed after preflight")
    if Path(config["work_dir"]).exists():
        raise FileExistsError("arm output already exists")
    fit_teacher(SimpleNamespace(**config))


if __name__ == "__main__":
    main()
