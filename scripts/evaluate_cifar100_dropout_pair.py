"""Read-only, known-development diagnostics after both dropout teachers finish."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import build_known_only_teacher_bundle, load_checkpoint
from novel_discovery.models import build_model
from novel_discovery.pipeline import build_loader
from novel_discovery.utils import set_seed
from scripts.prepare_cifar100_dropout_pair import (
    CONFIG_NAMES, RUN_ROOT, file_sha, json_sha, portable_keys, read_pair, state_sha, write_once,
)


def summarize_predictions(logits, labels, mutual_information):
    logits = torch.as_tensor(logits, dtype=torch.float64)
    labels = torch.as_tensor(labels, dtype=torch.long)
    mi = np.asarray(mutual_information, dtype=np.float64)
    if logits.ndim != 2 or labels.shape != (logits.shape[0],) or mi.shape != tuple(labels.shape):
        raise ValueError("diagnostic arrays must align")
    if not bool(torch.isfinite(logits).all()) or not np.isfinite(mi).all() or (mi < 0).any():
        raise ValueError("non-finite logits or invalid MI")
    log_probability = logits.log_softmax(dim=1)
    probability = log_probability.exp()
    error = logits.argmax(dim=1).ne(labels).numpy()
    baseline = (1 - probability.amax(dim=1)).numpy()
    normalized_mi = np.clip(mi / np.log(logits.shape[1]), 0, 1)
    weights = np.exp(-normalized_mi)
    weights /= weights.mean()
    nll = -log_probability[torch.arange(len(labels)), labels].mean().item()
    brier = (probability.square().sum(dim=1)
             - 2 * probability[torch.arange(len(labels)), labels] + 1).mean().item()
    both_error_groups = np.unique(error).size == 2
    mi_auc = float(roc_auc_score(error, normalized_mi)) if both_error_groups else None
    baseline_auc = float(roc_auc_score(error, baseline)) if both_error_groups else None
    return {
        "rows": len(labels), "accuracy": float(1 - error.mean()), "nll": nll,
        "brier": brier, "teacher_error_rate": float(error.mean()),
        "mi_error_auroc": mi_auc, "max_softmax_error_auroc": baseline_auc,
        "mi_minus_baseline_auroc": mi_auc - baseline_auc if both_error_groups else None,
        "normalized_mi_mean": float(normalized_mi.mean()),
        "normalized_mi_std": float(normalized_mi.std()),
        "diagnostic_weight_std": float(weights.std()),
        "diagnostic_weight_ess_fraction": float(weights.sum() ** 2 / (weights @ weights * len(weights))),
        "error_global_diagnostic_weight_mass": float(weights[error].sum() / weights.sum()),
    }


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise FileExistsError("diagnostics already exist; preserve previous report")
    configs = read_pair(args.config_dir)
    preflight = json.loads(args.preflight_record.read_text(encoding="utf-8"))
    if preflight.get("preflight_passed") is not True:
        raise ValueError("passing preflight required")
    for name, digest in preflight["code_sha256"].items():
        if file_sha(ROOT / name) != digest:
            raise ValueError(f"frozen training source changed: {name}")
    for arm, name in CONFIG_NAMES.items():
        if file_sha(args.config_dir / name) != preflight["configs_sha256"][arm]:
            raise ValueError("configuration differs from preflight")
        work = Path(configs[arm]["work_dir"])
        history = json.loads((work / "train_history.json").read_text(encoding="utf-8"))
        if len(history) != 15 or [row["epoch"] for row in history] != list(range(1, 16)):
            raise ValueError("both complete 15-epoch histories are required")
        if not (work / "teacher.pt").is_file():
            raise ValueError("both frozen online teacher checkpoints are required")
    common = configs["t0"]
    if file_sha(common["split_path"]) != preflight["split_sha256"]:
        raise ValueError("class split changed")
    if file_sha(Path(common["data_root"]) / "cifar-100-python/train") != preflight["cifar_train_sha256"]:
        raise ValueError("CIFAR training source changed")
    bundle = build_known_only_teacher_bundle(SimpleNamespace(**common))
    if json_sha(portable_keys(bundle.val)) != preflight["roles"]["selection"]["ordered_source_sha256"]:
        raise ValueError("diagnostic known role changed")
    seeds = preflight["future_diagnostics"]["mc_seeds"]
    passes = int(preflight["future_diagnostics"]["mc_samples"])
    report = {
        "scope": "known_selection_development_diagnostics_not_independent_confirmation",
        "preflight_record_sha256": file_sha(args.preflight_record),
        "diagnostic_script_sha256": file_sha(Path(__file__)),
        "mc_seeds": seeds, "mc_passes": passes, "temperature": 1.0,
        "weight_normalization": "whole_diagnostic_role_not_actual_training_batch_weights",
        "test_or_unknown_view_constructed": False, "monitor_constructed": False,
        "training_or_model_selection_performed": False, "arms": {},
    }
    for arm in ("t0", "t1"):
        config = configs[arm]
        work = Path(config["work_dir"])
        saved = json.loads((work / "train_teacher_config.json").read_text(encoding="utf-8"))
        if any(saved.get(key) != value for key, value in config.items()):
            raise ValueError("trained recipe differs from declared configuration")
        history = json.loads((work / "train_history.json").read_text(encoding="utf-8"))
        best = max(history, key=lambda row: row["validation"]["known_acc"])
        if saved["best_epoch"] != best["epoch"]:
            raise ValueError("online checkpoint selection does not match accuracy-best history")
        model = build_model(len(bundle.known_classes), backbone="resnet34", proj_dim=128,
                            dropout=config["dropout"], pretrained=False,
                            cifar_stem=config["cifar_stem"])
        blob = load_checkpoint(model, work / "teacher.pt", "cpu",
                               expected_known_classes=bundle.known_classes)
        if blob.get("feature_dropout", {}).get("training_enabled") is not config["training_feature_dropout"]:
            raise ValueError("teacher mode metadata differs from its treatment arm")
        model.to(args.device).eval()
        before = state_sha(model)
        runs = []
        for seed in seeds:
            set_seed(seed)
            generator = torch.Generator().manual_seed(2196 + 1212)
            loader = build_loader(bundle.val, config["batch_size"], False,
                                  config["num_workers"], generator=generator)
            logits, labels, mi = [], [], []
            for images, targets, _, is_known, _ in loader:
                if not bool(is_known.all()):
                    raise ValueError("only known diagnostic examples are allowed")
                images = images.to(args.device)
                logits.append(model(images)["logits"].cpu())
                labels.append(targets)
                mi.append(model.mc_predict(images, mc_samples=passes)["epistemic"].cpu())
            metrics = summarize_predictions(torch.cat(logits), torch.cat(labels), torch.cat(mi).numpy())
            if abs(metrics["accuracy"] - best["validation"]["known_acc"]) > 1e-6:
                raise ValueError("frozen online accuracy does not reproduce its recorded selection result")
            metrics["mc_seed"] = seed
            runs.append(metrics)
            print(json.dumps({"arm": arm, **metrics}), flush=True)
        if state_sha(model) != before:
            raise ValueError("diagnostic forward mutated model state or BN statistics")
        gaps = [row["mi_minus_baseline_auroc"] for row in runs]
        report["arms"][arm] = {
            "checkpoint_sha256": file_sha(work / "teacher.pt"), "best_epoch": best["epoch"],
            "history_epochs": len(history), "model_state_unchanged": True, "mc_runs": runs,
            "mean_mi_minus_baseline_auroc": float(np.mean(gaps)) if None not in gaps else None,
            "mc_seed_sd_mi_minus_baseline_auroc": float(np.std(gaps, ddof=1)) if None not in gaps else None,
        }
        del model
    write_once(args.output, report)
    print("Known-development paired diagnostic report saved; no downstream promotion performed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path("."))
    parser.add_argument("--preflight-record", type=Path, default=Path(RUN_ROOT) / "preflight.json")
    parser.add_argument("--output", type=Path, default=Path(RUN_ROOT) / "teacher_pair_diagnostics.json")
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
