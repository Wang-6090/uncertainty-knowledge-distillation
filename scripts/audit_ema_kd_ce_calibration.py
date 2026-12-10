"""Read-only known-validation calibration and error-transition audit for EMA-KD.

The audit reuses the registered seed-2195/2196 CE-only and EMA-KD students.
It does not fit models, choose checkpoints, calibrate logits, or construct
unknown/test data. Results are retrospective because known-validation accuracy
was used for checkpoint selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.data import (  # noqa: E402
    OpenSetCIFAR100,
    build_transforms,
    split_known_indices,
)
from scripts.audit_teacher_uncertainty_alignment import load_teacher  # noqa: E402
from scripts.run_teacher_budget_student_transfer import read_json  # noqa: E402
from scripts.run_teacher_ema_student_transfer import extract, resolved_path  # noqa: E402


def calibration_summary(logits: np.ndarray, labels: np.ndarray, bins: int = 15) -> dict[str, float | int | None]:
    """Return fixed-bin descriptive metrics without fitting a calibrator."""
    scores = torch.as_tensor(logits, dtype=torch.float64)
    targets = torch.as_tensor(labels, dtype=torch.long)
    if scores.ndim != 2 or targets.shape != (scores.shape[0],) or scores.shape[0] == 0:
        raise ValueError("expected nonempty [N, C] logits and aligned [N] labels")
    if bins < 1 or not torch.isfinite(scores).all():
        raise ValueError("bins must be positive and logits finite")
    probs = scores.softmax(dim=1)
    confidence, prediction = probs.max(dim=1)
    correct = prediction.eq(targets)
    nll = torch.nn.functional.cross_entropy(scores, targets, reduction="none")
    one_hot = torch.nn.functional.one_hot(targets, num_classes=scores.shape[1]).to(probs.dtype)
    edges = torch.linspace(0.0, 1.0, bins + 1, dtype=probs.dtype)
    ece = torch.zeros((), dtype=probs.dtype)
    for index in range(bins):
        in_bin = (confidence >= edges[index]) & (
            (confidence < edges[index + 1]) if index < bins - 1 else (confidence <= edges[index + 1])
        )
        if in_bin.any():
            ece += in_bin.to(probs.dtype).mean() * (
                correct[in_bin].to(probs.dtype).mean() - confidence[in_bin].mean()
            ).abs()
    entropy = -(probs.clamp_min(1e-15) * probs.clamp_min(1e-15).log()).sum(dim=1)
    wrong = ~correct
    return {
        "samples": int(scores.shape[0]),
        "accuracy": float(correct.to(probs.dtype).mean()),
        "nll": float(nll.mean()),
        "ece_fixed_bins": float(ece),
        "ece_bin_count": int(bins),
        "multiclass_brier": float((probs - one_hot).square().sum(dim=1).mean()),
        "mean_top1_confidence": float(confidence.mean()),
        "mean_confidence_correct": float(confidence[correct].mean()) if correct.any() else None,
        "mean_confidence_incorrect": float(confidence[wrong].mean()) if wrong.any() else None,
        "mean_predictive_entropy": float(entropy.mean()),
        "mean_logit_std": float(scores.std(dim=1, unbiased=False).mean()),
    }


def paired_error_transitions(
    ce_logits: np.ndarray,
    ema_logits: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    """Partition paired examples by CE/EMA correctness and decompose mean NLL delta."""
    ce = torch.as_tensor(ce_logits, dtype=torch.float64)
    ema = torch.as_tensor(ema_logits, dtype=torch.float64)
    targets = torch.as_tensor(labels, dtype=torch.long)
    if ce.shape != ema.shape or ce.ndim != 2 or targets.shape != (ce.shape[0],):
        raise ValueError("CE/EMA logits and labels must have matching row/class dimensions")
    ce_nll = torch.nn.functional.cross_entropy(ce, targets, reduction="none")
    ema_nll = torch.nn.functional.cross_entropy(ema, targets, reduction="none")
    ce_correct = ce.argmax(dim=1).eq(targets)
    ema_correct = ema.argmax(dim=1).eq(targets)
    ce_conf = ce.softmax(dim=1).max(dim=1).values
    ema_conf = ema.softmax(dim=1).max(dim=1).values
    cells: dict[str, dict[str, float | int]] = {}
    for name, mask in (
        ("both_correct", ce_correct & ema_correct),
        ("ce_correct_ema_wrong", ce_correct & ~ema_correct),
        ("ce_wrong_ema_correct", ~ce_correct & ema_correct),
        ("both_wrong", ~ce_correct & ~ema_correct),
    ):
        count = int(mask.sum())
        cells[name] = {
            "count": count,
            "fraction": float(mask.to(torch.float64).mean()),
            "mean_nll_delta_ema_minus_ce": float((ema_nll[mask] - ce_nll[mask]).mean()) if count else None,
            "weighted_nll_delta_contribution": float((ema_nll[mask] - ce_nll[mask]).sum() / len(targets)) if count else 0.0,
            "mean_ce_confidence": float(ce_conf[mask].mean()) if count else None,
            "mean_ema_confidence": float(ema_conf[mask].mean()) if count else None,
        }
    weighted_sum = sum(float(value["weighted_nll_delta_contribution"]) for value in cells.values())
    overall_delta = float((ema_nll - ce_nll).mean())
    if not np.isclose(weighted_sum, overall_delta, atol=1e-10):
        raise RuntimeError("paired NLL partition does not sum to the overall NLL difference")
    return {
        "ce_accuracy": float(ce_correct.to(torch.float64).mean()),
        "ema_accuracy": float(ema_correct.to(torch.float64).mean()),
        "nll_delta_ema_minus_ce": overall_delta,
        "weighted_partition_sum": weighted_sum,
        "transitions": cells,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def run_seed(seed: int, device: torch.device) -> dict[str, Any]:
    split_path = ROOT / "splits" / "semantic_hard" / f"seed{seed}" / "cifar100_60_40_semantic_hard.json"
    split_bytes = split_path.read_bytes()
    split = json.loads(split_bytes)
    if (split.get("protocol") != "semantic_hard" or int(split.get("metadata", {}).get("seed", -1)) != seed
            or len(split.get("known_classes", [])) != 60 or len(split.get("novel_classes", [])) != 40):
        raise ValueError(f"seed {seed} split does not match the expected semantic-hard 60/40 protocol")
    arms = {name: ROOT / "runs" / f"team_a_ema_teacher_student_transfer_20261205_s{seed}_{name}"
            for name in ("ce_only", "standard_kd_ema")}
    expected_kd = {"ce_only": 0.0, "standard_kd_ema": 1.0}
    for arm, run_dir in arms.items():
        config_path, checkpoint_path = run_dir / "train_student_config.json", run_dir / "student.pt"
        config = read_json(config_path)
        if (int(config.get("seed", -1)) != seed or not config.get("known_only_student_data")
                or float(config.get("alpha_kd", -1)) != expected_kd[arm]
                or resolved_path(config.get("split_path", "")) != split_path.resolve()):
            raise ValueError(f"student config is not the registered known-only arm: {config_path}")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

    ce_config = read_json(arms["ce_only"] / "train_student_config.json")
    data_root = Path(ce_config["data_root"])
    data_root = data_root if data_root.is_absolute() else ROOT / data_root
    known_data = OpenSetCIFAR100(
        str(data_root), split["known_classes"], train=True,
        transform=build_transforms(int(ce_config["image_size"]), False, "cifar"),
        download=False, include_unknown=False,
    )
    _, validation_indices = split_known_indices(len(known_data), 0.1, seed)
    if len(validation_indices) != 3000:
        raise ValueError(f"expected 3,000 known validation rows, found {len(validation_indices)}")
    loader = DataLoader(Subset(known_data, validation_indices), batch_size=128, shuffle=False, num_workers=0)
    extracted: dict[str, dict[str, np.ndarray]] = {}
    for arm, run_dir in arms.items():
        _, _, model = load_teacher(run_dir / "train_student_config.json", run_dir / "student.pt", device)
        extracted[arm] = extract(model, loader, device)
    reference = extracted["ce_only"]
    for arm, values in extracted.items():
        if not torch.equal(torch.as_tensor(reference["indices"]), torch.as_tensor(values["indices"])):
            raise ValueError(f"sample indices do not match for {arm}")
        if not np.array_equal(reference["labels"], values["labels"]):
            raise ValueError(f"mapped known labels do not match for {arm}")
    return {
        "seed": seed,
        "split_sha256": hashlib.sha256(split_bytes).hexdigest().upper(),
        "validation_samples": len(validation_indices),
        "unknown_test_dataset_constructed": False,
        "unknown_test_examples_iterated": False,
        "arms": {arm: calibration_summary(values["logits"], values["labels"])
                 for arm, values in extracted.items()},
        "ema_minus_ce_error_transition_decomposition": paired_error_transitions(
            reference["logits"], extracted["standard_kd_ema"]["logits"], reference["labels"]
        ),
        "checkpoints": {
            arm: _sha256(run_dir / "student.pt") for arm, run_dir in arms.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=(2195, 2196), default=(2195, 2196))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", default="analysis/team_a_ema_kd_ce_calibration_audit_20261206.json")
    args = parser.parse_args()
    output = resolved_path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing audit: {output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    report = {
        "purpose": "retrospective known-validation EMA-KD versus CE calibration and error-transition audit",
        "checkpoint_selection_overlap": True,
        "calibration_fitted": False,
        "unknown_or_test_data_used": False,
        "ece_bins": 15,
        "seeds": [run_seed(seed, device) for seed in args.seeds],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
