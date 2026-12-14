"""Known-only teacher diagnostics for the Stanford Dogs pilot.

The four-arm handoff asks for teacher-side *descriptive* diagnostics after the
teacher is frozen: selection accuracy / NLL / ECE / class coverage, the dynamic
range of the uncertainty weights that the KD arms would use, and the ranking
relation between teacher uncertainty and teacher error.

This script only reads the frozen teacher checkpoint and the **known**
``selection`` role.  It never constructs the hidden pool or the final evaluation
view, never reads novel/final labels, and writes no checkpoint.

Example:

    python scripts/diagnose_stanford_dogs_teacher.py \
      --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST> \
      --teacher-checkpoint runs/dogs_pilot/<run>/teacher/teacher.pt \
      --seed 20261207 --device cuda --output runs/dogs_pilot/<run>/teacher/diagnostics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.models import build_model
from novel_discovery.stanford_dogs import build_stanford_dogs_transforms
from novel_discovery.stanford_dogs_protocol import (
    StanfordDogsKnownRoleDataset,
    load_stanford_dogs_training_views,
)


def _distribution(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min": float(values.min()),
        "q05": float(np.quantile(values, 0.05)),
        "median": float(np.median(values)),
        "q95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
        "dynamic_range_q05_q95": float(np.quantile(values, 0.95) - np.quantile(values, 0.05)),
    }


def _error_ranking(score: np.ndarray, error: np.ndarray) -> dict:
    """AUROC of an uncertainty score for ranking teacher errors (higher = error)."""
    from sklearn import metrics

    score = np.asarray(score, dtype=np.float64)
    error = np.asarray(error, dtype=bool)
    if error.all() or (~error).all():
        return {"auroc_error_vs_uncertainty": None, "n_error": int(error.sum()),
                "n_correct": int((~error).sum())}
    return {
        "auroc_error_vs_uncertainty": float(metrics.roc_auc_score(error, score)),
        "n_error": int(error.sum()),
        "n_correct": int((~error).sum()),
        "mean_uncertainty_error": float(score[error].mean()),
        "mean_uncertainty_correct": float(score[~error].mean()),
    }


def _effective_sample_size(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=np.float64)
    squared = float(np.sum(weights**2))
    return float(np.sum(weights) ** 2 / squared) if squared > 0 else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    _, eval_transform = build_stanford_dogs_transforms(224)
    views = load_stanford_dogs_training_views(
        args.data_root, args.manifest, evaluation_transform=eval_transform
    )

    blob = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=False)
    model = build_model(
        len(views.known_classes), backbone="resnet34", proj_dim=128,
        dropout=0.2, pretrained=False,
    )
    model.load_state_dict(blob["state_dict"])
    model.to(device).eval()

    loader = DataLoader(
        StanfordDogsKnownRoleDataset(views.selection),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
    )
    logits_all, labels_all, head_all = [], [], []
    with torch.no_grad():
        for images, labels, _raw, _known, _index in loader:
            output = model(images.to(device))
            logits_all.append(output["logits"].float().cpu())
            head_all.append(output["uncertainty"].float().cpu())
            labels_all.append(labels)
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    head = torch.cat(head_all).numpy()

    logits_np = logits.numpy()
    labels_np = labels.numpy()
    probabilities = torch.softmax(logits, dim=1)
    confidence, prediction = probabilities.max(dim=1)
    entropy = (-(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1)).numpy()
    error = (prediction.numpy() != labels_np)
    nll = float(torch.nn.functional.cross_entropy(logits, labels).item())

    # The KD arms consume mean-normalised exp(-u) weights; report their range and ESS.
    raw_weights = np.exp(-head)
    normalised = raw_weights / raw_weights.mean()

    counts = np.bincount(labels_np, minlength=len(views.known_classes))
    report = {
        "mode": "teacher_diagnostics",
        "diagnostic_only": True,
        "final_evaluation_accessed": False,
        "hidden_pool_constructed": False,
        "seed": int(args.seed),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "teacher_checkpoint_sha256": hashlib.sha256(
            args.teacher_checkpoint.read_bytes()
        ).hexdigest(),
        "role": "selection",
        "rows": int(labels_np.size),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "selection": {
            "known_acc": float((~error).mean()),
            "known_nll": nll,
            "classes_covered": int((counts > 0).sum()),
            "class_rows_min": int(counts.min()),
            "class_rows_max": int(counts.max()),
        },
        "uncertainty": {
            "head": _distribution(head),
            "predictive_entropy": _distribution(entropy),
            "max_softmax": _distribution(confidence.numpy()),
        },
        "kd_weight_if_used": {
            "definition": "mean-normalised exp(-u) over the selection role",
            "normalised": _distribution(normalised),
            "effective_sample_size": _effective_sample_size(normalised),
            "effective_sample_share": float(_effective_sample_size(normalised) / labels_np.size),
        },
        "teacher_error_ranking": {
            "head_uncertainty": _error_ranking(head, error),
            "predictive_entropy": _error_ranking(entropy, error),
            "max_softmax_novelty": _error_ranking(1.0 - confidence.numpy(), error),
        },
        "interpretation_limit": (
            "Descriptive diagnostics computed on the known selection role, which is also the "
            "checkpoint-selection set; they do not prove uncertainty quality and must not be "
            "used to pick an uncertainty source or to rescue a failed teacher gate."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
