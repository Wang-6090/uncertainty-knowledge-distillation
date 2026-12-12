"""Freeze the four Stanford Dogs arms, then (only after release) evaluate them once.

Two mutually exclusive modes:

``--freeze``
    Hash the four frozen student checkpoints and the evaluator module, and write
    a ``freeze_record.json``.  This mode never constructs the final-evaluation
    view and never reads final labels.

``--release``
    Run the single sealed final evaluation.  It refuses to start unless a
    matching freeze record is supplied, so a run cannot be evaluated before it
    is frozen.

Example::

    python scripts/run_stanford_dogs_final_evaluation.py --freeze \
      --manifest <FROZEN_MANIFEST> --run-root runs/dogs_pilot/<run-identity> \
      --seed 20261207 --output runs/dogs_pilot/<run-identity>/freeze_record.json

    python scripts/run_stanford_dogs_final_evaluation.py --release \
      --data-root <DATA_ROOT> --manifest <FROZEN_MANIFEST> \
      --run-root runs/dogs_pilot/<run-identity> \
      --freeze-record runs/dogs_pilot/<run-identity>/freeze_record.json \
      --seed 20261207 --device cuda \
      --output runs/dogs_pilot/<run-identity>/final_evaluation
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
    load_stanford_dogs_final_evaluation_view,
    load_stanford_dogs_training_views,
)
from novel_discovery.stanford_dogs_recipe import (
    ARMS,
    build_paired_recipe_template,
)
from novel_discovery.stanford_dogs_sealed_evaluation import (
    EVALUATION_RECIPE_FIELDS,
    assert_report_whitelist,
    evaluate_sealed_predictions,
    fit_known_coverage_threshold,
    max_softmax_scores,
)

EVALUATOR_MODULE = ROOT / "novel_discovery" / "stanford_dogs_sealed_evaluation.py"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recipe_digest(recipe: dict) -> str:
    return hashlib.sha256(
        json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def arm_checkpoint(run_root: Path, arm: str) -> Path:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    path = run_root / f"student_{arm}" / "student.pt"
    if not path.is_file():
        raise FileNotFoundError(f"missing frozen checkpoint for arm {arm!r}: {path}")
    return path


# ------------------------------------------------------------------------- #
# Freeze mode
# ------------------------------------------------------------------------- #
def write_freeze_record(manifest: Path, run_root: Path, seed: int, output: Path, teacher_epochs: int = 12) -> dict:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    if not str(manifest_payload.get("status", "")).lower().startswith("frozen"):
        raise ValueError("freeze requires a frozen manifest")
    arms = build_paired_recipe_template(
        manifest, seed=seed,
        teacher_checkpoint=str(run_root / "teacher_b" / "teacher.pt"),
        teacher_epochs=int(teacher_epochs),
    )
    record = {
        "freeze_version": 2,
        "protocol_id": "dogs-four-arm-v1-pilot-b",
        "teacher_epochs": int(teacher_epochs),
        "purpose": "stanford_dogs_four_arm_pilot_b",
        "seed": int(seed),
        "manifest_sha256": sha256_file(manifest),
        "evaluator_module": str(EVALUATOR_MODULE.relative_to(ROOT)),
        "evaluator_module_sha256": sha256_file(EVALUATOR_MODULE),
        "evaluation_recipe": dict(EVALUATION_RECIPE_FIELDS),
        "arms": {
            arm: {
                "checkpoint": str(arm_checkpoint(run_root, arm)),
                "checkpoint_sha256": sha256_file(arm_checkpoint(run_root, arm)),
                "recipe_sha256": recipe_digest(arms[arm]),
            }
            for arm in sorted(ARMS)
        },
        "final_evaluation_accessed": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def verify_freeze_record(record: dict, manifest: Path, run_root: Path, teacher_epochs: int = 12) -> None:
    if record.get("freeze_version") != 2:
        raise ValueError("unsupported freeze record version")
    if int(record.get("teacher_epochs", -1)) != int(teacher_epochs):
        raise ValueError("freeze record teacher budget does not match the requested budget")
    if record.get("final_evaluation_accessed") is not False:
        raise ValueError("freeze record claims final evaluation was already accessed")
    if record.get("manifest_sha256") != sha256_file(manifest):
        raise ValueError("freeze record manifest digest does not match the supplied manifest")
    if record.get("evaluator_module_sha256") != sha256_file(EVALUATOR_MODULE):
        raise ValueError("sealed evaluator changed after the freeze record was written")
    if record.get("evaluation_recipe") != EVALUATION_RECIPE_FIELDS:
        raise ValueError("freeze record evaluation recipe differs from the frozen recipe")
    recorded = record.get("arms", {})
    if set(recorded) != ARMS:
        raise ValueError("freeze record must cover exactly the four arms")
    for arm, entry in recorded.items():
        path = arm_checkpoint(run_root, arm)
        if Path(entry["checkpoint"]).name != path.name:
            raise ValueError(f"freeze record checkpoint name mismatch for arm {arm!r}")
        if entry["checkpoint_sha256"] != sha256_file(path):
            raise ValueError(f"checkpoint for arm {arm!r} changed after freezing")


# ------------------------------------------------------------------------- #
# Release mode
# ------------------------------------------------------------------------- #
def known_global_ids(manifest: dict, data_root: Path) -> tuple[list[int], list[str]]:
    images_root = Path(data_root) / "images" / "Images"
    class_names = sorted(path.name for path in images_root.iterdir() if path.is_dir())
    known = set(manifest["candidate_split"]["known_classes"])
    ids = [index for index, name in enumerate(class_names) if name in known]
    return ids, class_names


@torch.no_grad()
def extract(model, dataset, device, batch_size: int = 32, with_labels: bool = False) -> dict:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    logits, projections, labels = [], [], []
    for batch in loader:
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            images, targets = batch
            labels.append(np.asarray(targets, dtype=np.int64))
        else:
            images = batch
        output = model(images.to(device))
        logits.append(output["logits"].detach().float().cpu().numpy())
        projections.append(output["proj"].detach().float().cpu().numpy())
    result = {
        "logits": np.concatenate(logits, axis=0),
        "projections": np.concatenate(projections, axis=0),
    }
    if with_labels and labels:
        result["labels"] = np.concatenate(labels, axis=0)
    return result


def run_release(args) -> dict:
    manifest_path = Path(args.manifest)
    run_root = Path(args.run_root)
    freeze = json.loads(Path(args.freeze_record).read_text(encoding="utf-8"))
    verify_freeze_record(freeze, manifest_path, run_root, args.teacher_epochs)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    known_ids, _ = known_global_ids(manifest, args.data_root)
    train_transform, eval_transform = build_stanford_dogs_transforms(224)
    views = load_stanford_dogs_training_views(
        args.data_root, manifest_path, evaluation_transform=eval_transform
    )
    calibration_scores_cache: dict[str, np.ndarray] = {}
    reports: dict[str, dict] = {}

    for arm in sorted(ARMS):
        checkpoint = arm_checkpoint(run_root, arm)
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = build_model(
            len(views.known_classes), backbone="resnet18", proj_dim=128,
            dropout=0.2, pretrained=False,
        )
        model.load_state_dict(blob["state_dict"])
        model.to(args.device)

        calibration = extract(model, views.calibration, args.device)
        calibration_scores = max_softmax_scores(calibration["logits"])
        calibration_scores_cache[arm] = calibration_scores
        threshold = fit_known_coverage_threshold(calibration_scores, target_coverage=0.95)

        final_view = load_stanford_dogs_final_evaluation_view(
            args.data_root, manifest_path, release=True, transform=eval_transform
        )
        final = extract(model, final_view, args.device, with_labels=True)
        final_scores = max_softmax_scores(final["logits"])
        candidate = final_scores > threshold["threshold"]
        is_known = np.isin(final["labels"], np.asarray(known_ids))
        k_true_novel = int(
            np.unique(final["labels"][candidate & (~is_known)]).size
        )

        report = evaluate_sealed_predictions(
            arm=arm,
            seed=int(args.seed),
            manifest_sha256=freeze["manifest_sha256"],
            checkpoint_sha256=freeze["arms"][arm]["checkpoint_sha256"],
            calibration_scores=calibration_scores,
            final_scores=final_scores,
            final_logits=final["logits"],
            final_labels=final["labels"],
            known_class_ids=known_ids,
            pool_projections=final["projections"][candidate],
            pool_true_labels=final["labels"][candidate],
            k_true_novel=k_true_novel,
        )
        assert_report_whitelist(report)
        reports[arm] = report
        print(json.dumps({"arm": arm, "threshold": threshold["threshold"],
                          "pool": report["candidate_pool"], "auto_k": report["auto_k"],
                          "clustering": report["clustering"]}, sort_keys=True), flush=True)

    combined = {
        "mode": "sealed_final_evaluation",
        "manifest_sha256": freeze["manifest_sha256"],
        "evaluator_module_sha256": freeze["evaluator_module_sha256"],
        "freeze_record": str(Path(args.freeze_record)),
        "evaluation_recipe": dict(EVALUATION_RECIPE_FIELDS),
        "arms": reports,
        "protocol_flags": {
            "final_labels_used_for_selection": False,
            "final_labels_used_for_training": False,
            "single_evaluation_release": True,
        },
    }
    output_dir = Path(args.output)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    output_dir.mkdir(parents=True)
    (output_dir / "sealed_summary.json").write_text(
        json.dumps(combined, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for arm, report in reports.items():
        (output_dir / f"sealed_{arm}.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--release", action="store_true")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--freeze-record", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.freeze:
        record = write_freeze_record(args.manifest, args.run_root, args.seed, args.output, args.teacher_epochs)
        print(json.dumps(record, indent=2, sort_keys=True))
        return 0

    if args.data_root is None or args.freeze_record is None:
        parser.error("--release requires --data-root and --freeze-record")
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA device requested but not available")
    combined = run_release(args)
    print(json.dumps({"arms": sorted(combined["arms"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
