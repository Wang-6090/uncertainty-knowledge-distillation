"""Supplement an existing sealed report with correctly mapped known accuracy.

Preserves the frozen evaluator and original report. Recomputes only classification
counts with the exact frozen checkpoints, without selecting models or thresholds.
"""

import argparse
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
from novel_discovery.stanford_dogs_protocol import load_stanford_dogs_final_evaluation_view
from scripts.run_stanford_dogs_final_evaluation import (
    arm_checkpoint, sha256_file, verify_freeze_record,
)


def classification_counts(logits, global_labels, local_to_global):
    logits = np.asarray(logits)
    labels = np.asarray(global_labels)
    mapping = np.asarray(local_to_global, dtype=np.int64)
    if logits.ndim != 2 or logits.shape != (labels.size, mapping.size):
        raise ValueError("logits, labels and frozen class mapping must align")
    if labels.ndim != 1 or np.unique(mapping).size != mapping.size:
        raise ValueError("labels must be one-dimensional and mapping unique")
    if not np.isfinite(logits).all():
        raise ValueError("non-finite classification logits")
    known = np.isin(labels, mapping)
    local_prediction = logits.argmax(axis=1)
    return {
        "n_rows": int(known.sum()),
        "n_correct": int(np.sum(mapping[local_prediction[known]] == labels[known])),
        "legacy_n_correct": int(np.sum(local_prediction[known] == labels[known])),
    }


@torch.no_grad()
def run(args):
    if args.output.exists():
        raise FileExistsError("refusing to overwrite accuracy supplement")
    freeze = json.loads(args.freeze_record.read_text(encoding="utf-8"))
    verify_freeze_record(freeze, args.manifest, args.run_root, 30,
                         teacher_checkpoint=args.teacher_checkpoint)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if summary["manifest_sha256"] != freeze["manifest_sha256"]:
        raise ValueError("original report manifest differs from freeze")
    _, transform = build_stanford_dogs_transforms(224)
    view = load_stanford_dogs_final_evaluation_view(
        args.data_root, args.manifest, release=True, transform=transform,
    )
    class_names = sorted(p.name for p in
                         (args.data_root / "images" / "Images").iterdir() if p.is_dir())
    global_ids = {name: index for index, name in enumerate(class_names)}
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    arms = {}
    for arm in sorted(freeze["arms"]):
        blob = torch.load(arm_checkpoint(args.run_root, arm), map_location="cpu", weights_only=False)
        known_names = blob["known_classes"]
        if known_names != sorted(manifest["candidate_split"]["known_classes"]):
            raise ValueError("checkpoint known-class order differs from frozen mapping")
        mapping = np.asarray([global_ids[name] for name in known_names])
        original = summary["arms"][arm]
        if original["checkpoint_sha256"] != freeze["arms"][arm]["checkpoint_sha256"]:
            raise ValueError("original report checkpoint differs from freeze")
        model = build_model(len(mapping), backbone="resnet18", proj_dim=128,
                            dropout=0.2, pretrained=False).to(args.device)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        counts = {"n_rows": 0, "n_correct": 0, "legacy_n_correct": 0}
        for images, targets in DataLoader(view, batch_size=32, shuffle=False, num_workers=0):
            known_mask = np.isin(targets.numpy(), mapping)
            if not known_mask.any():
                continue
            values = model(images[torch.from_numpy(known_mask)].to(args.device))["logits"]
            batch = classification_counts(values.cpu().numpy(), targets.numpy()[known_mask], mapping)
            for key in counts:
                counts[key] += batch[key]
        old = original["known_classification"]
        if counts["n_rows"] != old["n_rows"]:
            raise ValueError("known row count differs from original evaluation")
        # Count differences from GPU batch-shape rounding are recorded explicitly.
        counts["legacy_count_matches_original"] = counts["legacy_n_correct"] == old["n_correct"]
        counts["original_reported_n_correct"] = old["n_correct"]
        counts["accuracy"] = counts["n_correct"] / counts["n_rows"]
        counts["checkpoint_sha256"] = freeze["arms"][arm]["checkpoint_sha256"]
        arms[arm] = counts
        print(json.dumps({"arm": arm, **counts}), flush=True)
        del model
    result = {
        "purpose": "known_accuracy_label_mapping_correction_only",
        "reason": "local 72-class argmax must map to global 120-class labels before comparison",
        "freeze_record_sha256": sha256_file(args.freeze_record),
        "original_summary_sha256": sha256_file(args.summary),
        "audit_script_sha256": sha256_file(Path(__file__)),
        "manifest_sha256": freeze["manifest_sha256"],
        "arms": arms,
        "training_or_selection_performed": False,
        "detection_or_clustering_recomputed": False,
        "original_report_preserved": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "manifest", "run-root", "freeze-record",
                 "teacher-checkpoint", "summary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
