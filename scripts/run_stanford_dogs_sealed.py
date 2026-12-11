"""Dry-run gate for a future sealed Stanford Dogs paired experiment."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.stanford_dogs_recipe import build_paired_recipe_template
from scripts.inspect_stanford_dogs_training_protocol import summarize_training_protocol


def dry_run(data_root: Path, manifest: Path, output_dir: Path, seed: int, teacher_checkpoint: str) -> dict:
    if output_dir.exists():
        raise FileExistsError("refusing to reuse a runner output directory")
    arms = build_paired_recipe_template(manifest, seed=seed, teacher_checkpoint=teacher_checkpoint)
    recipe_digest = hashlib.sha256(
        json.dumps(arms, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest_digest = arms["ce"]["manifest_sha256"]
    run_identity = f"dogs-{manifest_digest[:12]}-{recipe_digest[:12]}"
    if output_dir.name != run_identity:
        raise ValueError("output directory name must equal the sealed run identity")
    readiness = summarize_training_protocol(data_root, manifest)
    return {"mode": "dry_run", "training_started": False, "readiness": readiness, "arms": arms, "run_identity": run_identity}


def write_dry_run_report(report: dict, output_dir: Path) -> Path:
    """Persist the frozen protocol before any future training begins."""
    if report.get("training_started") is not False or report.get("mode") != "dry_run":
        raise ValueError("only a sealed dry-run report may be persisted")
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / "pre_registration.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--dry-run", action="store_true", required=True)
    args = parser.parse_args()
    print(json.dumps(dry_run(args.data_root, args.manifest, args.output_dir, args.seed, args.teacher_checkpoint), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
