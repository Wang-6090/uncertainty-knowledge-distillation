"""Audit known-only teacher epoch records without training or hidden labels.

The input may be a JSON list, an object containing ``epochs``/``history``, or
JSONL.  Metrics are read from common ``validation``/``selection``/``metrics``
containers.  This tool only ranks already-recorded known-only metrics; it does
not alter checkpoints, fit temperatures, or inspect novel/final data.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable


def load_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("history file is empty")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        payload = records
    if isinstance(payload, dict):
        for key in ("epochs", "history", "epoch_history", "records"):
            if key in payload:
                payload = payload[key]
                break
    if not isinstance(payload, list) or not payload or not all(isinstance(x, dict) for x in payload):
        raise ValueError("history must be a non-empty list of objects")
    return [dict(x) for x in payload]


def _containers(record: dict[str, Any]) -> Iterable[dict[str, Any]]:
    yield record
    for key in ("validation", "selection", "metrics", "known_only", "known_metrics"):
        value = record.get(key)
        if isinstance(value, dict):
            yield value


def _metric(record: dict[str, Any], names: tuple[str, ...]) -> float | None:
    for container in _containers(record):
        for name in names:
            if name in container and container[name] is not None:
                value = float(container[name])
                return value if math.isfinite(value) else None
    return None


def normalize_records(records: list[dict[str, Any]], known_classes: int = 72) -> list[dict[str, Any]]:
    if known_classes < 2:
        raise ValueError("known_classes must be at least 2")
    normalized = []
    seen: set[int] = set()
    for index, record in enumerate(records):
        raw_epoch = record.get("epoch", record.get("epoch_idx", index + 1))
        epoch = int(raw_epoch)
        if epoch in seen:
            raise ValueError(f"duplicate epoch: {epoch}")
        seen.add(epoch)
        accuracy = _metric(record, ("known_acc", "accuracy", "selection_accuracy"))
        if accuracy is None or not 0.0 <= accuracy <= 1.0:
            raise ValueError(f"epoch {epoch} has invalid known accuracy")
        nll = _metric(record, ("nll", "known_nll", "selection_nll"))
        ece = _metric(record, ("ece", "known_ece", "known_ece_15", "selection_ece", "selection_ece_15"))
        brier = _metric(record, ("brier", "known_brier", "selection_brier"))
        coverage = _metric(record, (
            "class_coverage", "known_class_coverage", "known_classes_covered",
            "selection_coverage", "selection_classes_covered",
        ))
        normalized.append({
            "epoch": epoch,
            "known_acc": accuracy,
            "nll": nll,
            "ece": ece,
            "brier": brier,
            "class_coverage": coverage,
        })
    return sorted(normalized, key=lambda row: row["epoch"])


def summarize_records(
    records: list[dict[str, Any]], *, known_classes: int = 72, accuracy_tolerance: float | None = None
) -> dict[str, Any]:
    rows = normalize_records(records, known_classes=known_classes)
    uniform_acc = 1.0 / known_classes
    uniform_nll = math.log(known_classes)

    def best(metric: str, maximize: bool) -> int | None:
        available = [row for row in rows if row[metric] is not None]
        if not available:
            return None
        return int((max if maximize else min)(available, key=lambda row: row[metric])["epoch"])

    constrained = None
    if accuracy_tolerance is not None:
        if accuracy_tolerance < 0 or not math.isfinite(accuracy_tolerance):
            raise ValueError("accuracy_tolerance must be finite and non-negative")
        peak = max(row["known_acc"] for row in rows)
        eligible = [
            row for row in rows
            if row["known_acc"] >= peak - accuracy_tolerance and row["nll"] is not None
        ]
        if eligible:
            constrained = int(min(eligible, key=lambda row: row["nll"])["epoch"])

    for row in rows:
        row["above_uniform_accuracy"] = row["known_acc"] > uniform_acc
        row["below_uniform_nll"] = row["nll"] is not None and row["nll"] < uniform_nll
        row["sanity_gate_pass"] = bool(
            row["above_uniform_accuracy"]
            and row["below_uniform_nll"]
            and (
                row["class_coverage"] is None
                or row["class_coverage"] >= known_classes
            )
        )

    return {
        "known_classes": int(known_classes),
        "uniform_accuracy": uniform_acc,
        "uniform_nll": uniform_nll,
        "rows": rows,
        "best_accuracy_epoch": best("known_acc", True),
        "best_nll_epoch": best("nll", False),
        "best_ece_epoch": best("ece", False),
        "sanity_gate_pass_epochs": [row["epoch"] for row in rows if row["sanity_gate_pass"]],
        "accuracy_constrained_best_nll_epoch": constrained,
        "accuracy_tolerance": accuracy_tolerance,
        "interpretation": (
            "Retrospective known-only audit; no checkpoint, temperature, threshold, "
            "student arm, Auto-K, or final evaluation was selected by this report."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--known-classes", type=int, default=72)
    parser.add_argument("--accuracy-tolerance", type=float, default=None)
    args = parser.parse_args()
    report = summarize_records(
        load_records(args.history),
        known_classes=args.known_classes,
        accuracy_tolerance=args.accuracy_tolerance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "best_accuracy_epoch", "best_nll_epoch", "best_ece_epoch",
        "accuracy_constrained_best_nll_epoch",
    )}, ensure_ascii=False))


if __name__ == "__main__":
    main()
