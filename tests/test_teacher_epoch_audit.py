import json

import pytest

from scripts.audit_teacher_epoch_history import load_records, normalize_records, summarize_records


def test_audit_accepts_nested_json_metrics(tmp_path):
    path = tmp_path / "history.json"
    path.write_text(json.dumps({"epochs": [
        {"epoch": 1, "validation": {"known_acc": 0.2, "nll": 1.0, "ece": 0.2}},
        {"epoch": 2, "validation": {"known_acc": 0.3, "nll": 1.2, "ece": 0.4}},
    ]}), encoding="utf-8")
    report = summarize_records(load_records(path), known_classes=5, accuracy_tolerance=0.0)
    assert report["best_accuracy_epoch"] == 2
    assert report["best_nll_epoch"] == 1
    assert report["accuracy_constrained_best_nll_epoch"] == 2
    # The gate is strict: epoch 1 is exactly the 1 / 5 uniform-accuracy
    # baseline, so only epoch 2 passes.
    assert report["sanity_gate_pass_epochs"] == [2]


def test_audit_accepts_pilot_b_metric_names():
    rows = normalize_records([{
        "epoch": 1,
        "selection": {
            "known_acc": 0.2,
            "known_nll": 3.0,
            "known_ece_15": 0.1,
            "selection_classes_covered": 72,
        },
    }])
    assert rows[0]["ece"] == 0.1
    assert rows[0]["class_coverage"] == 72.0


def test_audit_handles_jsonl_and_missing_optional_metrics(tmp_path):
    path = tmp_path / "history.jsonl"
    path.write_text('{"epoch": 1, "known_acc": 0.2}\n{"epoch": 2, "known_acc": 0.4}\n', encoding="utf-8")
    rows = normalize_records(load_records(path), known_classes=5)
    assert [row["epoch"] for row in rows] == [1, 2]
    assert summarize_records(rows, known_classes=5)["best_nll_epoch"] is None


def test_audit_rejects_duplicate_or_invalid_accuracy():
    with pytest.raises(ValueError, match="duplicate"):
        normalize_records([{"epoch": 1, "known_acc": 0.2}, {"epoch": 1, "known_acc": 0.3}])
    with pytest.raises(ValueError, match="invalid"):
        normalize_records([{"epoch": 1, "known_acc": 1.2}])
