import json

from scripts.run_student_deterministic_horizon_pair import compare_early_history


def _write_history(path, offset=0.0):
    history = []
    for epoch in range(1, 5):
        history.append({
            "epoch": epoch,
            "validation": {"known_acc": 0.7 + epoch * 0.01 + offset},
            "train": {"ce": 1.0 / epoch + offset, "kd": 2.0 / epoch + offset},
        })
    path.write_text(json.dumps(history), encoding="utf-8")


def test_early_history_gate_accepts_matching_four_epoch_anchor(tmp_path):
    path = tmp_path / "history.json"
    _write_history(path)
    reference = [
        {"epoch": epoch, "known_acc": 0.7 + epoch * 0.01,
         "train_ce": 1.0 / epoch, "train_kd": 2.0 / epoch}
        for epoch in range(1, 5)
    ]

    result = compare_early_history(reference, path)

    assert result["pass_1e_6"]
    assert all(value == 0.0 for row in result["deltas"] for value in row.values())


def test_early_history_gate_rejects_metric_mismatch(tmp_path):
    path = tmp_path / "history.json"
    _write_history(path, offset=2e-6)
    reference = [
        {"epoch": epoch, "known_acc": 0.7 + epoch * 0.01,
         "train_ce": 1.0 / epoch, "train_kd": 2.0 / epoch}
        for epoch in range(1, 5)
    ]

    result = compare_early_history(reference, path)

    assert not result["pass_1e_6"]
