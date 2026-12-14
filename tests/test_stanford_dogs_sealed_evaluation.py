"""Synthetic tests for the sealed Stanford Dogs evaluator.

These tests are intentionally data-free: they must pass without the local Dogs
images, because the evaluator has to be frozen and audited *before* any final
label is unsealed.
"""

import math

import numpy as np
import pytest
import torch

from novel_discovery.stanford_dogs_sealed_evaluation import (
    EVALUATION_RECIPE_FIELDS,
    REPORT_SCHEMA,
    assert_report_whitelist,
    auto_k_silhouette,
    clustering_scores,
    evaluate_sealed_predictions,
    fit_known_coverage_threshold,
    max_softmax_scores,
    prepare_projection_features,
)
from novel_discovery.stanford_dogs_protocol import load_stanford_dogs_final_evaluation_view


# ------------------------------------------------------------------------- #
# Threshold: direction, order statistic, boundary, ties
# ------------------------------------------------------------------------- #
def test_threshold_direction_separates_low_known_from_high_novel():
    known = np.linspace(0.0, 0.2, 100)
    novel = np.linspace(0.8, 1.0, 100)
    fit = fit_known_coverage_threshold(known, 0.95)
    assert 0.0 <= fit["threshold"] <= 1.0
    # Known scores are accepted, novel scores are rejected.
    assert np.mean(known <= fit["threshold"]) >= 0.9
    assert np.mean(novel <= fit["threshold"]) == 0.0


def test_threshold_matches_order_statistic_definition():
    scores = np.arange(1, 41, dtype=float)  # n = 40
    fit = fit_known_coverage_threshold(scores, 0.95)
    expected_rank = math.ceil((40 + 1) * 0.95)  # 39
    assert fit["requested_rank"] == expected_rank
    assert fit["effective_rank"] == 39
    assert fit["threshold"] == pytest.approx(float(scores[38]))
    assert fit["empirical_calibration_coverage"] == pytest.approx(39 / 40)
    assert fit["at_upper_boundary"] is False


def test_threshold_finite_sample_upper_boundary_uses_max_score():
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    fit = fit_known_coverage_threshold(scores, 0.95)
    assert fit["at_upper_boundary"] is True
    assert fit["threshold"] == pytest.approx(0.5)
    assert fit["empirical_calibration_coverage"] == pytest.approx(1.0)
    assert fit["n_calibration"] == 5


def test_threshold_ties_are_included_and_coverage_is_reported():
    # n=100, rank=ceil(101*0.95)=96 lands inside the tie block of 10 scores.
    # Ties are included, so empirical coverage is 1.0 rather than 0.95.
    scores = np.concatenate([np.full(90, 0.1), np.full(10, 0.5)])
    fit = fit_known_coverage_threshold(scores, 0.95)
    assert fit["threshold"] == pytest.approx(0.5)
    assert fit["requested_rank"] == 96
    assert fit["ties_at_threshold"] == 10
    assert fit["empirical_calibration_coverage"] == pytest.approx(1.0)
    assert fit["empirical_calibration_coverage"] > fit["target_coverage"]


def test_threshold_rejects_bad_inputs():
    with pytest.raises(ValueError):
        fit_known_coverage_threshold([], 0.95)
    with pytest.raises(ValueError):
        fit_known_coverage_threshold([0.1, float("nan")], 0.95)
    with pytest.raises(ValueError):
        fit_known_coverage_threshold([0.1, 0.2], 1.5)


# ------------------------------------------------------------------------- #
# Scores and Auto-K must never require the true class count
# ------------------------------------------------------------------------- #
def test_max_softmax_scores_are_bounded_and_monotone():
    logits = np.array([[10.0, 0.0], [1.0, 1.0], [0.0, 10.0]])
    scores = max_softmax_scores(logits)
    assert scores.shape == (3,)
    assert scores.min() >= 0.0 and scores.max() <= 1.0
    assert scores[1] > scores[0]  # flat distribution is more novel-like


def test_auto_k_signature_has_no_true_k_parameter():
    import inspect

    parameters = set(inspect.signature(auto_k_silhouette).parameters)
    assert "k_true" not in parameters
    assert "n_classes" not in parameters
    assert parameters >= {"features", "k_min", "k_max", "seed", "n_init"}


def test_auto_k_recovers_three_synthetic_blobs_without_labels():
    rng = np.random.default_rng(0)
    blobs = np.concatenate(
        [rng.normal(center, 0.15, size=(60, 8)) for center in ([0, 0, 0, 0, 0, 0, 0, 0],
                                                               [6, 0, 0, 0, 0, 0, 0, 0],
                                                               [0, 6, 0, 0, 0, 0, 0, 0])]
    )
    result = auto_k_silhouette(blobs, k_min=2, k_max=8, seed=42)
    assert result["k"] in {2, 3, 4}
    assert result["search_range_limited"] is False
    assert set(result["silhouette_by_k"]) == {str(k) for k in range(2, 9)}


def test_auto_k_flags_limited_search_range():
    rng = np.random.default_rng(1)
    blobs = np.concatenate([rng.normal(c, 0.1, size=(40, 6)) for c in ([0, 0, 0, 0, 0, 0], [8, 0, 0, 0, 0, 0])])
    result = auto_k_silhouette(blobs, k_min=2, k_max=2, seed=42)
    assert result["k"] == 2
    assert result["search_range_limited"] is True


def test_auto_k_handles_too_few_samples():
    result = auto_k_silhouette(np.zeros((2, 4)), k_min=2, k_max=10)
    assert result["search_range_limited"] is True
    assert result["k"] in {1, 2}


def test_projection_features_are_l2_normalised_and_reduced():
    rng = np.random.default_rng(2)
    values = rng.normal(size=(40, 128))
    prepared = prepare_projection_features(values, pca_dim=16)
    assert prepared.shape[0] == 40
    assert prepared.shape[1] <= 16
    norms = np.linalg.norm(prepared, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_clustering_scores_perfect_partition():
    truth = np.array([0, 0, 1, 1, 2, 2])
    prediction = np.array([2, 2, 0, 0, 1, 1])
    scores = clustering_scores(truth, prediction)
    assert scores["acc"] == pytest.approx(1.0)
    assert scores["nmi"] == pytest.approx(1.0)
    assert scores["ari"] == pytest.approx(1.0)


# ------------------------------------------------------------------------- #
# Final-label isolation and report whitelist
# ------------------------------------------------------------------------- #
def test_final_view_requires_explicit_release_before_touching_data(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_stanford_dogs_final_evaluation_view(tmp_path, manifest, release=False)


def _synthetic_evaluation_inputs(seed=7):
    rng = np.random.default_rng(seed)
    # 40 calibration known scores concentrated low, 40 final rows: 20 known, 20 novel.
    calibration = rng.beta(2.0, 8.0, size=40)
    final_known = rng.beta(2.0, 8.0, size=20)
    final_novel = rng.beta(6.0, 2.0, size=20)
    final_scores = np.concatenate([final_known, final_novel])
    known_ids = np.arange(0, 72)
    final_labels = np.concatenate(
        [rng.integers(0, 72, size=20), rng.integers(72, 120, size=20)]
    )
    logits = np.zeros((40, 72), dtype=float)
    logits[:, 0] = 3.0
    logits[20:, 0] = -3.0
    pool_projection_centers = rng.normal(size=(3, 128))
    pool_projections = np.concatenate(
        [center + 0.05 * rng.normal(size=(10, 128)) for center in pool_projection_centers]
    )
    pool_labels = np.repeat([72, 73, 74], 10)
    return dict(
        calibration_scores=calibration,
        final_scores=final_scores,
        final_logits=logits,
        final_labels=final_labels,
        known_class_ids=known_ids,
        pool_projections=pool_projections,
        pool_true_labels=pool_labels,
        k_true_novel=3,
    )


def test_evaluate_sealed_predictions_returns_whitelisted_summary():
    inputs = _synthetic_evaluation_inputs()
    report = evaluate_sealed_predictions(
        arm="ce", seed=20261207, manifest_sha256="a" * 64,
        checkpoint_sha256="b" * 64, **inputs,
    )
    assert set(report) == REPORT_SCHEMA["root"]
    assert report["protocol_flags"] == {
        "final_labels_used_for_selection": False,
        "final_labels_used_for_training": False,
        "auto_k_used_true_class_count": False,
        "threshold_used_final_labels": False,
    }
    assert 0.0 <= report["known_classification"]["accuracy"] <= 1.0
    assert 0.0 <= report["candidate_pool"]["purity"] <= 1.0
    assert report["auto_k"]["k_hat"] is not None
    assert report["evaluation_recipe"] == EVALUATION_RECIPE_FIELDS
    assert_report_whitelist(report)


def test_evaluate_sealed_predictions_allows_empty_candidate_pool():
    inputs = _synthetic_evaluation_inputs()
    inputs["final_scores"] = np.zeros_like(inputs["final_scores"])
    inputs["pool_projections"] = np.empty((0, 128), dtype=np.float32)
    inputs["pool_true_labels"] = np.empty((0,), dtype=np.int64)
    report = evaluate_sealed_predictions(
        arm="ce", seed=20261207, manifest_sha256="a" * 64,
        checkpoint_sha256="b" * 64, **inputs,
    )
    assert report["candidate_pool"]["size"] == 0
    assert report["candidate_pool"]["purity"] is None
    assert report["candidate_pool"]["unknown_coverage"] == 0.0
    assert report["candidate_pool"]["known_pollution_rate"] is None
    assert report["auto_k"]["k_hat"] is None
    assert_report_whitelist(report)


def test_whitelist_rejects_extra_fields_and_per_class_payloads():
    inputs = _synthetic_evaluation_inputs()
    report = evaluate_sealed_predictions(
        arm="ce", seed=20261207, manifest_sha256="a" * 64,
        checkpoint_sha256="b" * 64, **inputs,
    )
    leaked = dict(report)
    leaked["per_class_accuracy"] = {"beagle": 0.9}
    with pytest.raises(ValueError):
        assert_report_whitelist(leaked)

    nested = json_deepcopy(report)
    nested["candidate_pool"]["per_class_counts"] = {"beagle": 3}
    with pytest.raises(ValueError):
        assert_report_whitelist(nested)

    flagged = json_deepcopy(report)
    flagged["protocol_flags"]["final_labels_used_for_selection"] = True
    with pytest.raises(ValueError):
        assert_report_whitelist(flagged)

    drifted = json_deepcopy(report)
    drifted["evaluation_recipe"]["cluster_k_max"] = 30
    with pytest.raises(ValueError):
        assert_report_whitelist(drifted)


def json_deepcopy(value):
    import json

    return json.loads(json.dumps(value))


# ------------------------------------------------------------------------- #
# Extraction plumbing and freeze-record fail-closed checks
# ------------------------------------------------------------------------- #
class _DummyModel(torch.nn.Module):
    """Minimal stand-in emitting the same keys the evaluator consumes."""

    def __init__(self, num_classes: int = 5, proj_dim: int = 8) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.proj_dim = proj_dim

    def forward(self, images):
        batch = images.shape[0]
        logits = torch.zeros(batch, self.num_classes)
        logits[:, 0] = images.flatten(1).mean(dim=1)
        proj = torch.ones(batch, self.proj_dim)
        return {"logits": logits, "proj": proj}


class _SyntheticLabeled(torch.utils.data.Dataset):
    def __init__(self, rows: int = 6, size: int = 8) -> None:
        self.rows = rows
        self.size = size

    def __len__(self):
        return self.rows

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        return torch.randn(3, self.size, self.size, generator=generator), index % 3


def test_extract_returns_aligned_logits_projections_and_labels():
    from scripts.run_stanford_dogs_final_evaluation import extract

    dataset = _SyntheticLabeled(rows=6)
    model = _DummyModel(num_classes=5, proj_dim=8)
    result = extract(model, dataset, torch.device("cpu"), batch_size=4, with_labels=True)
    assert result["logits"].shape == (6, 5)
    assert result["projections"].shape == (6, 8)
    assert result["labels"].shape == (6,)
    assert result["labels"].tolist() == [0, 1, 2, 0, 1, 2]


def _write_fake_run(tmp_path):
    import json

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"status": "frozen; synthetic", "candidate_split": {}}), encoding="utf-8")
    run_root = tmp_path / "run"
    for arm in ("ce", "standard_kd", "head_uncertainty_kd", "mc_epistemic_kd"):
        arm_dir = run_root / f"student_{arm}"
        arm_dir.mkdir(parents=True)
        (arm_dir / "student.pt").write_bytes(b"checkpoint-" + arm.encode())
    return manifest, run_root


def test_freeze_record_roundtrip_and_checkpoint_change_rejected(tmp_path):
    from scripts.run_stanford_dogs_final_evaluation import (
        verify_freeze_record,
        write_freeze_record,
    )

    manifest, run_root = _write_fake_run(tmp_path)
    output = tmp_path / "freeze_record.json"
    record = write_freeze_record(manifest, run_root, 20261207, output)
    assert set(record["arms"]) == {"ce", "standard_kd", "head_uncertainty_kd", "mc_epistemic_kd"}
    assert record["final_evaluation_accessed"] is False
    assert record["evaluator_module_sha256"]
    # A matching record verifies.
    verify_freeze_record(record, manifest, run_root)
    # Touching one checkpoint after freezing must fail closed.
    (run_root / "student_ce" / "student.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        verify_freeze_record(record, manifest, run_root)


def test_freeze_refuses_missing_arm_checkpoint(tmp_path):
    from scripts.run_stanford_dogs_final_evaluation import write_freeze_record

    manifest, run_root = _write_fake_run(tmp_path)
    (run_root / "student_mc_epistemic_kd" / "student.pt").unlink()
    with pytest.raises(FileNotFoundError):
        write_freeze_record(manifest, run_root, 20261207, tmp_path / "freeze.json")


def test_pilot_c_freeze_binds_gate_passed_teacher_temperature_into_recipe(tmp_path):
    import hashlib
    import json
    from scripts.run_stanford_dogs_final_evaluation import (
        verify_freeze_record,
        write_freeze_record,
    )

    known = ["n00000001-a", "n00000002-b"]
    novel = ["n00000003-c"]
    records = {name: [f"{name}/{name.split('-')[0]}_{i}.jpg" for i in range(6)] for name in known}
    labeled = []
    fit = []
    temperature_fit = []
    selection = []
    calibration = []
    hidden = []
    for target, name in enumerate(known):
        temperature_fit.append({"image": records[name][0], "known_target": target})
        fit.extend({"image": p, "known_target": target} for p in records[name][1:4])
        labeled.append({"image": records[name][1], "known_target": target})
        hidden.extend(records[name][2:4])
        selection.append({"image": records[name][4], "known_target": target})
        calibration.append({"image": records[name][5], "known_target": target})
    hidden.append("n00000003-c/n00000003_1.jpg")
    manifest_data = {
        "status": "frozen; synthetic Pilot-C test",
        "protocol_id": "dogs-four-arm-v1-pilot-c-tempcal",
        "candidate_split": {"known_classes": known, "novel_classes": novel},
        "known_roles": {"records": {
            "train": fit, "selection": selection, "calibration": calibration,
            "teacher_temperature_fit": temperature_fit,
        }},
        "student_known_labeled": {"records": labeled},
        "unlabeled_train_pool": {"paths_only": True, "paths": sorted(hidden)},
        "final_evaluation": {"paths_only": True, "paths": [
            "n00000001-a/final.jpg", "n00000002-b/final.jpg", "n00000003-c/final.jpg",
        ]},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
    run_root = tmp_path / "run"
    run_root.mkdir()
    for arm in ("ce", "standard_kd", "head_uncertainty_kd", "mc_epistemic_kd"):
        arm_dir = run_root / f"student_{arm}"
        arm_dir.mkdir()
        (arm_dir / "student.pt").write_bytes(f"checkpoint-{arm}".encode())
    teacher_path = tmp_path / "teacher.pt"
    torch.save({
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "protocol_id": manifest_data["protocol_id"],
        "teacher_gate": {"passed": True},
        "temperature_gate": {"gate_passed": True},
        "teacher_target_temperature": 3.5,
        "known_classes": known,
    }, teacher_path)
    teacher_digest = hashlib.sha256(teacher_path.read_bytes()).hexdigest()
    for arm in ("ce", "standard_kd", "head_uncertainty_kd", "mc_epistemic_kd"):
        torch.save({
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "teacher_checkpoint_sha256": teacher_digest,
            "teacher_target_temperature": 3.5,
            "protocol_id": manifest_data["protocol_id"],
            "arm": arm,
        }, run_root / f"student_{arm}" / "student.pt")
    freeze_path = tmp_path / "freeze.json"
    record = write_freeze_record(
        manifest, run_root, 20261214, freeze_path,
        teacher_checkpoint=teacher_path,
    )
    assert record["protocol_id"] == manifest_data["protocol_id"]
    assert record["teacher_target_temperature"] == 3.5
    assert all(arm["recipe_sha256"] for arm in record["arms"].values())
    verify_freeze_record(record, manifest, run_root, teacher_checkpoint=teacher_path)


def test_version_two_pilot_b_freeze_recipe_remains_verifiable(tmp_path):
    import json
    from scripts.run_stanford_dogs_final_evaluation import (
        recipe_digest,
        verify_freeze_record,
        write_freeze_record,
    )
    from novel_discovery.stanford_dogs_recipe import build_paired_recipe_template

    manifest, run_root = _write_fake_run(tmp_path)
    record = write_freeze_record(manifest, run_root, 20261207, tmp_path / "v3.json")
    arms = build_paired_recipe_template(
        manifest, seed=20261207,
        teacher_checkpoint=str(run_root / "teacher_b" / "teacher.pt"),
        teacher_epochs=30,
    )
    record["freeze_version"] = 2
    for arm, entry in record["arms"].items():
        legacy_recipe = dict(arms[arm])
        legacy_recipe.pop("teacher_target_temperature")
        entry["recipe_sha256"] = recipe_digest(legacy_recipe)
        entry.pop("teacher_checkpoint_sha256", None)
    verify_freeze_record(record, manifest, run_root)
