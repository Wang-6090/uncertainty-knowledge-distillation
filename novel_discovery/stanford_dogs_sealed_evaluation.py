"""Sealed, label-isolating evaluation for the Stanford Dogs four-arm pilot.

This module is intentionally separate from the training-side pipeline: the
sealed evaluator must be auditable on its own and must not be able to leak
final labels back into training or checkpoint selection.

Only two entry points expose data-dependent logic:

* :func:`fit_known_coverage_threshold` -- the pre-registered split-conformal
  pooled 95% known-coverage rule (order statistic, ties included, empirical
  coverage reported);
* :func:`evaluate_sealed_predictions` -- turns already-extracted logits /
  projections plus the calibration threshold into a *whitelisted* summary.

The caller (``scripts/run_stanford_dogs_final_evaluation.py``) is responsible
for constructing the final-evaluation view only after an explicit release.
Nothing here reads images, paths or manifests.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn import metrics
from sklearn.cluster import KMeans

# ------------------------------------------------------------------------- #
# Threshold rule
# ------------------------------------------------------------------------- #
def fit_known_coverage_threshold(
    calibration_scores: Iterable[float],
    target_coverage: float = 0.95,
) -> dict:
    """Fit the pre-registered pooled known-coverage threshold.

    Rule (split-conformal, one-sided): with ``n`` known calibration scores and
    target coverage ``1 - alpha``, the threshold is the ``ceil((n+1)(1-alpha))``
    -th smallest score.  Scores **at or below** the threshold are accepted as
    known, so ties are included, which can only push the empirical coverage
    above the target.  The actual empirical coverage is always reported.

    ``at_upper_boundary`` is True when the requested rank exceeds ``n`` (small
    calibration sets), in which case the largest observed score is used and the
    guarantee degrades to "accept every calibration sample".
    """
    scores = np.asarray(list(calibration_scores), dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("calibration_scores must be a non-empty 1-D sequence")
    if not np.isfinite(scores).all():
        raise ValueError("calibration_scores must be finite")
    target = float(target_coverage)
    if not 0.0 < target < 1.0:
        raise ValueError("target_coverage must be strictly between 0 and 1")
    alpha = 1.0 - target
    n = int(scores.size)
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    at_upper_boundary = rank > n
    effective_rank = min(rank, n)
    ordered = np.sort(scores)
    threshold = float(ordered[effective_rank - 1])
    empirical = float(np.mean(scores <= threshold))
    return {
        "rule": "split_conformal_order_statistic",
        "n_calibration": n,
        "target_coverage": target,
        "alpha": alpha,
        "requested_rank": rank,
        "effective_rank": effective_rank,
        "at_upper_boundary": bool(at_upper_boundary),
        "threshold": threshold,
        "empirical_calibration_coverage": empirical,
        "ties_at_threshold": int(np.sum(scores == threshold)),
    }


# ------------------------------------------------------------------------- #
# Scores and clustering
# ------------------------------------------------------------------------- #
def max_softmax_scores(logits: np.ndarray) -> np.ndarray:
    """Non-conformity score ``1 - max_softmax``; larger means more novel-like."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("logits must be a non-empty 2-D array")
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    softmax = exp / exp.sum(axis=1, keepdims=True)
    return 1.0 - softmax.max(axis=1)


def prepare_projection_features(
    projections: np.ndarray,
    pca_dim: int = 32,
    whiten: bool = True,
) -> np.ndarray:
    """Mirror the frozen ``projection_pca`` recipe: L2 -> PCA(whiten) -> L2."""
    from sklearn.decomposition import PCA

    values = np.asarray(projections, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("projections must be a non-empty 2-D array")
    values = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    if values.shape[1] > 1 and values.shape[0] > 2:
        components = min(int(pca_dim), values.shape[1], values.shape[0] - 1)
        if components >= 2:
            values = PCA(
                n_components=components, whiten=whiten, random_state=42
            ).fit_transform(values)
            values = values / np.maximum(
                np.linalg.norm(values, axis=1, keepdims=True), 1e-12
            )
    return values


def auto_k_silhouette(
    features: np.ndarray,
    *,
    k_min: int = 2,
    k_max: int = 50,
    seed: int = 42,
    n_init: int = 10,
) -> dict:
    """Choose K by silhouette without ever seeing the true novel class count."""
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 3:
        return {
            "k": int(max(1, values.shape[0] if values.ndim == 2 else 0)),
            "search_range_limited": True,
            "k_min": int(k_min),
            "k_max_requested": int(k_max),
            "k_max_effective": int(max(1, values.shape[0] - 1)) if values.ndim == 2 else 0,
            "silhouette_by_k": {},
            "reason": "too_few_candidate_samples",
        }
    n = int(values.shape[0])
    k_min_effective = max(2, min(int(k_min), n - 1))
    k_max_effective = min(int(k_max), n - 1)
    if k_max_effective < k_min_effective:
        return {
            "k": 1,
            "search_range_limited": True,
            "k_min": int(k_min),
            "k_max_requested": int(k_max),
            "k_max_effective": k_max_effective,
            "silhouette_by_k": {},
            "reason": "search_range_empty",
        }
    scores: dict[int, float] = {}
    best_k = k_min_effective
    best_score = -math.inf
    for k in range(k_min_effective, k_max_effective + 1):
        labels = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(values)
        if len(np.unique(labels)) < 2:
            continue
        score = float(metrics.silhouette_score(values, labels))
        scores[k] = score
        # Strict improvement keeps the smallest K on ties.
        if score > best_score + 1e-12:
            best_score = score
            best_k = k
    limited = (best_k >= k_max_effective) or (k_max_effective < int(k_max))
    return {
        "k": int(best_k),
        "best_silhouette": float(best_score) if scores else None,
        "search_range_limited": bool(limited),
        "k_min": int(k_min),
        "k_max_requested": int(k_max),
        "k_max_effective": int(k_max_effective),
        "silhouette_by_k": {str(k): value for k, value in sorted(scores.items())},
    }


def clustering_scores(true_labels: np.ndarray, predicted_labels: np.ndarray) -> dict:
    """ACC (Hungarian), NMI and ARI for a candidate-pool clustering."""
    truth = np.asarray(true_labels)
    prediction = np.asarray(predicted_labels)
    if truth.shape != prediction.shape or truth.size == 0:
        raise ValueError("true and predicted labels must be non-empty and aligned")
    rows = np.unique(truth)
    columns = np.unique(prediction)
    counts = np.zeros((rows.size, columns.size), dtype=np.int64)
    for row, value in enumerate(rows):
        counts[row] = [int(np.sum((truth == value) & (prediction == col))) for col in columns]
    row_ind, col_ind = linear_sum_assignment(counts.max() - counts)
    acc = float(counts[row_ind, col_ind].sum() / truth.size)
    return {
        "acc": acc,
        "nmi": float(metrics.normalized_mutual_info_score(truth, prediction)),
        "ari": float(metrics.adjusted_rand_score(truth, prediction)),
    }


# ------------------------------------------------------------------------- #
# Sealed evaluation
# ------------------------------------------------------------------------- #
REPORT_SCHEMA: dict[str, set[str]] = {
    "root": {
        "mode", "arm", "seed", "manifest_sha256", "checkpoint_sha256",
        "evaluation_recipe", "threshold", "known_classification",
        "unknown_detection", "candidate_pool", "auto_k", "clustering",
        "protocol_flags",
    },
    "threshold": {
        "rule", "n_calibration", "target_coverage", "alpha", "requested_rank",
        "effective_rank", "at_upper_boundary", "threshold",
        "empirical_calibration_coverage", "ties_at_threshold",
    },
    "known_classification": {"accuracy", "n_rows", "n_correct"},
    "unknown_detection": {
        "auroc", "aupr", "known_accept_rate", "unknown_reject_rate", "fpr95",
        "n_known", "n_unknown",
    },
    "candidate_pool": {
        "size", "true_unknown", "known_contaminant", "purity", "unknown_coverage",
        "known_pollution_rate",
    },
    "auto_k": {
        "k_hat", "k_true", "abs_error", "search_range_limited",
        "k_max_requested", "k_max_effective", "best_silhouette",
    },
    "clustering": {"acc", "nmi", "ari", "n_rows"},
    "protocol_flags": {
        "final_labels_used_for_selection", "final_labels_used_for_training",
        "auto_k_used_true_class_count", "threshold_used_final_labels",
    },
}

EVALUATION_RECIPE_FIELDS = {
    "score": "max_softmax",
    "threshold_rule": "split_conformal_order_statistic",
    "target_known_coverage": 0.95,
    "candidate_mode": "detector_rejections",
    "candidate_purification": "none",
    "cluster_feature": "projection_pca",
    "cluster_pca_dim": 32,
    "cluster_selection": "silhouette",
    "cluster_k_min": 2,
    "cluster_k_max": 50,
}


def _clean(value):
    """Map an undefined (NaN) metric to None; keep real numbers untouched."""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


def _require_finite(name: str, values: Iterable[float]) -> None:
    """Reject Inf but allow NaN->None for metrics that are undefined by design."""
    for value in values:
        if value is None:
            continue
        number = float(value)
        # Undefined metrics (for example precision when the candidate pool is
        # empty) are converted to None by _clean before entering the report.
        # Infinity is always an implementation or numerical error.
        if math.isinf(number):
            raise FloatingPointError(f"{name} produced a non-finite value")


def evaluate_sealed_predictions(
    *,
    arm: str,
    seed: int,
    manifest_sha256: str,
    checkpoint_sha256: str,
    calibration_scores: np.ndarray,
    final_scores: np.ndarray,
    final_logits: np.ndarray,
    final_labels: np.ndarray,
    known_class_ids: Iterable[int],
    pool_projections: np.ndarray,
    pool_true_labels: np.ndarray,
    k_true_novel: int,
    target_coverage: float = 0.95,
    k_min: int = 2,
    k_max: int = 50,
) -> dict:
    """Build the whitelisted evaluation report for one frozen arm.

    ``final_labels`` are global breed ids; ``known_class_ids`` marks which of
    them belong to the frozen known split.  All decisions (threshold, Auto-K)
    are made before ``final_labels`` is used, and the returned report contains
    summary metrics only.
    """
    calibration_scores = np.asarray(calibration_scores, dtype=np.float64)
    final_scores = np.asarray(final_scores, dtype=np.float64)
    final_logits = np.asarray(final_logits, dtype=np.float64)
    final_labels = np.asarray(final_labels, dtype=np.int64)
    if final_scores.shape != final_labels.shape:
        raise ValueError("final scores and labels must align")
    if final_logits.shape[0] != final_labels.shape[0]:
        raise ValueError("final logits and labels must align")

    threshold = fit_known_coverage_threshold(calibration_scores, target_coverage)

    known_ids = np.asarray(sorted({int(value) for value in known_class_ids}), dtype=np.int64)
    is_known = np.isin(final_labels, known_ids)

    prediction = final_logits.argmax(axis=1)
    known_rows = int(is_known.sum())
    known_correct = int(np.sum(prediction[is_known] == final_labels[is_known]))
    known_accuracy = float(known_correct / known_rows) if known_rows else float("nan")

    y_unknown = (~is_known).astype(np.int64)
    auroc = (
        float(metrics.roc_auc_score(y_unknown, final_scores))
        if len(np.unique(y_unknown)) > 1 else float("nan")
    )
    aupr = (
        float(metrics.average_precision_score(y_unknown, final_scores))
        if len(np.unique(y_unknown)) > 1 else float("nan")
    )
    known_accept = final_scores[is_known] <= threshold["threshold"]
    unknown_accept = final_scores[~is_known] <= threshold["threshold"]
    known_accept_rate = float(known_accept.mean()) if known_accept.size else float("nan")
    unknown_reject_rate = float((~unknown_accept).mean()) if unknown_accept.size else float("nan")

    # FPR95: false-positive rate among knowns at the threshold that keeps 95% of
    # unknowns rejected.  Reported only as a conventional operating point.
    order = np.argsort(-final_scores)
    sorted_unknown = y_unknown[order] == 1
    positives = int(sorted_unknown.sum())
    negatives = int((~sorted_unknown).sum())
    fpr95 = float("nan")
    if positives and negatives:
        tp = 0
        fp = 0
        fpr95 = 1.0
        for flag in sorted_unknown:
            if flag:
                tp += 1
            else:
                fp += 1
            if tp / positives >= 0.95:
                fpr95 = fp / negatives
                break

    candidate = final_scores > threshold["threshold"]
    pool_size = int(candidate.sum())
    true_unknown_candidate = candidate & (~is_known)
    known_contaminant = int((candidate & is_known).sum())
    true_unknown_total = int((~is_known).sum())
    pool_true_unknown = int(true_unknown_candidate.sum())
    purity = float(pool_true_unknown / pool_size) if pool_size else float("nan")
    unknown_coverage = (
        float(pool_true_unknown / true_unknown_total) if true_unknown_total else float("nan")
    )
    known_pollution = float(known_contaminant / pool_size) if pool_size else float("nan")

    pool_projections = np.asarray(pool_projections, dtype=np.float32)
    pool_true_labels = np.asarray(pool_true_labels, dtype=np.int64)
    if pool_projections.shape[0] != pool_true_labels.shape[0]:
        raise ValueError("pool projections and labels must align")
    if pool_projections.shape[0] > 1:
        features = prepare_projection_features(pool_projections, pca_dim=32, whiten=True)
        auto_k = auto_k_silhouette(features, k_min=k_min, k_max=k_max, seed=42)
        k_true = int(k_true_novel)
        if auto_k["k"] > 1 and features.shape[0] > auto_k["k"]:
            labels = KMeans(
                n_clusters=int(auto_k["k"]), n_init=10, random_state=42
            ).fit_predict(features)
            clustering = clustering_scores(pool_true_labels, labels)
            clustering["n_rows"] = int(features.shape[0])
        else:
            clustering = {"acc": None, "nmi": None, "ari": None, "n_rows": int(features.shape[0])}
    else:
        auto_k = {"k": None, "search_range_limited": True, "best_silhouette": None,
                  "k_max_requested": int(k_max), "k_max_effective": 0}
        clustering = {"acc": None, "nmi": None, "ari": None, "n_rows": int(features_shape(pool_projections))}
        k_true = int(k_true_novel)

    report = {
        "mode": "sealed_final_evaluation",
        "arm": str(arm),
        "seed": int(seed),
        "manifest_sha256": str(manifest_sha256),
        "checkpoint_sha256": str(checkpoint_sha256),
        "evaluation_recipe": dict(EVALUATION_RECIPE_FIELDS),
        "threshold": threshold,
        "known_classification": {
            "accuracy": _clean(known_accuracy),
            "n_rows": known_rows,
            "n_correct": known_correct,
        },
        "unknown_detection": {
            "auroc": _clean(auroc),
            "aupr": _clean(aupr),
            "known_accept_rate": _clean(known_accept_rate),
            "unknown_reject_rate": _clean(unknown_reject_rate),
            "fpr95": _clean(fpr95),
            "n_known": known_rows,
            "n_unknown": true_unknown_total,
        },
        "candidate_pool": {
            "size": pool_size,
            "true_unknown": pool_true_unknown,
            "known_contaminant": known_contaminant,
            "purity": _clean(purity),
            "unknown_coverage": _clean(unknown_coverage),
            "known_pollution_rate": _clean(known_pollution),
        },
        "auto_k": {
            "k_hat": auto_k.get("k"),
            "k_true": k_true,
            "abs_error": (
                abs(int(auto_k["k"]) - k_true) if auto_k.get("k") is not None else None
            ),
            "search_range_limited": auto_k.get("search_range_limited"),
            "k_max_requested": int(k_max),
            "k_max_effective": auto_k.get("k_max_effective"),
            "best_silhouette": auto_k.get("best_silhouette"),
        },
        "clustering": clustering,
        "protocol_flags": {
            "final_labels_used_for_selection": False,
            "final_labels_used_for_training": False,
            "auto_k_used_true_class_count": False,
            "threshold_used_final_labels": False,
        },
    }
    _require_finite(
        "sealed evaluation",
        [
            known_accuracy, auroc, aupr, known_accept_rate, unknown_reject_rate,
            fpr95, purity, unknown_coverage, known_pollution, threshold["threshold"],
        ],
    )
    assert_report_whitelist(report)
    return report


def features_shape(values: np.ndarray) -> int:
    """Row count helper kept separate so the empty-pool branch stays explicit."""
    array = np.asarray(values)
    return int(array.shape[0]) if array.ndim >= 1 else 0


def assert_report_whitelist(report: dict) -> None:
    """Reject any report field that is not part of the pre-registered schema.

    This is the last line of defence against a final evaluation accidentally
    emitting per-sample or per-class information that could flow back into
    model selection.
    """
    if not isinstance(report, dict) or set(report) != REPORT_SCHEMA["root"]:
        raise ValueError(
            f"sealed report must contain exactly {sorted(REPORT_SCHEMA['root'])}"
        )
    for section, allowed in REPORT_SCHEMA.items():
        if section == "root":
            continue
        payload = report[section]
        if not isinstance(payload, dict):
            raise ValueError(f"sealed report section {section!r} must be an object")
        unexpected = set(payload) - allowed
        if unexpected:
            raise ValueError(f"sealed report section {section!r} has extra fields {sorted(unexpected)}")
        for key, value in payload.items():
            if isinstance(value, (dict, list, tuple, np.ndarray)):
                raise ValueError(f"sealed report field {section}.{key} must be a scalar")
    if any(report["protocol_flags"].values()):
        raise ValueError("sealed report protocol flags must all stay False")
    recipe = report["evaluation_recipe"]
    for key, expected in EVALUATION_RECIPE_FIELDS.items():
        if recipe.get(key) != expected:
            raise ValueError(f"sealed report recipe field {key!r} does not match the frozen recipe")
