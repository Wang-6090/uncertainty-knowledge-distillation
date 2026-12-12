"""Experimental, label-free Auto-K selection by subsample silhouette uncertainty.

This module is intentionally isolated from the production discovery pipeline.
It estimates the sampling uncertainty of the silhouette-vs-K curve and applies
the one-standard-error rule; it does not inspect labels or alter any defaults.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def _one_se_selection(
    candidate_ks: np.ndarray,
    means: np.ndarray,
    standard_errors: np.ndarray,
    multiplier: float,
) -> tuple[int, int, float, np.ndarray]:
    """Return selected index, peak index, cutoff, and eligibility mask."""
    best_index = int(np.argmax(means))
    cutoff = float(means[best_index] - multiplier * standard_errors[best_index])
    eligible = means >= cutoff
    selected_index = int(np.argmin(np.where(eligible, candidate_ks, np.iinfo(np.int64).max)))
    return selected_index, best_index, cutoff, eligible


def estimate_k_by_subsample_silhouette(
    features: np.ndarray,
    max_clusters: int,
    *,
    repeats: int = 20,
    sample_fraction: float = 0.8,
    n_init: int = 10,
    random_state: int = 42,
    one_se: float = 1.0,
) -> dict[str, object]:
    """Select the smallest K within ``one_se`` standard errors of peak mean.

    Each repeat draws one subset without replacement, shared by every K, fits
    KMeans on that subset, and measures silhouette on the same fitted subset.
    This paired design makes the per-K means comparable.  The returned SE is
    across subsamples (not across KMeans initializations); ``n_init`` averages
    initialization noise within each subsample.
    """
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("features must be a non-empty 2-D matrix")
    if not np.isfinite(values).all():
        raise ValueError("features must contain only finite values")
    n_samples = len(values)
    if n_samples < 4:
        raise ValueError("at least four candidate features are required")
    if not isinstance(max_clusters, (int, np.integer)) or max_clusters < 2:
        raise ValueError("max_clusters must be an integer >= 2")
    if not isinstance(repeats, (int, np.integer)) or repeats < 2:
        raise ValueError("repeats must be an integer >= 2")
    if not isinstance(n_init, (int, np.integer)) or n_init < 1:
        raise ValueError("n_init must be an integer >= 1")
    if not math.isfinite(sample_fraction) or not 0.0 < sample_fraction <= 1.0:
        raise ValueError("sample_fraction must be in (0, 1]")
    if not math.isfinite(one_se) or one_se < 0.0:
        raise ValueError("one_se must be finite and non-negative")

    sample_size = min(n_samples, max(4, int(math.ceil(sample_fraction * n_samples))))
    upper = min(int(max_clusters), sample_size - 1)
    if upper < 2:
        raise ValueError("subsample size must support at least K=2")
    candidate_ks = np.arange(2, upper + 1, dtype=int)
    scores = np.empty((int(repeats), len(candidate_ks)), dtype=np.float64)
    rng = np.random.default_rng(random_state)

    for repeat in range(int(repeats)):
        indices = rng.choice(n_samples, size=sample_size, replace=False)
        subset = values[indices]
        for column, k in enumerate(candidate_ks):
            model = KMeans(
                n_clusters=int(k),
                n_init=int(n_init),
                random_state=int(random_state) + int(k),
            ).fit(subset)
            labels = model.labels_
            unique_labels = np.unique(labels)
            if len(unique_labels) < 2 or len(unique_labels) >= sample_size:
                raise RuntimeError(
                    f"invalid KMeans partition for K={k}, repeat={repeat}: "
                    f"{len(unique_labels)} distinct labels"
                )
            scores[repeat, column] = silhouette_score(subset, labels)

    means = scores.mean(axis=0)
    standard_errors = scores.std(axis=0, ddof=1) / math.sqrt(int(repeats))
    selected_index, best_index, cutoff, eligible = _one_se_selection(
        candidate_ks, means, standard_errors, one_se
    )
    diagnostics = [
        {
            "k": int(k),
            "mean_silhouette": float(means[index]),
            "se_silhouette": float(standard_errors[index]),
            "within_one_se_of_best": bool(eligible[index]),
        }
        for index, k in enumerate(candidate_ks)
    ]
    return {
        "selected_k": int(candidate_ks[selected_index]),
        "peak_mean_k": int(candidate_ks[best_index]),
        "peak_mean_silhouette": float(means[best_index]),
        "peak_standard_error": float(standard_errors[best_index]),
        "one_se_cutoff": cutoff,
        "subsample_size": int(sample_size),
        "repeats": int(repeats),
        "sample_fraction": float(sample_fraction),
        "one_se_multiplier": float(one_se),
        "diagnostics": diagnostics,
    }
