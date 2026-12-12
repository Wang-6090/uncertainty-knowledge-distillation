"""Synthetic-only paired screen of Gap Statistic against silhouette Auto-K."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_auto_k_synthetic_stress import (  # noqa: E402
    DATA_SEEDS,
    MAX_K,
    N_DIMENSIONS,
    N_SAMPLES,
    TRUE_K,
    full_silhouette_argmax,
    make_case,
    summarize,
)

REFERENCE_SETS = 10
N_INIT = 5
CASES = (
    "balanced_separated",
    "imbalanced_separated",
    "balanced_overlap",
    "hierarchical_pairs",
)
PRIMARY_CASES = ("balanced_separated", "imbalanced_separated", "balanced_overlap")
OUTPUT = ROOT / "analysis" / "auto_k_gap_synthetic_20261207.json"


def select_gap_k(gap: np.ndarray, standard_error: np.ndarray) -> int:
    """Apply the standard smallest-K Gap rule to K=1..N curve arrays."""
    gaps = np.asarray(gap, dtype=np.float64)
    errors = np.asarray(standard_error, dtype=np.float64)
    if gaps.ndim != 1 or errors.shape != gaps.shape or len(gaps) < 2:
        raise ValueError("gap and standard_error must be equal 1-D arrays of length >= 2")
    if not np.isfinite(gaps).all() or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("gap values must be finite and standard errors finite/non-negative")
    for index in range(len(gaps) - 1):
        if gaps[index] >= gaps[index + 1] - errors[index + 1]:
            return index + 1
    return len(gaps)


def gap_statistic(features: np.ndarray, seed: int) -> dict[str, object]:
    """Estimate Gap curve using PCA-box uniform reference data, without labels."""
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != N_DIMENSIONS or not np.isfinite(matrix).all():
        raise ValueError("features must be a finite matrix with the registered dimension")

    pca = PCA(n_components=matrix.shape[1], svd_solver="full")
    rotated = pca.fit_transform(matrix)
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    rng = np.random.default_rng(seed + 50000)
    references = [rng.uniform(low, high, size=rotated.shape) for _ in range(REFERENCE_SETS)]

    observed_dispersion = np.empty(MAX_K, dtype=np.float64)
    reference_log_dispersion = np.empty((REFERENCE_SETS, MAX_K), dtype=np.float64)
    for k in range(1, MAX_K + 1):
        actual_model = KMeans(
            n_clusters=k, n_init=N_INIT, random_state=seed + 7000 + k
        ).fit(rotated)
        observed_dispersion[k - 1] = max(float(actual_model.inertia_), np.finfo(float).tiny)
        for reference_index, reference in enumerate(references):
            reference_model = KMeans(
                n_clusters=k, n_init=N_INIT, random_state=seed + 7000 + k
            ).fit(reference)
            reference_log_dispersion[reference_index, k - 1] = np.log(
                max(float(reference_model.inertia_), np.finfo(float).tiny)
            )

    log_observed = np.log(observed_dispersion)
    log_reference_mean = reference_log_dispersion.mean(axis=0)
    gap = log_reference_mean - log_observed
    standard_error = reference_log_dispersion.std(axis=0, ddof=1) * np.sqrt(
        1.0 + 1.0 / REFERENCE_SETS
    )
    return {
        "selected_k": select_gap_k(gap, standard_error),
        "reference_sets": REFERENCE_SETS,
        "gap_curve": [float(value) for value in gap],
        "standard_error_curve": [float(value) for value in standard_error],
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    case_results: dict[str, object] = {}
    pooled_primary_gap, pooled_primary_silhouette = [], []
    separated_gap, separated_silhouette = [], []

    for case in CASES:
        gap_ks, silhouette_ks, per_seed = [], [], []
        for seed in DATA_SEEDS:
            features, scoring_labels = make_case(case, seed)
            silhouette_k, _ = full_silhouette_argmax(features, seed)
            gap_result = gap_statistic(features, seed)
            gap_k = int(gap_result["selected_k"])
            if len(scoring_labels) != N_SAMPLES or len(np.unique(scoring_labels)) != TRUE_K:
                raise RuntimeError("synthetic scoring labels failed their construction contract")
            gap_ks.append(gap_k)
            silhouette_ks.append(silhouette_k)
            per_seed.append(
                {
                    "seed": seed,
                    "gap_k": gap_k,
                    "silhouette_argmax_k": silhouette_k,
                    "paired_abs_error_delta_gap_minus_silhouette": abs(gap_k - TRUE_K)
                    - abs(silhouette_k - TRUE_K),
                    "gap_curve": gap_result["gap_curve"],
                    "gap_standard_error_curve": gap_result["standard_error_curve"],
                }
            )
            if case in PRIMARY_CASES:
                pooled_primary_gap.append(abs(gap_k - TRUE_K))
                pooled_primary_silhouette.append(abs(silhouette_k - TRUE_K))
            if case in {"balanced_separated", "imbalanced_separated"}:
                separated_gap.append(gap_k == TRUE_K)
                separated_silhouette.append(silhouette_k == TRUE_K)

        result = {
            "gap_statistic": summarize(gap_ks),
            "silhouette_argmax": summarize(silhouette_ks),
            "paired_mean_abs_error_delta_gap_minus_silhouette": float(
                np.mean([abs(g - TRUE_K) - abs(s - TRUE_K) for g, s in zip(gap_ks, silhouette_ks)])
            ),
            "per_seed": per_seed,
        }
        case_results[case] = result
        print(f"{case}: {result}", flush=True)

    primary_gap_mae = float(np.mean(pooled_primary_gap))
    primary_silhouette_mae = float(np.mean(pooled_primary_silhouette))
    separated_gap_accuracy = float(np.mean(separated_gap))
    separated_silhouette_accuracy = float(np.mean(separated_silhouette))
    result = {
        "protocol": "synthetic-only, pre-registered PCA-box Gap Statistic screen",
        "settings": {
            "n_samples": N_SAMPLES,
            "n_dimensions": N_DIMENSIONS,
            "true_k_for_scoring_only": TRUE_K,
            "search_k_gap": [1, MAX_K],
            "search_k_silhouette": [2, MAX_K],
            "data_seeds": list(DATA_SEEDS),
            "reference_sets": REFERENCE_SETS,
            "kmeans_n_init": N_INIT,
            "reference_box": "uniform within PCA-rotated per-feature min/max box",
        },
        "primary_screen": {
            "cases": list(PRIMARY_CASES),
            "gap_pooled_mae": primary_gap_mae,
            "silhouette_pooled_mae": primary_silhouette_mae,
            "mae_reduction_gap_minus_silhouette": primary_silhouette_mae - primary_gap_mae,
            "separated_cases_gap_exact_rate": separated_gap_accuracy,
            "separated_cases_silhouette_exact_rate": separated_silhouette_accuracy,
            "advance_to_new_synthetic_stress": bool(
                primary_silhouette_mae - primary_gap_mae >= 0.5
                and separated_gap_accuracy >= separated_silhouette_accuracy - 0.05
            ),
        },
        "cases": case_results,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
