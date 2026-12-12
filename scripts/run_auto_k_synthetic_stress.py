"""Synthetic-only stress test for the experimental one-SE Auto-K selector."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from novel_discovery.auto_k_uncertainty import estimate_k_by_subsample_silhouette  # noqa: E402


N_SAMPLES = 600
N_DIMENSIONS = 8
TRUE_K = 6
MAX_K = 10
DATA_SEEDS = tuple(range(100, 110))
SUBSAMPLE_REPEATS = 12
SAMPLE_FRACTION = 0.8
N_INIT = 5
OUTPUT = ROOT / "analysis" / "auto_k_subsample_silhouette_synthetic_20261207.json"


def unit_centers(rng: np.random.Generator, count: int, dimensions: int) -> np.ndarray:
    centers = rng.normal(size=(count, dimensions))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    return centers


def make_case(name: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if name in {"balanced_separated", "imbalanced_separated", "balanced_overlap"}:
        centers = unit_centers(rng, TRUE_K, N_DIMENSIONS)
        if name == "balanced_overlap":
            centers *= 4.0
            standard_deviation = 1.5
        else:
            centers *= 8.0
            standard_deviation = 0.8
        if name == "imbalanced_separated":
            counts = np.asarray([200, 130, 100, 70, 60, 40])
        else:
            counts = np.full(TRUE_K, N_SAMPLES // TRUE_K)
    elif name == "hierarchical_pairs":
        coarse_centers = unit_centers(rng, 3, N_DIMENSIONS) * 8.0
        centers = []
        for coarse in coarse_centers:
            offset = rng.normal(size=N_DIMENSIONS)
            offset /= np.linalg.norm(offset)
            centers.extend((coarse - 1.2 * offset, coarse + 1.2 * offset))
        centers = np.asarray(centers)
        counts = np.full(TRUE_K, N_SAMPLES // TRUE_K)
        standard_deviation = 0.8
    else:
        raise ValueError(f"unknown synthetic case: {name}")

    features, labels = [], []
    for label, (center, count) in enumerate(zip(centers, counts)):
        features.append(rng.normal(center, standard_deviation, size=(int(count), N_DIMENSIONS)))
        labels.extend([label] * int(count))
    order = rng.permutation(N_SAMPLES)
    return np.concatenate(features, axis=0)[order].astype(np.float32), np.asarray(labels)[order]


def full_silhouette_argmax(features: np.ndarray, seed: int) -> tuple[int, dict[int, float]]:
    curve = {}
    for k in range(2, MAX_K + 1):
        labels = KMeans(
            n_clusters=k, n_init=N_INIT, random_state=seed + 1000 + k
        ).fit_predict(features)
        curve[k] = float(silhouette_score(features, labels))
    selected_k = max(curve, key=lambda k: (curve[k], -k))
    return int(selected_k), curve


def summarize(values: list[int]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    return {
        "mean_k": float(array.mean()),
        "median_k": float(np.median(array)),
        "std_k": float(array.std(ddof=1)),
        "exact_k_rate": float(np.mean(array == TRUE_K)),
        "mean_absolute_error": float(np.mean(np.abs(array - TRUE_K))),
        "underestimate_rate": float(np.mean(array < TRUE_K)),
        "overestimate_rate": float(np.mean(array > TRUE_K)),
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    cases = (
        "balanced_separated",
        "imbalanced_separated",
        "balanced_overlap",
        "hierarchical_pairs",
    )
    result: dict[str, object] = {
        "protocol": "synthetic-only paired Auto-K selector stress; labels used only for scoring",
        "settings": {
            "n_samples": N_SAMPLES,
            "n_dimensions": N_DIMENSIONS,
            "true_k": TRUE_K,
            "search_k": [2, MAX_K],
            "data_seeds": list(DATA_SEEDS),
            "one_se_repeats": SUBSAMPLE_REPEATS,
            "one_se_sample_fraction": SAMPLE_FRACTION,
            "one_se_multiplier": 1.0,
            "kmeans_n_init": N_INIT,
        },
        "cases": {},
    }
    case_results: dict[str, object] = {}
    for case in cases:
        baseline_ks, one_se_ks, paired_abs_error_delta = [], [], []
        per_seed = []
        for seed in DATA_SEEDS:
            features, evaluation_labels = make_case(case, seed)
            baseline_k, curve = full_silhouette_argmax(features, seed)
            one_se = estimate_k_by_subsample_silhouette(
                features,
                MAX_K,
                repeats=SUBSAMPLE_REPEATS,
                sample_fraction=SAMPLE_FRACTION,
                n_init=N_INIT,
                random_state=seed + 1000,
                one_se=1.0,
            )
            selected_k = int(one_se["selected_k"])
            if len(evaluation_labels) != N_SAMPLES or len(np.unique(evaluation_labels)) != TRUE_K:
                raise RuntimeError("synthetic scoring labels failed their construction contract")
            baseline_ks.append(baseline_k)
            one_se_ks.append(selected_k)
            paired_abs_error_delta.append(
                abs(selected_k - TRUE_K) - abs(baseline_k - TRUE_K)
            )
            per_seed.append(
                {
                    "seed": seed,
                    "baseline_silhouette_argmax_k": baseline_k,
                    "one_se_k": selected_k,
                    "one_se_peak_mean_k": int(one_se["peak_mean_k"]),
                    "one_se_peak_standard_error": float(one_se["peak_standard_error"]),
                    "paired_absolute_k_error_delta": paired_abs_error_delta[-1],
                    "baseline_curve_peak_score": curve[baseline_k],
                }
            )
        case_results[case] = {
            "baseline_silhouette_argmax": summarize(baseline_ks),
            "one_se_subsample_silhouette": summarize(one_se_ks),
            "paired_mean_absolute_k_error_delta_one_se_minus_baseline": float(
                np.mean(paired_abs_error_delta)
            ),
            "per_seed": per_seed,
        }
        print(
            f"{case}: baseline={summarize(baseline_ks)}; "
            f"one_se={summarize(one_se_ks)}; "
            f"paired_delta={np.mean(paired_abs_error_delta):+.3f}",
            flush=True,
        )
    result["cases"] = case_results
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
