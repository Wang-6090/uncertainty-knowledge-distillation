"""Safe serialization helpers for label-free frozen candidate pools.

This module provides a small label-free adapter from the existing discovery
selection functions to the frozen-pool schema, plus serialization checks. It
does not train a model or derive a candidate rule from evaluation labels.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np


REQUIRED_ARRAYS = {
    "source_index",
    "classification_feature",
    "projection_feature",
    "risk_score",
    "candidate",
    "candidate_weight",
}
FORBIDDEN_ARRAYS = {
    "label",
    "labels",
    "raw_label",
    "raw_labels",
    "is_known",
    "true_known",
    "true_label",
}
PROVENANCE_FIELDS = {
    "dataset",
    "split",
    "seed",
    "checkpoint_sha256",
    "selection_config",
    "feature_config",
}


def _array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_candidate_pool_arrays(
    arrays: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Validate exact schema, row alignment, identity and numerical safety."""
    names = set(arrays)
    forbidden = sorted(names & FORBIDDEN_ARRAYS)
    if forbidden:
        raise ValueError(f"frozen candidate pool contains labels: {forbidden}")
    missing = sorted(REQUIRED_ARRAYS - names)
    extra = sorted(names - REQUIRED_ARRAYS)
    if missing or extra:
        raise ValueError(f"candidate-pool schema mismatch; missing={missing}, extra={extra}")

    result = {name: np.asarray(arrays[name]) for name in REQUIRED_ARRAYS}
    raw_source_index = result["source_index"]
    if not np.issubdtype(raw_source_index.dtype, np.integer):
        raise ValueError("source_index must use an integer dtype")
    source_index = np.asarray(raw_source_index, dtype=np.int64)
    if source_index.ndim != 1 or len(source_index) == 0:
        raise ValueError("source_index must be a non-empty one-dimensional array")
    sample_count = len(source_index)
    if len(np.unique(source_index)) != sample_count:
        raise ValueError("source_index must uniquely identify every exported sample")
    result["source_index"] = source_index

    for name in REQUIRED_ARRAYS - {"source_index"}:
        if result[name].ndim == 0 or len(result[name]) != sample_count:
            raise ValueError(f"array {name!r} is not row-aligned")
    for name in ("classification_feature", "projection_feature"):
        result[name] = np.asarray(result[name], dtype=np.float32)
        if result[name].ndim != 2 or result[name].shape[1] == 0:
            raise ValueError(f"{name} must be a non-empty 2-D feature matrix")
        if not np.isfinite(result[name]).all():
            raise ValueError(f"{name} contains non-finite values")
    for name in ("risk_score", "candidate_weight"):
        result[name] = np.asarray(result[name], dtype=np.float32).reshape(-1)
        if not np.isfinite(result[name]).all():
            raise ValueError(f"{name} contains non-finite values")
    raw_candidate = np.asarray(result["candidate"])
    if not (np.issubdtype(raw_candidate.dtype, np.bool_) or np.issubdtype(raw_candidate.dtype, np.integer)):
        raise ValueError("candidate must use a boolean or integer dtype")
    if not np.isin(raw_candidate, (0, 1)).all():
        raise ValueError("candidate must contain only boolean/0/1 values")
    result["candidate"] = np.asarray(raw_candidate, dtype=np.uint8).reshape(-1)
    if (result["candidate_weight"] < 0).any():
        raise ValueError("candidate_weight must be non-negative")
    return {name: result[name] for name in sorted(REQUIRED_ARRAYS)}


def build_frozen_candidate_pool_arrays(
    outputs: Mapping[str, np.ndarray],
    *,
    source_index: np.ndarray,
    risk_score: np.ndarray,
    detector_candidate_mask: np.ndarray,
    cluster_candidate_mode: str,
    candidate_purify: str,
    candidate_keep_ratio: float,
) -> dict[str, np.ndarray]:
    """Apply the same candidate ranking/purification helpers as discovery.

    Truth-bearing keys in ``outputs`` are intentionally never accessed. They
    may be present because the existing evaluator returns them for a separate
    retrospective report, but only features, scores, and the detector mask
    influence this frozen artifact.
    """
    from novel_discovery.pipeline import (
        candidate_purification_weights,
        purify_candidate_mask,
        select_cluster_candidate_mask,
    )

    scores = np.asarray(risk_score, dtype=np.float32).reshape(-1)
    detector_mask = np.asarray(detector_candidate_mask, dtype=bool).reshape(-1)
    if scores.shape != detector_mask.shape:
        raise ValueError("risk_score and detector_candidate_mask must align")
    if not np.isfinite(scores).all():
        raise ValueError("risk_score contains non-finite values")
    if len(np.asarray(source_index).reshape(-1)) != len(scores):
        raise ValueError("source_index must align with discovery outputs")

    ranked_mask = select_cluster_candidate_mask(
        outputs, detector_mask, mode=cluster_candidate_mode
    )
    final_mask, _ = purify_candidate_mask(
        outputs,
        ranked_mask,
        mode=candidate_purify,
        keep_ratio=candidate_keep_ratio,
        open_score=scores,
    )
    weights = candidate_purification_weights(
        outputs, final_mask, mode=candidate_purify
    )
    if "features" not in outputs or "projections" not in outputs:
        raise ValueError("frozen export requires classification and projection features")
    return validate_candidate_pool_arrays(
        {
            "source_index": source_index,
            "classification_feature": outputs["features"],
            "projection_feature": outputs["projections"],
            "risk_score": scores,
            "candidate": np.asarray(final_mask, dtype=np.uint8),
            "candidate_weight": np.asarray(weights, dtype=np.float32),
        }
    )


def write_frozen_candidate_pool(
    path: str | Path,
    arrays: Mapping[str, np.ndarray],
    provenance: Mapping[str, object],
) -> dict:
    """Write a label-free schema-v2 NPZ and adjacent integrity metadata."""
    path = Path(path)
    normalized = validate_candidate_pool_arrays(arrays)
    missing_provenance = sorted(PROVENANCE_FIELDS - set(provenance))
    if missing_provenance:
        raise ValueError(f"provenance is missing required fields: {missing_provenance}")
    checkpoint_digest = provenance["checkpoint_sha256"]
    if (
        not isinstance(checkpoint_digest, str)
        or len(checkpoint_digest) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in checkpoint_digest)
    ):
        raise ValueError("checkpoint_sha256 must be a 64-character SHA-256 hex digest")

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **normalized)
    metadata = {
        "schema_version": 2,
        "labels_exported": False,
        "sample_count": int(len(normalized["source_index"])),
        "source_index_sha256": _array_sha256(normalized["source_index"]),
        "array_sha256": {
            name: _array_sha256(values) for name, values in normalized.items()
        },
        "artifact_sha256": _file_sha256(path),
        "provenance": dict(provenance),
    }
    metadata_path = path.with_name("candidate_pool_metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return metadata


def frozen_candidate_pool_report_summary(
    arrays: Mapping[str, np.ndarray], metadata: Mapping[str, object]
) -> dict[str, object]:
    """Return safe, label-free pool counts and digests for the discovery report."""
    normalized = validate_candidate_pool_arrays(arrays)
    sample_count = len(normalized["source_index"])
    if int(metadata.get("sample_count", -1)) != sample_count:
        raise ValueError("candidate-pool metadata sample_count does not match arrays")
    for key in ("artifact_sha256", "source_index_sha256"):
        if not isinstance(metadata.get(key), str) or not metadata[key]:
            raise ValueError(f"candidate-pool metadata is missing {key}")
    return {
        "path": "candidate_pool.npz",
        "sample_count": int(sample_count),
        "candidate_count": int(np.count_nonzero(normalized["candidate"])),
        "labels_exported": False,
        "artifact_sha256": metadata["artifact_sha256"],
        "source_index_sha256": metadata["source_index_sha256"],
    }


def load_frozen_candidate_pool(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    """Read and re-verify a schema-v2 frozen pool before downstream analysis."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as payload:
        arrays = validate_candidate_pool_arrays(
            {name: payload[name] for name in payload.files}
        )
    metadata_path = path.with_name("candidate_pool_metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 2 or metadata.get("labels_exported") is not False:
        raise ValueError("candidate-pool metadata must declare schema v2 and labels_exported=false")
    provenance = metadata.get("provenance")
    if not isinstance(provenance, dict) or not PROVENANCE_FIELDS.issubset(provenance):
        raise ValueError("candidate-pool metadata is missing required provenance")
    if metadata.get("source_index_sha256") != _array_sha256(arrays["source_index"]):
        raise ValueError("candidate-pool source-index digest does not match metadata")
    expected = metadata.get("array_sha256")
    if not isinstance(expected, dict) or set(expected) != set(arrays):
        raise ValueError("candidate-pool metadata has an invalid array digest inventory")
    for name, values in arrays.items():
        if expected[name] != _array_sha256(values):
            raise ValueError(f"candidate-pool array digest mismatch: {name}")
    if metadata.get("artifact_sha256") != _file_sha256(path):
        raise ValueError("candidate-pool artifact digest does not match metadata")
    if metadata.get("sample_count") != len(arrays["source_index"]):
        raise ValueError("candidate-pool sample_count does not match arrays")
    return arrays, metadata
