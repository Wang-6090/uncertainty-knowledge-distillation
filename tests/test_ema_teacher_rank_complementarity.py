from __future__ import annotations

import numpy as np
import pytest

from scripts.audit_ema_teacher_rank_complementarity import paired_rank_summary


def test_paired_rank_summary_counts_better_equal_and_worse_candidate_rows():
    reference = np.array([5, 3, 4, 2])
    candidate = np.array([2, 3, 6, 1])

    result = paired_rank_summary(reference, candidate)

    assert result["candidate_better_rate"] == pytest.approx(0.5)
    assert result["equal_rate"] == pytest.approx(0.25)
    assert result["candidate_worse_rate"] == pytest.approx(0.25)
    assert result["mean_rank_advantage_reference_minus_candidate"] == pytest.approx(0.5)


def test_identical_rankings_have_no_paired_advantage():
    ranks = np.array([1, 4, 2])
    result = paired_rank_summary(ranks, ranks)

    assert result["candidate_better_rate"] == 0.0
    assert result["equal_rate"] == 1.0
    assert result["candidate_worse_rate"] == 0.0
    assert result["mean_rank_advantage_reference_minus_candidate"] == 0.0
