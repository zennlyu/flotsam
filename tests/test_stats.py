"""stats — the shared statistical primitives (E-06 regression guard).

These exist because four evaluation modules each carried their own copy of
"average rank" and "correlation that must not explode on zero variance", and the
zero-variance fallback had drifted between 0.0 and NaN. The tests pin both the
transform and the explicit fallback policy.
"""

from __future__ import annotations

import numpy as np
import pytest

from flotsam_pipeline import stats


class TestRankdata:
    def test_no_ties_is_the_identity_permutation(self):
        assert np.array_equal(stats.rankdata([3, 1, 4, 2]), [3.0, 1.0, 4.0, 2.0])

    def test_ties_get_the_mean_rank(self):
        # [1, 1, 2, 3] -> positions 1,2 shared, then 3 and 4
        assert np.array_equal(stats.rankdata([1, 1, 2, 3]), [1.5, 1.5, 3.0, 4.0])

    def test_multiple_tie_groups(self):
        assert np.array_equal(
            stats.rankdata([1, 1, 2, 2, 3]), [1.5, 1.5, 3.5, 3.5, 5.0]
        )

    def test_all_tied(self):
        assert np.array_equal(stats.rankdata([2, 2, 2]), [2.0, 2.0, 2.0])

    def test_ties_after_the_first_group_are_not_shifted(self):
        """回归: 早期实现的 cum[dense-1] 下标把第二组之后的秩整体压低."""
        ranks = stats.rankdata([0.0, 0.0, 0.0, 1.0, 2.0])
        assert np.array_equal(ranks, [2.0, 2.0, 2.0, 4.0, 5.0])


class TestCorr:
    def test_perfect_correlation(self):
        assert stats.corr([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)

    def test_anticorrelation(self):
        assert stats.corr([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)

    def test_zero_variance_defaults_to_nan(self):
        """NaN = "undefined, do not compare" (cross-validation口径)."""
        assert np.isnan(stats.corr([1, 1, 1], [1, 2, 3]))

    def test_zero_variance_can_answer_zero(self):
        """0.0 = "no ordering information" (beaching/seasonal 口径)."""
        assert stats.corr([1, 1, 1], [1, 2, 3], undefined=0.0) == 0.0


class TestSpearman:
    def test_monotone_but_nonlinear_is_one(self):
        assert stats.spearman([1, 2, 3, 4], [1, 4, 9, 16]) == pytest.approx(1.0)

    def test_reversed_is_minus_one(self):
        assert stats.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)

    def test_ties_reduce_but_do_not_break(self):
        rho = stats.spearman([1, 1, 2, 3], [1, 2, 3, 4])
        assert 0.0 < rho < 1.0
