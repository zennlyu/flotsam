"""stats — the statistical primitives every evaluation module needs.

Four modules grew their own copy of two tiny things: "average rank with ties"
(two different implementations - a loop over unique values and a bincount
version) and "correlation that must not explode when one side has zero
variance" (four copies). The zero-variance fallback had drifted too: the
beaching and seasonal paths answer 0.0 ("there is no ordering information
here"), the cross-validation path answers NaN ("undefined, do not compare").
Both answers are defensible, so the fallback is now an explicit argument at the
call site instead of an accident of which copy you happened to import.
"""

from __future__ import annotations

import numpy as np

__all__ = ["corr", "rankdata", "spearman"]


def rankdata(x) -> np.ndarray:
    """Average ranks (ties share the mean of their positions), pure numpy.

    This is the transform Spearman's rho is defined on. `scipy.stats.rankdata`
    would do it, but scipy is not a hard dependency of the evaluation paths.
    """
    x = np.asarray(x, dtype=float)
    sorter = np.argsort(x, kind="mergesort")
    inv = np.empty(len(x), dtype=int)
    inv[sorter] = np.arange(len(x))
    sx = x[sorter]
    obs = np.concatenate(([True], sx[1:] != sx[:-1]))
    dense = np.cumsum(obs)[inv]
    cnt = np.bincount(dense)
    counts = cnt[dense]
    # cumcount[j] = how many elements sit in strictly smaller groups (scipy's
    # 'average' rankdata); ties therefore share the mean of their positions.
    cumcount = np.concatenate((np.array([0]), np.cumsum(cnt)[:-1]))
    return cumcount[dense] + (counts + 1) / 2.0


def corr(a, b, *, undefined: float = float("nan")) -> float:
    """Pearson correlation with a degenerate-variance guard.

    Args:
        a, b: equal-length sequences.
        undefined: what to return when either side has zero variance. Pass
            0.0 when "no ordering information" is the honest answer for that
            metric, NaN when the caller must not compare the value at all.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() <= 0 or b.std() <= 0:
        return float(undefined)
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b, *, undefined: float = float("nan")) -> float:
    """Spearman's rho = Pearson on average ranks."""
    return corr(rankdata(a), rankdata(b), undefined=undefined)
