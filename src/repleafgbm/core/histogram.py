"""Feature binning for histogram-based split search.

Raw features are quantized once per ``fit`` into small integer bins. Split
search then works on bin indices, which keeps per-node cost linear in the
number of rows and bins. This mirrors LightGBM-style histogram training and
gives the future Rust/C++/CUDA backends a simple data layout to target:
a (n_rows, n_features) uint16 matrix plus per-feature threshold arrays.

Bin semantics for feature j with thresholds t[0] < ... < t[k-1]:

* bin b in [0, k-1]  -> x <= t[b] (and x > t[b-1] for b > 0)
* bin k              -> x > t[k-1]
* bin k + 1          -> missing (NaN). Missing always routes left in v0.
"""

from __future__ import annotations

import numpy as np

from repleafgbm.utils.parallel import map_features

#: Cells of the lookup table in ``_count_below``, and the most thresholds one may hold.
_CELLS, _MAX_PER_CELL = 2048, 8


def _sorted_quantile(values: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """``np.quantile(values, qs)`` for sorted values, with the same rounding."""
    at = (values.size - 1) * qs
    low = np.floor(at).astype(np.intp)
    t = at - low
    a, b = values[low], values[np.minimum(low + 1, values.size - 1)]
    step = b - a
    return np.where(t >= 0.5, b - step * (1 - t), a + step * t)


def _count_below(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``np.searchsorted(t, x)`` for sorted ``t``; the result for NaN is arbitrary.

    On long columns a table over equal steps between ``t[0]`` and ``t[-1]`` tells how
    many thresholds lie in earlier cells; the few in the value's own cell are compared
    one by one. Both ``t`` and ``x`` go through the same non-decreasing function, so a
    threshold in an earlier cell is smaller than ``x`` whatever the rounding.
    """
    if len(t) < 16 or x.shape[0] < 2048:
        return np.searchsorted(t, x, side="left")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scale = _CELLS / (t[-1] - t[0])
        if not 0 < scale < np.inf:
            return np.searchsorted(t, x, side="left")
        cells = np.minimum((t - t[0]) * scale, _CELLS - 1).astype(np.intp)
        before = np.searchsorted(cells, np.arange(_CELLS + 1))
        most = int(np.diff(before).max())
        if most > _MAX_PER_CELL:  # crowded thresholds, such as those of heavy tails
            return np.searchsorted(t, x, side="left")
        # NaN compares false everywhere, so fmax sends it to the first cell.
        cell = np.minimum(np.fmax((x - t[0]) * scale, 0.0), _CELLS - 1).astype(np.intp)
    count = before.take(cell)
    padded = np.append(t, np.full(most, np.inf))
    for _ in range(most):
        count += padded.take(count) < x
    return count


def compute_bin_thresholds(
    X: np.ndarray, max_bins: int = 256, *, n_threads: int | None = None
) -> list[np.ndarray]:
    """Per-feature sorted candidate thresholds from quantiles of non-NaN values.

    Returns a list of float64 arrays (possibly empty for constant features).

    Each feature is independent, so the per-feature work (``np.unique`` /
    ``np.quantile``) is mapped across a thread pool
    (:func:`repleafgbm.utils.parallel.map_features`) and reassembled in feature
    order — bitwise-identical to the serial loop regardless of thread count.
    """
    n_rows, n_features = X.shape
    qs = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]  # interior quantiles

    def _thresholds_for(j: int) -> np.ndarray:
        col = X[:, j]
        valid = col[~np.isnan(col)]
        if valid.size == 0:
            return np.empty(0, dtype=np.float64)
        valid += 0.0  # -0.0 becomes 0.0; the sort leaves the two in no fixed order
        valid.sort()  # a copy: one sort serves the distinct values and the quantiles
        first = np.empty(valid.size, dtype=bool)
        first[0] = True
        np.not_equal(valid[1:], valid[:-1], out=first[1:])
        if np.count_nonzero(first) <= max_bins:
            # Midpoints between consecutive unique values are exact candidates.
            uniq = valid[first]
            return ((uniq[:-1] + uniq[1:]) / 2.0).astype(np.float64)
        return np.unique(_sorted_quantile(valid, qs)).astype(np.float64)

    return map_features(
        _thresholds_for, n_features,
        work_cells=n_rows * n_features, n_threads=n_threads,
    )


def bin_features(
    X: np.ndarray, thresholds: list[np.ndarray], *, n_threads: int | None = None
) -> np.ndarray:
    """Quantize features into bin indices (uint16) following the semantics above.

    Per-feature binning is mapped across a thread pool; each feature computes
    its own contiguous column (avoiding cross-thread false sharing) and the
    columns are assembled in order, so the result is bitwise-identical to the
    serial loop regardless of thread count.
    """
    return _bin_features(X, thresholds, n_threads, "C")


def _bin_features(
    X: np.ndarray, thresholds: list[np.ndarray], n_threads: int | None, order: str
) -> np.ndarray:
    """Assemble directly in the backend's layout without a second full matrix."""
    n_rows, n_features = X.shape

    def _bin_column(j: int) -> np.ndarray:
        t = thresholds[j]
        col = X[:, j]
        missing = np.isnan(col)
        # Bin b means x <= t[b]; x > t[-1] gets len(t).
        b = _count_below(t, col).astype(np.uint16)
        b[missing] = len(t) + 1
        return b

    columns = map_features(
        _bin_column, n_features,
        work_cells=n_rows * n_features, n_threads=n_threads,
    )
    binned = np.empty((n_rows, n_features), dtype=np.uint16, order=order)
    for j in range(n_features):
        binned[:, j] = columns[j]
    return binned


def missing_bin(thresholds_j: np.ndarray) -> int:
    """Bin index reserved for missing values of one feature."""
    return len(thresholds_j) + 1
