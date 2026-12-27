"""Rust implementation of the split-search kernels (optional extension).

Wraps the ``repleafgbm_native`` compiled module (see ``native/``), which
implements the same two-kernel contract as the NumPy backend with matching
tie-breaking semantics. Build it with:

    pip install ./native        # requires a Rust toolchain

The two backends agree to floating-point noise; cross-backend predictions
are validated in tests/test_rust_backend.py. Determinism (same seed, same
model) holds within a backend.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from repleafgbm.backends import numpy_backend as _nb
from repleafgbm.backends.base import BaseSplitBackend, SplitCandidate

if TYPE_CHECKING:
    from repleafgbm.core.splitter import Splitter


class RustSplitBackend(BaseSplitBackend):
    """Compiled split kernels behind the standard backend contract."""

    def __init__(self) -> None:
        try:
            import repleafgbm_native
        except ImportError as exc:
            raise ImportError(
                "The Rust backend requires the repleafgbm_native extension. "
                'Build it with: pip install ./native  (Rust toolchain needed), '
                'or use split_backend="numpy".'
            ) from exc
        self._native = repleafgbm_native
        # Cached feature-major (n_features, n_rows) view or copy.
        # Runtime-only handle — the backend is never serialized
        # (Booster.__getstate__ drops split_backend_).
        self._binned_fmajor: np.ndarray | None = None
        self._binned_fmajor_src: np.ndarray | None = None

    # Both the raw matrix and the joined matrix transpose to contiguous views.
    bin_order = "F"

    def bin_extra_columns(
        self, raw: np.ndarray, columns: np.ndarray, max_bins: int
    ) -> tuple[list[np.ndarray], np.ndarray]:
        native = getattr(self._native, "bin_extra_columns", None)
        # Each simultaneous f64 sort needs the space of four u16 columns.
        if (
            native is not None and columns.dtype == np.float64 and 1 <= max_bins <= 65535
            and columns.shape[1] >= 4 and columns.shape[0] == raw.shape[0] > 0
        ):
            qs = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
            n, p = raw.shape
            joined = np.empty((p + columns.shape[1], n), dtype=np.uint16)
            extra = native(columns, qs, joined[p:])
            if extra is not None:
                joined[:p] = raw.T
                return extra, joined.T
            del joined
        return super().bin_extra_columns(raw, columns, max_bins)

    def _linear_steps(
        self, codes, scores, groups, grad, hess, rows, inside, g_sum, h_sum, noise,
        l2, rate, steps, max_live, straight_share, n_groups,
    ) -> list[tuple[int, float, float]] | None:
        native = getattr(self._native, "linear_steps", None)
        if (
            native is None or type(self) is not RustSplitBackend
            or scores.shape[1] > min(np.getbufsize(), 65536)
            or grad.dtype != np.float64 or hess.dtype != np.float64
            or rows.dtype != np.int64 or rows.ndim != 1 or (rows < 0).any()
            or type(l2) not in (int, float, np.float64) or not l2 >= 0
            or type(rate) not in (int, float, np.float64)
            or not 0 < steps <= np.iinfo(np.intp).max
        ):
            return None
        return native(
            codes, scores, groups, np.ascontiguousarray(grad), np.ascontiguousarray(hess),
            np.ascontiguousarray(rows), inside, g_sum, h_sum, noise, l2, rate, steps,
            max_live, straight_share, n_groups,
        )

    def _grow_symmetric(
        self, splitter: Splitter, rows: np.ndarray, grad: np.ndarray, hess: np.ndarray,
        depth: int, strict: bool,
    ) -> tuple[list, list] | None:
        native = getattr(self._native, "grow_symmetric", None)
        # Larger reductions can be chunked by NumPy's iterator.
        buffer = np.getbufsize()
        if (
            native is None or type(self) is not RustSplitBackend
            or grad.dtype != np.float64 or hess.dtype != np.float64 or hess.ndim != 1
            or rows.dtype != np.int64 or splitter.n_bins_max > min(buffer, 65536)
            or type(splitter.l2) not in (int, float, np.float64)
            or np.result_type(np.float64, splitter.cat_smooth) != np.float64
            or not isinstance(depth, (int, np.integer))
            or not isinstance(splitter.max_cat_threshold, (int, np.integer))
        ):
            return None
        features = splitter.active_features
        # The loop skips histogram selection and remapping for a full list,
        # even if a caller passed all the columns in a different order.
        if splitter._all_features_active() and not np.array_equal(
            features, np.arange(len(features))
        ):
            return None
        subsets = splitter.is_categorical[features] & bool(splitter.level_cat_subsets)
        return native(
            self._feature_major(splitter.binned), grad, hess, np.ascontiguousarray(rows),
            np.ascontiguousarray(features), splitter.n_bins_per_feature[features], subsets,
            splitter.n_bins_max, splitter.min_samples_leaf, splitter.l2, splitter.cat_smooth,
            max(1, splitter.min_data_per_group), max(0, splitter.max_cat_threshold),
            strict, depth, buffer,
        )

    def find_best_level_split(
        self, hists: list[np.ndarray], n_bins_per_feature: np.ndarray,
        min_samples_leaf: int, l2: float, require_all: bool = True,
        categorical_mask: np.ndarray | None = None, cat_smooth: float = 10.0,
        min_data_per_group: int = 100, max_cat_threshold: int = 32,
    ) -> tuple[int, int | np.ndarray] | None:
        native = getattr(self._native, "level_gains", None)
        if (
            native is None or not hists or any(h.dtype != np.float64 for h in hists)
            or np.result_type(np.float64, l2) != np.float64
        ):
            return super().find_best_level_split(
                hists, n_bins_per_feature, min_samples_leaf, l2, require_all,
                categorical_mask=categorical_mask, cat_smooth=cat_smooth,
                min_data_per_group=min_data_per_group, max_cat_threshold=max_cat_threshold,
            )
        totals = np.array([_nb._node_totals(hist, l2) for hist in hists])
        numeric = n_bins_per_feature
        if categorical_mask is not None:
            numeric = np.where(categorical_mask, 0, numeric)
        summed = native(hists, numeric, totals, min_samples_leaf, l2, require_all)
        return _nb._choose_level_split(
            summed, hists, n_bins_per_feature, totals, min_samples_leaf, l2, require_all,
            categorical_mask, cat_smooth, min_data_per_group, max_cat_threshold,
            getattr(self._native, "level_set_gains", None),
        )

    def build_histograms(
        self,
        binned: np.ndarray,
        rows: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        n_bins_max: int,
    ) -> np.ndarray:
        return self._native.build_histograms(
            self._feature_major(binned),
            np.ascontiguousarray(rows, dtype=np.int64),
            np.ascontiguousarray(grad, dtype=np.float64),
            np.ascontiguousarray(hess, dtype=np.float64),
            int(n_bins_max),
        )

    def _feature_major(self, binned: np.ndarray) -> np.ndarray:
        """Cached feature-major ``(n_features, n_rows)`` view or copy of ``binned``.

        The native kernel parallelizes over features and reads each feature's
        bins as a contiguous slice; a row-major matrix would force a strided
        per-feature gather that is memory-bound and barely scales (~1.3x). The
        transpose is a view for column-major bins. Otherwise a single copy
        per matrix is reused across every node and class. Values are
        unchanged, so NumPy/Rust histograms stay bitwise-identical.

        Invalidated by object identity; the cache also *holds* a reference to the
        source so its identity cannot be recycled by the GC while cached (a fresh
        ``binned`` is a distinct object → recompute). This keeps it correct even
        if a backend instance were ever reused across fits.
        """
        if self._binned_fmajor_src is not binned:
            self._binned_fmajor = np.ascontiguousarray(
                np.asarray(binned, dtype=np.uint16).T
            )
            self._binned_fmajor_src = binned
        return self._binned_fmajor

    def release(self) -> None:
        self._binned_fmajor = self._binned_fmajor_src = None

    def find_best_split(
        self,
        hist: np.ndarray,
        n_bins_per_feature: np.ndarray,
        min_samples_leaf: int,
        l2: float,
        categorical_mask: np.ndarray | None = None,
        cat_smooth: float = 10.0,
        min_data_per_group: int = 100,
        max_cat_threshold: int = 32,
    ) -> SplitCandidate | None:
        if categorical_mask is None:
            categorical_mask = np.zeros(hist.shape[0], dtype=bool)
        result = self._native.find_best_split(
            np.ascontiguousarray(hist, dtype=np.float64),
            np.ascontiguousarray(n_bins_per_feature, dtype=np.int64),
            int(min_samples_leaf),
            float(l2),
            np.ascontiguousarray(categorical_mask, dtype=bool),
            float(cat_smooth),
            int(min_data_per_group),
            int(max_cat_threshold),
        )
        if result is None:
            return None
        feature, bin_, gain, n_left, n_right, cats = result
        return SplitCandidate(
            feature=int(feature),
            bin=int(bin_),
            gain=float(gain),
            n_left=int(n_left),
            n_right=int(n_right),
            left_categories=None if cats is None else np.asarray(cats, dtype=np.int64),
        )

    def partition_rows(
        self,
        binned: np.ndarray,
        rows: np.ndarray,
        split: SplitCandidate,
        missing_bin: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Route rows with the fused native kernel; NumPy default otherwise.

        Falls back to the bitwise-identical NumPy reference only when an older
        ``repleafgbm_native`` build predates the kernel. Inputs are normalized
        exactly as in :meth:`build_histograms` (feature-major bins, contiguous
        int64 rows), and the native kernel preserves row order so the children
        are identical to the NumPy path. The kernel beats NumPy at every node
        size (3-5x numeric, 10-15x categorical; see
        benchmarks/partition_microbench.py), so there is no min-rows gate.
        """
        native = getattr(self._native, "partition_rows", None)
        if native is None:
            return super().partition_rows(binned, rows, split, missing_bin)
        left_categories = (
            None
            if split.left_categories is None
            else np.ascontiguousarray(split.left_categories, dtype=np.int64)
        )
        return native(
            self._feature_major(binned),
            np.ascontiguousarray(rows, dtype=np.int64),
            int(split.feature),
            int(split.bin),
            left_categories,
            int(missing_bin),
        )
