"""NumPy implementation of histogram-based split search.

Both kernels are fully vectorized across features: histogram accumulation is
three ``bincount`` calls over a flattened (row, feature) index, and the split
scan is a cumulative-sum sweep over the whole (feature, bin) grid.
"""

from __future__ import annotations

import numpy as np

from repleafgbm.backends.base import BaseSplitBackend, SplitCandidate


class NumPySplitBackend(BaseSplitBackend):
    """Reference split-search kernels: vectorized, still readable."""

    def build_histograms(
        self,
        binned: np.ndarray,
        rows: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        n_bins_max: int,
    ) -> np.ndarray:
        sub = binned[rows].astype(np.int64)  # (n, F)
        n, n_features = sub.shape
        # Flatten to one index space: feature f occupies [f*B, (f+1)*B).
        sub += np.arange(n_features, dtype=np.int64) * n_bins_max
        flat = sub.ravel()  # row-major: row 0 all features, row 1, ...
        size = n_features * n_bins_max

        g_rep = np.repeat(grad[rows], n_features)
        h_rep = np.repeat(hess[rows], n_features)
        hist = np.empty((n_features, n_bins_max, 3), dtype=np.float64)
        hist[:, :, 0] = np.bincount(flat, weights=g_rep, minlength=size).reshape(
            n_features, n_bins_max
        )
        hist[:, :, 1] = np.bincount(flat, weights=h_rep, minlength=size).reshape(
            n_features, n_bins_max
        )
        hist[:, :, 2] = np.bincount(flat, minlength=size).reshape(n_features, n_bins_max)
        return hist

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
        gain, left_n, right_n, totals = _numeric_split_table(
            hist, n_bins_per_feature, min_samples_leaf, l2
        )
        n_bins_max = gain.shape[1]
        if categorical_mask is not None:
            # Categorical features get the subset scan below, not the
            # ordered-threshold scan.
            gain = np.where(categorical_mask[:, None], -np.inf, gain)

        best_flat = int(np.argmax(gain))  # deterministic tie-break: lowest index
        best_gain = float(gain.flat[best_flat])
        best: SplitCandidate | None = None
        if best_gain > 1e-12:
            f, c = divmod(best_flat, n_bins_max)
            best = SplitCandidate(
                feature=int(f),
                bin=int(c),
                gain=best_gain,
                n_left=int(left_n[f, c]),
                n_right=int(right_n[f, c]),
            )

        if categorical_mask is not None and categorical_mask.any():
            g_total, h_total, n_total, parent_score = totals
            for f in np.flatnonzero(categorical_mask):
                cand = self._best_categorical_split(
                    int(f), hist[f], int(n_bins_per_feature[f]),
                    g_total, h_total, n_total, parent_score,
                    min_samples_leaf, l2,
                    cat_smooth, min_data_per_group, max_cat_threshold,
                )
                if cand is not None and (best is None or cand.gain > best.gain):
                    best = cand
        return best

    def _best_categorical_split(
        self,
        feature: int,
        hist_f: np.ndarray,
        n_bins: int,
        g_total: float,
        h_total: float,
        n_total: float,
        parent_score: float,
        min_samples_leaf: int,
        l2: float,
        cat_smooth: float,
        min_data_per_group: int,
        max_cat_threshold: int,
    ) -> SplitCandidate | None:
        """Gradient-sorted subset scan for one categorical feature.

        Categories present in the node are sorted by their smoothed Newton
        direction ``sum_g / (sum_h + cat_smooth)``; the optimal binary
        partition is then a prefix of that order (the classic LightGBM
        trick), scanned from both ends so a small subset on *either* side
        fits under ``max_cat_threshold``. Missing values always join the
        left side. High-cardinality overfitting guards (LightGBM's default
        numbers, but ``min_data_per_group`` is stricter here; see
        docs/categorical_features.md):

        * ``min_data_per_group``: categories with fewer node rows are not
          eligible for the left subset (they implicitly go right),
        * ``max_cat_threshold``: at most this many categories on the left,
        * ``cat_smooth``: keeps rare categories' noisy gradients from
          grabbing the extreme sort positions.
        """
        g, h, n = hist_f[:n_bins, 0], hist_f[:n_bins, 1], hist_f[:n_bins, 2]
        miss_g, miss_h, miss_n = hist_f[n_bins]
        present = np.flatnonzero(n >= max(min_data_per_group, 1))
        if present.size < 2 or max_cat_threshold < 1:
            return None
        order = present[
            np.argsort(g[present] / (h[present] + cat_smooth), kind="stable")
        ]

        best: SplitCandidate | None = None
        for direction in (order, order[::-1]):
            limit = min(direction.size - 1, max_cat_threshold)
            left_g = np.cumsum(g[direction[:limit]]) + miss_g
            left_h = np.cumsum(h[direction[:limit]]) + miss_h
            left_n = np.cumsum(n[direction[:limit]]) + miss_n
            right_n = n_total - left_n
            valid = (left_n >= min_samples_leaf) & (right_n >= min_samples_leaf)
            with np.errstate(divide="ignore", invalid="ignore"):
                gain = (
                    _leaf_score(left_g, left_h, l2)
                    + _leaf_score(g_total - left_g, h_total - left_h, l2)
                    - parent_score
                )
            gain = np.where(valid & np.isfinite(gain), gain, -np.inf)
            c = int(np.argmax(gain))
            if not np.isfinite(gain[c]) or gain[c] <= 1e-12:
                continue
            if best is None or gain[c] > best.gain:
                best = SplitCandidate(
                    feature=feature,
                    bin=-1,
                    gain=float(gain[c]),
                    n_left=int(left_n[c]),
                    n_right=int(right_n[c]),
                    left_categories=np.sort(direction[: c + 1]).astype(np.int64),
                )
        return best


def _leaf_score(g, h, l2: float):
    """Newton objective reduction of a leaf: G^2 / (H + l2) (factor 1/2 dropped)."""
    return g * g / (h + l2)


def _node_totals(hist: np.ndarray, l2: float) -> tuple[float, float, float, float]:
    """Use NumPy's reduction order even when a native kernel scans the bins."""
    g, h, n = hist[:, :, 0], hist[:, :, 1], hist[:, :, 2]
    # Every feature's bins partition the same rows, so per-feature totals
    # all equal the node totals; read them off feature 0.
    g_total = float(g[0].sum())
    h_total = float(h[0].sum())
    n_total = float(n[0].sum())
    parent_score = _leaf_score(g_total, h_total, l2)
    return g_total, h_total, n_total, parent_score


def _numeric_split_table(
    hist: np.ndarray,
    n_bins_per_feature: np.ndarray,
    min_samples_leaf: int,
    l2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Per-(feature, bin) ordered-threshold gain table for one node.

    Returns ``(gain, left_n, right_n, (g_total, h_total, n_total, parent_score))``.
    ``gain`` is ``(n_features, n_bins_max)`` and already -inf at invalid candidates
    (bin past the feature's range, or a child below ``min_samples_leaf``); missing
    values (bin index ``n_bins_per_feature[f]``) always join the left child. This
    is the shared numeric scan behind :meth:`NumPySplitBackend.find_best_split`
    (which overlays the categorical subset scan and excludes categorical features)
    and the symmetric level scan :func:`find_best_level_split`.
    """
    g, h, n = hist[:, :, 0], hist[:, :, 1], hist[:, :, 2]
    n_features, n_bins_max = g.shape
    feat_idx = np.arange(n_features)

    g_total, h_total, n_total, parent_score = _node_totals(hist, l2)

    # Missing values (bin index n_bins_per_feature[f]) always go left.
    miss_g = g[feat_idx, n_bins_per_feature][:, None]
    miss_h = h[feat_idx, n_bins_per_feature][:, None]
    miss_n = n[feat_idx, n_bins_per_feature][:, None]

    # Candidate c sends non-missing bins <= c left. Cumsums up to
    # c < n_bins_per_feature[f] never include the missing bin, which sits
    # at a higher index; invalid candidates are masked below.
    left_g = np.cumsum(g, axis=1) + miss_g
    left_h = np.cumsum(h, axis=1) + miss_h
    left_n = np.cumsum(n, axis=1) + miss_n
    right_n = n_total - left_n

    valid = (
        (np.arange(n_bins_max)[None, :] <= (n_bins_per_feature - 2)[:, None])
        & (left_n >= min_samples_leaf)
        & (right_n >= min_samples_leaf)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = (
            _leaf_score(left_g, left_h, l2)
            + _leaf_score(g_total - left_g, h_total - left_h, l2)
            - parent_score
        )
    gain = np.where(valid & np.isfinite(gain), gain, -np.inf)
    return gain, left_n, right_n, (g_total, h_total, n_total, parent_score)


def find_best_split_multioutput(
    hist: np.ndarray,
    n_bins_per_feature: np.ndarray,
    min_samples_leaf: int,
    l2: float,
) -> SplitCandidate | None:
    """Best numerical split for a shared-routing multi-output node.

    ``hist`` is the stacked layout ``(n_features, n_bins_max, 3, n_outputs)``
    (the scalar 3-channel histogram built once per output). Routing is shared
    across outputs, so the split gain is the per-output Newton gain summed over
    outputs: ``sum_k G_k^2 / (H_k + l2)``. Missing values always go left,
    exactly as in the scalar :meth:`NumPySplitBackend.find_best_split`.

    Categorical subset splits are not produced here (multi-output trees route
    categoricals as ordered thresholds); this scan handles every feature as an
    ordered-threshold candidate.
    """
    g, h, n = hist[:, :, 0, :], hist[:, :, 1, :], hist[:, :, 2, 0]
    n_features, n_bins_max, n_outputs = g.shape
    feat_idx = np.arange(n_features)

    # Per-output totals (same across features); read off feature 0.
    g_total = g[0].sum(axis=0)  # (K,)
    h_total = h[0].sum(axis=0)  # (K,)
    n_total = float(n[0].sum())
    parent_score = float(_leaf_score(g_total, h_total, l2).sum())

    miss_g = g[feat_idx, n_bins_per_feature, :][:, None, :]  # (F, 1, K)
    miss_h = h[feat_idx, n_bins_per_feature, :][:, None, :]
    miss_n = n[feat_idx, n_bins_per_feature][:, None]  # (F, 1)

    left_g = np.cumsum(g, axis=1) + miss_g  # (F, B, K)
    left_h = np.cumsum(h, axis=1) + miss_h
    left_n = np.cumsum(n, axis=1) + miss_n  # (F, B)
    right_n = n_total - left_n

    valid = (
        (np.arange(n_bins_max)[None, :] <= (n_bins_per_feature - 2)[:, None])
        & (left_n >= min_samples_leaf)
        & (right_n >= min_samples_leaf)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = (
            _leaf_score(left_g, left_h, l2)
            + _leaf_score(g_total - left_g, h_total - left_h, l2)
        ).sum(axis=2) - parent_score  # (F, B)
    gain = np.where(valid & np.isfinite(gain), gain, -np.inf)

    best_flat = int(np.argmax(gain))  # deterministic tie-break: lowest index
    best_gain = float(gain.flat[best_flat])
    if best_gain <= 1e-12:
        return None
    f, c = divmod(best_flat, n_bins_max)
    return SplitCandidate(
        feature=int(f),
        bin=int(c),
        gain=best_gain,
        n_left=int(left_n[f, c]),
        n_right=int(right_n[f, c]),
    )


def find_best_level_split(
    hists: list[np.ndarray],
    n_bins_per_feature: np.ndarray,
    min_samples_leaf: int,
    l2: float,
    require_all: bool = True,
    categorical_mask: np.ndarray | None = None,
    cat_smooth: float = 10.0,
    min_data_per_group: int = 100,
    max_cat_threshold: int = 32,
) -> tuple[int, int | np.ndarray] | None:
    """Single ``(feature, cut)`` for one level of a symmetric (oblivious) tree.

    Every node at the level must split on the *same* rule, so the chosen
    ``(feature, cut)`` maximizes the **sum** of per-node Newton gains across all
    ``hists`` — gain is nonlinear (``G^2 / (H + l2)``), so histograms cannot be
    summed but gains can. A candidate counts only where it is valid
    (``min_samples_leaf`` satisfied) at *every* node: each node's ``gain`` is -inf
    at its invalid candidates, so summing propagates -inf to any candidate invalid
    anywhere, keeping the tree complete (all level nodes split on one rule, or none
    do). Returns the ``(feature, cut)`` of the max summed gain, or None if none has
    positive summed gain. Tie-break: lowest feature then lowest bin (row-major
    argmax), matching :meth:`NumPySplitBackend.find_best_split`.

    ``cut`` is a bin index: bins up to it go left. Features in ``categorical_mask``
    get a category set instead (:func:`_best_level_set`), and ``cut`` is then the
    sorted array of codes that go left. Without a mask the codes of a categorical
    feature are cut in order like any other bins.

    With ``require_all=False`` a node where the candidate is invalid adds zero
    instead: it will sit this level out (``grow_policy="oblivious"``).
    """
    summed: np.ndarray | None = None
    totals: list[tuple[float, float, float, float]] = []
    for hist in hists:
        gain, _, _, node_totals = _numeric_split_table(
            hist, n_bins_per_feature, min_samples_leaf, l2
        )
        if not require_all:
            gain = np.where(np.isneginf(gain), 0.0, gain)
        summed = gain.copy() if summed is None else summed + gain
        totals.append(node_totals)
    if summed is None:
        return None
    return _choose_level_split(
        summed, hists, n_bins_per_feature, totals, min_samples_leaf, l2, require_all,
        categorical_mask, cat_smooth, min_data_per_group, max_cat_threshold,
    )


def _choose_level_split(
    summed, hists, n_bins_per_feature, totals, min_samples_leaf, l2, require_all,
    categorical_mask, cat_smooth, min_data_per_group, max_cat_threshold, set_gains=None,
):
    """Numeric candidates win exact ties against category sets."""
    if categorical_mask is not None:
        summed[categorical_mask] = -np.inf
    best_flat = int(np.argmax(summed))
    best_gain = float(summed.flat[best_flat])
    best: tuple[int, int | np.ndarray] | None = None
    if best_gain > 1e-12:
        f, c = divmod(best_flat, summed.shape[1])
        best = int(f), int(c)
    if categorical_mask is not None:
        for f in np.flatnonzero(categorical_mask):
            found = _best_level_set(
                hists, int(f), int(n_bins_per_feature[f]), totals, min_samples_leaf, l2,
                cat_smooth, min_data_per_group, max_cat_threshold, require_all, set_gains,
            )
            if found is not None and (best is None or found[0] > best_gain):
                best_gain, best = found[0], (int(f), found[1])
    return best


def _best_level_set(
    hists: list[np.ndarray],
    feature: int,
    n_bins: int,
    totals: list[tuple[float, float, float, float]] | np.ndarray,
    min_samples_leaf: int,
    l2: float,
    cat_smooth: float,
    min_data_per_group: int,
    max_cat_threshold: int,
    require_all: bool = True,
    set_gains=None,
) -> tuple[float, np.ndarray] | None:
    """Best set of categories for a whole level: ``(summed gain, sorted codes)``.

    The level version of :meth:`NumPySplitBackend._best_categorical_split`, with the
    same limits and the same missing-left rule; for a level of one node both choose
    the same set. Categories are ordered (and counted against
    ``min_data_per_group``) by their statistics summed over the nodes, while each
    prefix of that order is scored by the sum of the nodes' own gains.
    """
    cells = np.stack([hist[feature, : n_bins + 1] for hist in hists])  # (nodes, bins, 3)
    pooled = cells[:, :n_bins].sum(axis=0)
    present = np.flatnonzero(pooled[:, 2] >= max(min_data_per_group, 1))
    limit = min(present.size - 1, max_cat_threshold)
    if limit < 1:
        return None
    ratio = pooled[present, 0] / (pooled[present, 1] + cat_smooth)
    order = present[np.argsort(ratio, kind="stable")]
    if set_gains is None:
        set_gains = _level_set_gains
    totals = np.asarray(totals)

    best: tuple[float, np.ndarray] | None = None
    for direction in (order, order[::-1]):
        gain = set_gains(cells, direction[:limit], totals, min_samples_leaf, l2, require_all)
        summed = gain.sum(axis=0)
        c = int(np.argmax(summed))
        if summed[c] > 1e-12 and (best is None or summed[c] > best[0]):
            best = float(summed[c]), np.sort(direction[: c + 1]).astype(np.int64)
    return best


def _level_set_gains(cells, codes, totals, min_samples_leaf, l2, require_all):
    """Per-node gains for each prefix of one category order."""
    g_total, h_total, n_total, parent_score = totals.T[:, :, None]  # (nodes, 1) each
    left = np.cumsum(cells[:, codes], axis=1) + cells[:, -1:]
    left_g, left_h, left_n = left[:, :, 0], left[:, :, 1], left[:, :, 2]
    valid = (left_n >= min_samples_leaf) & (n_total - left_n >= min_samples_leaf)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = (
            _leaf_score(left_g, left_h, l2)
            + _leaf_score(g_total - left_g, h_total - left_h, l2)
            - parent_score
        )
    # A strict level drops the prefix. Otherwise the node sits this level out.
    invalid = -np.inf if require_all else 0.0
    return np.where(valid & np.isfinite(gain), gain, invalid)


def split_at(
    hist: np.ndarray,
    feature: int,
    cut: int | np.ndarray,
    n_bins_per_feature: np.ndarray,
    l2: float,
) -> SplitCandidate:
    """SplitCandidate for a fixed ``(feature, cut)`` on one node.

    Symmetric growth applies the level's shared ``(feature, cut)`` to every node;
    this recovers that node's own child counts and gain (the latter stored for
    feature importance). Bins ``0..cut`` (or the codes in ``cut`` when it is a
    category set) plus the missing bin go left, matching the scans and the v0
    missing-left rule. Validity (``min_samples_leaf``) was already decided for the
    whole level by :func:`find_best_level_split`; the gain here is descriptive
    only (it may be <= 0 for an individual node), except that -inf marks a side
    without Hessian, which ``"oblivious"`` growth skips.
    """
    g, h, n = hist[:, :, 0], hist[:, :, 1], hist[:, :, 2]
    nb = int(n_bins_per_feature[feature])
    g_total = float(g[feature].sum())
    h_total = float(h[feature].sum())
    n_total = float(n[feature].sum())
    is_set = isinstance(cut, np.ndarray)
    left = cut if is_set else slice(cut + 1)
    left_g = float(g[feature, left].sum()) + float(g[feature, nb])
    left_h = float(h[feature, left].sum()) + float(h[feature, nb])
    left_n = float(n[feature, left].sum()) + float(n[feature, nb])
    right_h = h_total - left_h
    if min(left_h, right_h) + l2 > 0:
        gain = (
            _leaf_score(left_g, left_h, l2)
            + _leaf_score(g_total - left_g, right_h, l2)
            - _leaf_score(g_total, h_total, l2)
        )
    else:  # the scan calls this invalid too: no finite leaf value exists
        gain = -np.inf
    return SplitCandidate(
        feature=int(feature),
        bin=-1 if is_set else int(cut),
        gain=float(gain),
        n_left=int(left_n),
        n_right=int(n_total - left_n),
        left_categories=cut if is_set else None,
    )
