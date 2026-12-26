"""LightGBM's own rule for one categorical feature, as a drop-in for the library's NumPy scan (experiments only).

The library asks for `min_data_per_group` rows in every single category. LightGBM asks for `cat_smooth` rows per category and
applies `min_data_per_group` to the categories added since the last cut it scored; features with at most 3 categories are split
one against the rest, without either guard. Source: FindBestThresholdCategoricalIntInner in feature_histogram.cpp, read 2026-12-24.
Not copied: LightGBM also drops the categories that make up the rarest 1% of the rows when it bins a column.
Kept from the library: missing values go left, and `min_samples_leaf` is the only limit on a leaf.
"""
from contextlib import contextmanager

import numpy as np

CAT_L2, ONEHOT = 10.0, 3  # max_cat_to_onehot is 4 bins, and one of them is LightGBM's bin for unknown values


def best_split(self, feature, hist_f, n_bins, g_total, h_total, n_total, parent_score, min_samples_leaf, l2, cat_smooth, min_data_per_group, max_cat_threshold):
    from repleafgbm.backends.numpy_backend import SplitCandidate, _leaf_score

    miss = hist_f[n_bins]
    count = hist_f[:n_bins, 2]
    ways = []  # (categories in order, their cumulative statistics, how many of them each candidate takes)
    if n_bins <= ONEHOT:
        here, extra = np.flatnonzero(count > 0), 0.0
        for c in here:
            ways.append((np.array([c]), [0]))
            if miss[2] > 0 and here.size > 2:  # missing values sit left, so the complement is another split
                ways.append((here[here != c], [here.size - 2]))
    else:
        used = np.flatnonzero(count >= max(cat_smooth, 1))
        order, extra = used[np.argsort(hist_f[used, 0] / (hist_f[used, 1] + cat_smooth), kind="stable")], CAT_L2
        for direction in (order, order[::-1]):
            left, group, take = float(miss[2]), 0.0, []
            for i, c in enumerate(count[direction[: min(max_cat_threshold, (used.size + 1) // 2)]].tolist()):
                left, group = left + c, group + c
                if left < min_samples_leaf:
                    continue
                if n_total - left < max(min_samples_leaf, min_data_per_group):
                    break
                if group >= min_data_per_group:
                    group = 0.0
                    take.append(i)
            ways.append((direction, take))
    best = None
    for cats, take in ways:
        if not take:
            continue
        lg, lh, ln = (np.cumsum(hist_f[cats[: take[-1] + 1]], axis=0)[take] + miss).T
        ok = (np.minimum(ln, n_total - ln) >= max(min_samples_leaf, 1)) & (np.minimum(lh, h_total - lh) + l2 + extra > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = np.where(ok, _leaf_score(lg, lh, l2 + extra) + _leaf_score(g_total - lg, h_total - lh, l2 + extra) - parent_score, -np.inf)
        k = int(np.argmax(gain))
        if gain[k] > 1e-12 and (best is None or gain[k] > best.gain):
            best = SplitCandidate(feature=feature, bin=-1, gain=float(gain[k]), n_left=int(ln[k]), n_right=int(n_total - ln[k]), left_categories=np.sort(cats[: take[k] + 1]).astype(np.int64))
    return best


@contextmanager
def lightgbm_rule():
    from repleafgbm.backends.numpy_backend import NumPySplitBackend

    old = NumPySplitBackend._best_categorical_split
    NumPySplitBackend._best_categorical_split = best_split
    try:
        yield
    finally:
        NumPySplitBackend._best_categorical_split = old


@contextmanager
def few_levels(kind):
    """The library's scan, but two categories are split like two bins of a number: `min_samples_leaf` is the only guard.

    ``column``: columns with two categories. ``node``: every node in which two categories are left. ``rest``: as ``node``, and with
    more categories the split "all that pass the guard against all that do not" is tried as well; it looks at no gradient.
    ``missing``: as ``node``, and missing values count as one of the two, so that "yes or nothing" can be split."""
    from repleafgbm.backends.numpy_backend import NumPySplitBackend, SplitCandidate, _leaf_score

    old = NumPySplitBackend._best_categorical_split

    def split(self, feature, hist_f, n_bins, g_total, h_total, n_total, parent_score, min_samples_leaf, l2, cat_smooth, min_data_per_group, max_cat_threshold):
        count = hist_f[:n_bins, 2]
        here = np.flatnonzero(count > 0)
        two = n_bins == 2 if kind == "column" else here.size == 2
        best = old(self, feature, hist_f, n_bins, g_total, h_total, n_total, parent_score, min_samples_leaf, l2, cat_smooth, 1 if two else min_data_per_group, max_cat_threshold)
        common = here[count[here] >= max(min_data_per_group, 1)]
        if kind == "missing" and here.size == 1:
            sides = [here[:0]]  # missing values alone against the only category
        elif kind == "rest" and not two and 0 < common.size < here.size:
            sides = [common, here[count[here] < max(min_data_per_group, 1)]]
        else:
            return best
        for left in sides:
            lg, lh, ln = hist_f[left].sum(axis=0) + hist_f[n_bins]
            if min(ln, n_total - ln) < max(min_samples_leaf, 1):
                continue
            gain = _leaf_score(lg, lh, l2) + _leaf_score(g_total - lg, h_total - lh, l2) - parent_score
            if gain > 1e-12 and (best is None or gain > best.gain):
                best = SplitCandidate(feature=feature, bin=-1, gain=float(gain), n_left=int(ln), n_right=int(n_total - ln), left_categories=left.astype(np.int64))
        return best

    NumPySplitBackend._best_categorical_split = split
    try:
        yield
    finally:
        NumPySplitBackend._best_categorical_split = old

