"""Tree growth with pair columns as extra split candidates (``split_pairs``)."""

from __future__ import annotations

import dataclasses
import math
import warnings
from typing import TYPE_CHECKING

import numpy as np

from repleafgbm.core.split_pairs import PairPool, SplitPairs
from repleafgbm.core.tree import Tree, TreeGrower
from repleafgbm.utils.random import check_random_state

if TYPE_CHECKING:
    from repleafgbm.core.booster import BoosterParams
    from repleafgbm.data import RepLeafDataset

#: Upper bound on the pair columns of one tree, whatever the feature count.
MAX_PAIRS = 400


class PairTreeGrower:
    """Wraps a :class:`TreeGrower`: every tree sees the raw features plus a pool."""

    def __init__(self, grower: TreeGrower, pool: PairPool, X_raw: np.ndarray) -> None:
        self.grower = grower
        self.pool = pool
        self.X_raw = X_raw

    def grow(
        self,
        grad: np.ndarray,
        hess: np.ndarray,
        rows: np.ndarray | None = None,
        features: np.ndarray | None = None,
    ) -> tuple[Tree, list[np.ndarray]]:
        n_raw = self.X_raw.shape[1]
        pairs = self.pool.refresh()
        self.grower.splitter.set_extra_columns(pairs.compute(self.X_raw))
        # Pair columns often tie: x0 - x1 and x1 - x0 give the same partition.
        # With exact sums the tie is exact, so every backend picks the first.
        grad, hess = _on_exact_grid(grad), _on_exact_grid(hess)
        raw = np.arange(n_raw, dtype=np.int64) if features is None else features
        # Column sampling applies to raw features; the pool is random already.
        active = np.concatenate([raw, np.arange(n_raw, n_raw + len(pairs), dtype=np.int64)])
        tree, leaf_rows = self.grower.grow(grad, hess, rows, active)
        # Before the next pairs are computed: together they would be the peak of the fit.
        self.grower.splitter.drop_extra_columns()

        internal = tree.feature >= 0
        gain = np.bincount(
            tree.feature[internal], weights=tree.gain[internal], minlength=n_raw + len(pairs)
        )
        tree = _keep_used_pairs(tree, pairs, n_raw)
        feature_gain = np.zeros(n_raw)
        tree.add_importance(feature_gain, "gain")
        self.pool.credit(gain[n_raw:], feature_gain)
        return tree, leaf_rows


def _on_exact_grid(values: np.ndarray) -> np.ndarray:
    """Round to a power-of-two grid on which sums are exact in any order.

    The rounding is below 1e-15 of the summed magnitude, so it only matters
    where two sums would otherwise differ by rounding error alone.
    """
    bound = float(np.abs(values).sum())
    if not (0.0 < bound < np.inf):
        return values
    step = math.ldexp(1.0, math.frexp(bound)[1] - 51)
    return np.round(values / step) * step if step > 0 else values


def _keep_used_pairs(tree: Tree, pairs: SplitPairs, n_raw: int) -> Tree:
    """Attach to ``tree`` only the pairs it splits on, renumbered in order."""
    is_pair = tree.feature >= n_raw
    if not is_pair.any():
        return tree
    used, position = np.unique(tree.feature[is_pair] - n_raw, return_inverse=True)
    feature = tree.feature.copy()
    feature[is_pair] = n_raw + position
    return dataclasses.replace(tree, feature=feature, split_pairs=pairs.take(used))


def with_split_pairs(
    grower: TreeGrower, dataset: RepLeafDataset, params: BoosterParams
) -> TreeGrower | PairTreeGrower:
    """``grower`` itself, or its pair-column version when ``split_pairs`` > 0."""
    ratio, keep = params.split_pairs, params.split_pair_keep
    if not (math.isfinite(ratio) and ratio >= 0):
        raise ValueError(f"split_pairs must be a finite number >= 0, got {ratio}")
    if not 0.0 <= keep <= 1.0:
        raise ValueError(f"split_pair_keep must be in [0, 1], got {keep}")
    X_raw = dataset.get_raw_features()
    categorical = set(dataset.metadata.routing_categorical_indices)
    sources = [j for j in range(X_raw.shape[1]) if j not in categorical]
    if ratio == 0:
        return grower
    if len(sources) < 2:
        warnings.warn(
            "split_pairs has no effect: a pair needs at least two numerical features to "
            f"split on, and this table has {len(sources)}. Set split_pairs=0.",
            UserWarning,
            stacklevel=2,
        )
        return grower
    if params.split_backend == "cuda":
        # Its resident copy of the binned matrix assumes one matrix per fit.
        raise NotImplementedError("split_pairs is not supported by the CUDA split backend")
    seed = params.random_state
    if isinstance(seed, (int, np.integer)):
        # A stream of its own: for an integer seed, row and column sampling draw
        # the same values with and without pairs.
        rng = np.random.default_rng([int(seed), 1])
    else:
        rng = check_random_state(seed)
    n_pairs = min(math.ceil(ratio * len(sources)), MAX_PAIRS)
    return PairTreeGrower(grower, PairPool(X_raw, sources, n_pairs, keep, rng), X_raw)
