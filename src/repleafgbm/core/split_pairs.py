"""Pair columns: split candidates derived from two raw numerical features.

An axis-aligned tree needs many splits to follow a boundary such as
``x_i > x_j``. A pair column (difference, product, ratio, or weighted sum)
turns it into one threshold. Columns are deterministic functions of a single row of raw values,
so routing still never looks at an embedding and prediction can recompute them
exactly from the stored definitions.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: Operation codes in storage order; the index is the serialized value.
OPS = ("diff", "prod", "ratio", "sum")
_SYMBOL = {"diff": "-", "prod": "*", "ratio": "/"}
#: Denominators at most this large in magnitude give a missing value.
_MIN_DENOMINATOR = 1e-12


class SplitPairs:
    """An ordered set of pair-column definitions over a raw feature matrix.

    ``weights`` (n_pairs, 2) scales the two features of a "sum"; the other
    operations ignore it. It defaults to ones.
    """

    def __init__(
        self,
        op: Sequence[str],
        left: Sequence[int],
        right: Sequence[int],
        weights: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> None:
        unknown = sorted(set(op) - set(OPS))
        if unknown:
            raise ValueError(f"unknown pair operations {unknown}; use one of {OPS}")
        self.op = list(op)
        self.left = np.asarray(left, dtype=np.int64)
        self.right = np.asarray(right, dtype=np.int64)
        n = len(self.op)
        if weights is None:
            weights = np.ones((n, 2))
        self.weights = np.asarray(weights, dtype=np.float64).reshape(-1, 2)
        if not (n == self.left.shape[0] == self.right.shape[0] == self.weights.shape[0]):
            raise ValueError("op, left, right and weights must have the same length")
        if (self.left < 0).any() or (self.right < 0).any():
            raise ValueError("pair feature indices must be >= 0")

    def __len__(self) -> int:
        return len(self.op)

    def compute(self, X_raw: np.ndarray) -> np.ndarray:
        """Pair values, shape ``(n_rows, len(self))``; NaN when undefined."""
        out = np.empty((X_raw.shape[0], len(self)), dtype=np.float64)
        with np.errstate(all="ignore"):
            for k, (op, i, j) in enumerate(zip(self.op, self.left, self.right)):
                a, b = X_raw[:, i], X_raw[:, j]
                if op == "diff":
                    col = a - b
                elif op == "prod":
                    col = a * b
                elif op == "sum":
                    col = self.weights[k, 0] * a + self.weights[k, 1] * b
                else:
                    col = np.where(np.abs(b) > _MIN_DENOMINATOR, a / b, np.nan)
                # Adding 0.0 turns -0.0 into 0.0: sorting leaves their order open.
                out[:, k] = np.where(np.isfinite(col), col, np.nan) + 0.0
        return out

    def take(self, index: Sequence[int]) -> SplitPairs:
        """The definitions at ``index``, in that order."""
        idx = np.asarray(index, dtype=np.int64)
        return SplitPairs(
            [self.op[k] for k in idx], self.left[idx], self.right[idx], self.weights[idx]
        )

    def names(self, feature_names: Sequence[str]) -> list[str]:
        return [
            f"{w[0]:.3g}*{feature_names[i]} + {w[1]:.3g}*{feature_names[j]}"
            if op == "sum"
            else f"{feature_names[i]} {_SYMBOL[op]} {feature_names[j]}"
            for op, i, j, w in zip(self.op, self.left, self.right, self.weights)
        ]

    def to_dict(self) -> dict:
        return {
            "op": list(self.op),
            "left": self.left.tolist(),
            "right": self.right.tolist(),
            "weights": self.weights.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> SplitPairs:
        return cls(d["op"], d["left"], d["right"], d["weights"])


class PairPool:
    """Random pair candidates offered to successive trees.

    Every :meth:`refresh` draws new pairs, except that the ``keep`` share with
    the largest decayed split gain survives. Half of the drawing probability is
    uniform over ``sources`` and half follows the gain each feature has earned.
    """

    #: Factor applied to a surviving pair's gain at every refresh.
    DECAY = 0.5

    def __init__(
        self,
        X_raw: np.ndarray,
        sources: Sequence[int],
        n_pairs: int,
        keep: float,
        rng: np.random.Generator,
    ) -> None:
        self.sources = np.asarray(sources, dtype=np.int64)
        self.n_keep = int(keep * n_pairs)
        self.rng = rng
        spread = np.array([_spread(X_raw[:, j]) for j in self.sources])
        #: Weighted sums act on features scaled to unit spread.
        self._scale = np.divide(1.0, spread, out=np.zeros_like(spread), where=spread > 0)
        self._importance = np.zeros(X_raw.shape[1])
        self._gain = np.zeros(n_pairs)
        self._pairs: SplitPairs | None = None

    def refresh(self) -> SplitPairs:
        """The candidates for the next tree."""
        n_pairs = self._gain.shape[0]
        keep = np.zeros(n_pairs, dtype=bool)
        if self._pairs is not None and self.n_keep:
            best = np.argsort(-self._gain, kind="stable")[: self.n_keep]
            keep[best] = self._gain[best] > 0
        fresh = self._draw(n_pairs)
        if keep.any():
            fresh = SplitPairs(
                [a if k else b for k, a, b in zip(keep, self._pairs.op, fresh.op)],
                np.where(keep, self._pairs.left, fresh.left),
                np.where(keep, self._pairs.right, fresh.right),
                np.where(keep[:, None], self._pairs.weights, fresh.weights),
            )
        self._gain = np.where(keep, self._gain * self.DECAY, 0.0)
        self._pairs = fresh
        return fresh

    def credit(self, pair_gain: np.ndarray, feature_gain: np.ndarray | None = None) -> None:
        """Record what the last tree gained from each pair and raw feature."""
        self._gain += pair_gain
        if feature_gain is not None:
            self._importance += feature_gain

    def _draw(self, m: int) -> SplitPairs:
        n = self.sources.shape[0]
        earned = self._importance[self.sources]
        p = np.full(n, 1.0 / n)
        if earned.sum() > 0:
            p = 0.5 * p + 0.5 * earned / earned.sum()
        # Exponential race: the two earliest arrivals are a weighted draw of two
        # distinct features, for all pairs at once.
        arrival = self.rng.exponential(size=(m, n)) / p
        first_two = np.argsort(arrival, axis=1, kind="stable")[:, :2]
        ops = [OPS[k] for k in self.rng.integers(len(OPS), size=m)]
        weights = self.rng.uniform(-1.0, 1.0, size=(m, 2)) * self._scale[first_two]
        return SplitPairs(
            ops, self.sources[first_two[:, 0]], self.sources[first_two[:, 1]], weights
        )


def _spread(col: np.ndarray) -> float:
    valid = col[np.isfinite(col)]
    with np.errstate(over="ignore", invalid="ignore"):
        spread = float(valid.std()) if valid.size else 0.0
    return spread if np.isfinite(spread) else 0.0
