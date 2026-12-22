"""Pair columns: split candidates derived from two raw numerical features.

An axis-aligned tree needs many splits to follow a boundary such as
``x_i > x_j``. A pair column (difference, product, or ratio) turns it into one
threshold. Columns are deterministic functions of a single row of raw values,
so routing still never looks at an embedding and prediction can recompute them
exactly from the stored definitions.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: Operation codes in storage order; the index is the serialized value.
OPS = ("diff", "prod", "ratio")
_SYMBOL = {"diff": "-", "prod": "*", "ratio": "/"}
#: Denominators at most this large in magnitude give a missing value.
_MIN_DENOMINATOR = 1e-12


class SplitPairs:
    """An ordered set of pair-column definitions over a raw feature matrix."""

    def __init__(self, op: Sequence[str], left: Sequence[int], right: Sequence[int]) -> None:
        unknown = sorted(set(op) - set(OPS))
        if unknown:
            raise ValueError(f"unknown pair operations {unknown}; use one of {OPS}")
        self.op = list(op)
        self.left = np.asarray(left, dtype=np.int64)
        self.right = np.asarray(right, dtype=np.int64)
        if not (len(self.op) == self.left.shape[0] == self.right.shape[0]):
            raise ValueError("op, left and right must have the same length")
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
                else:
                    col = np.where(np.abs(b) > _MIN_DENOMINATOR, a / b, np.nan)
                out[:, k] = np.where(np.isfinite(col), col, np.nan)
        return out

    def take(self, index: Sequence[int]) -> SplitPairs:
        """The definitions at ``index``, in that order."""
        idx = np.asarray(index, dtype=np.int64)
        return SplitPairs([self.op[k] for k in idx], self.left[idx], self.right[idx])

    def names(self, feature_names: Sequence[str]) -> list[str]:
        return [
            f"{feature_names[i]} {_SYMBOL[op]} {feature_names[j]}"
            for op, i, j in zip(self.op, self.left, self.right)
        ]

    def to_dict(self) -> dict:
        return {"op": list(self.op), "left": self.left.tolist(), "right": self.right.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> SplitPairs:
        return cls(d["op"], d["left"], d["right"])
