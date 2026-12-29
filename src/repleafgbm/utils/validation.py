"""Input validation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np


def as_2d_float_array(X: Any, name: str = "X") -> np.ndarray:
    """Convert array-like input to a 2D float64 ndarray with a clear error message."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one row")
    return arr


def as_1d_float_array(y: Any, n_rows: int | None = None, name: str = "y") -> np.ndarray:
    """Convert target input to a 1D float64 ndarray and optionally check its length."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    if n_rows is not None and arr.shape[0] != n_rows:
        raise ValueError(f"{name} has {arr.shape[0]} rows but X has {n_rows} rows")
    return arr


def as_sample_weight(
    sample_weight: Any, n_rows: int, name: str = "sample_weight"
) -> np.ndarray:
    """Convert per-sample weights to a 1D float64 ndarray and validate them.

    Weights must be one-dimensional, length ``n_rows``, finite, and
    non-negative (they scale the per-row gradient/Hessian during boosting).
    """
    arr = np.asarray(sample_weight, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}")
    if arr.shape[0] != n_rows:
        raise ValueError(
            f"{name} has {arr.shape[0]} rows but X has {n_rows} rows"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite (no NaN or inf)")
    if np.any(arr < 0):
        raise ValueError(f"{name} must be non-negative")
    if not arr.any():
        # All-zero weights carry no information and make the weighted init
        # score (Σwy / Σw) ill-defined; individual zero weights are fine.
        raise ValueError(f"{name} must not be all zero (no weight mass)")
    return arr


def as_target_array(y: Any, n_rows: int | None = None, name: str = "y") -> np.ndarray:
    """Convert target input to a 1D ndarray, keeping non-numeric labels intact.

    Numeric targets become float64; string/object class labels are preserved
    so the classifier can map them to {0, 1} itself. A 2-D numeric target with
    more than one column is preserved as a (n_rows, K) matrix for multi-output
    regression (vector leaves); a single-column 2-D target is flattened.
    """
    arr = np.asarray(y)
    multioutput = (
        arr.ndim == 2
        and arr.shape[1] > 1
        and (np.issubdtype(arr.dtype, np.number) or arr.dtype == bool)
    )
    if not multioutput:
        if arr.ndim == 2 and arr.shape[1] > 1:
            raise ValueError(
                f"{name} has {arr.shape[1]} columns, which NumPy reads as {arr.dtype}. Several "
                "targets must be plain numbers: encode text and dates, then try y.astype(float). "
                "For times that may be censored, pass encode_survival_target(event, time) from "
                "repleafgbm.survival"
            )
        arr = arr.ravel()
    if n_rows is not None and arr.shape[0] != n_rows:
        raise ValueError(f"{name} has {arr.shape[0]} rows but X has {n_rows} rows")
    if np.issubdtype(arr.dtype, np.number) or arr.dtype == bool:
        arr = arr.astype(np.float64)
    return arr
