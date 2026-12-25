"""RepLeafSurvival: sklearn-style estimator for right-censored times."""

from __future__ import annotations

from typing import Any

import numpy as np

from repleafgbm.core.survival import (
    baseline_hazard,
    checked_time,
    concordance_index,
    encode_survival_target,
)
from repleafgbm.data import RepLeafDataset
from repleafgbm.sklearn import BaseRepLeafModel


def _encode(y: Any) -> np.ndarray:
    """One signed time per row from any accepted form of the target.

    Forms in which event flags and times could be swapped without an error are refused.
    """
    if hasattr(y, "columns"):  # a DataFrame
        names = list(y.columns)
        columns = {name: np.asarray(y[name]) for name in names}
    elif getattr(getattr(y, "dtype", None), "names", None):  # a structured array
        columns = {name: y[name] for name in y.dtype.names}
    else:
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError(
                "it is not clear which column of y is the time and which the event; pass a "
                "DataFrame or a structured array with one bool and one numeric column, or "
                "one signed time per row (minus for censored rows)"
            )
        if y.dtype == bool or np.isin(y, (-1, 0, 1)).all():
            raise ValueError("y looks like event flags; it must hold times")
        return y.astype(np.float64)
    flags = [k for k, v in columns.items() if v.dtype == bool]
    times = [k for k, v in columns.items() if np.issubdtype(v.dtype, np.number)]
    if len(columns) != 2 or len(flags) != 1 or len(times) != 1:
        raise ValueError("y must have exactly two columns: a bool one (event) and the time")
    return encode_survival_target(columns[flags[0]], columns[times[0]])


class RepLeafSurvival(BaseRepLeafModel):
    """Gradient boosting for times that may be right-censored (Cox's model).

    The model learns ``F(x)``, the log of a row's hazard relative to a common baseline, by
    Cox's partial likelihood with Efron's treatment of ties. After training, the baseline is
    estimated from the training rows (Breslow's method), which gives survival curves.

    The target ``y`` says for every row when it was last seen and whether the event happened
    then. It may be

    - a structured array or a DataFrame with one bool column (True = event) and one numeric
      column (time), as in scikit-survival; or
    - one signed number per row: the time of an event, minus the time of a censored row, as
      in XGBoost and CatBoost. Use this form inside a :class:`~repleafgbm.RepLeafDataset`.

    Times must be positive. Rows censored at the time of an event were still at risk then.

    ``eval_metric`` is "cox_deviance" by default. "concordance" is available too, but it sees
    only the order of the rows and is noisy when there are few events. See
    :class:`~repleafgbm.sklearn.BaseRepLeafModel` for all hyperparameters.

    Attributes:
        event_times_: Distinct times at which training rows had the event.

    Example:
        >>> model = RepLeafSurvival(n_estimators=100, leaf_model="constant")
        >>> model.fit(X_train, y_train)
        >>> risk = model.predict(X_test)  # higher = earlier event
        >>> curves = model.predict_survival_function(X_test, times=[365, 730])
    """

    _objective_name = "cox"
    _eval_metric_name = "cox_deviance"
    _multi_output = False
    _censored = True

    def _build_dataset(self, X: Any, y: Any | None) -> RepLeafDataset:
        return super()._build_dataset(X, None if y is None else _encode(y))

    def _eval_tuple_to_dataset(self, item: tuple) -> RepLeafDataset:
        if isinstance(item, tuple) and len(item) == 2:
            item = (item[0], _encode(item[1]))
        return super()._eval_tuple_to_dataset(item)

    def _prepare_target(self, dataset: RepLeafDataset, is_train: bool) -> RepLeafDataset:
        dataset = super()._prepare_target(dataset, is_train)
        if dataset.y.ndim != 1:
            raise ValueError("the target of a RepLeafDataset must be one signed time per row")
        checked_time(dataset.y)
        if not (dataset.y > 0).any():
            raise ValueError("the target has no event; censored rows alone cannot be learned from")
        return dataset

    def _after_boosting(self, dataset: RepLeafDataset) -> None:
        """Estimate the baseline from the training rows, with the rounds that prediction uses."""
        raw, weight = self._predict_raw(dataset), dataset.sample_weight
        used = slice(None) if weight is None else weight > 0
        #: Scores are measured from the largest one, so that the baseline cannot underflow.
        self.score_shift_ = float(raw[used].max())
        self.event_times_, self.baseline_hazard_ = baseline_hazard(
            dataset.y, raw - self.score_shift_, weight
        )
        self.last_time_ = float(np.abs(dataset.y[used]).max())

    def predict(self, X: Any) -> np.ndarray:
        """Log relative hazard: the higher, the earlier the event is expected."""
        return self._predict_raw(X)

    def predict_cumulative_hazard_function(self, X: Any, times: Any | None = None) -> np.ndarray:
        """Cumulative hazard, one row per row of X and one column per time.

        ``times`` defaults to ``event_times_``. Columns for times after the end of the
        follow-up of the training rows are NaN, because nothing is known there.
        """
        raw = self._predict_raw(X)
        times = np.atleast_1d(np.asarray(self.event_times_ if times is None else times, float))
        if times.ndim != 1 or np.isnan(times).any():
            raise ValueError("times must be a list of numbers")
        with np.errstate(divide="ignore"):
            log_base = np.log(np.r_[0.0, self.baseline_hazard_])
        at = log_base[np.searchsorted(self.event_times_, times, side="right")]
        out = np.exp(np.minimum(at[None, :] + (raw - self.score_shift_)[:, None], 700.0))
        out[:, times > self.last_time_] = np.nan
        return out

    def predict_survival_function(self, X: Any, times: Any | None = None) -> np.ndarray:
        """Chance of no event up to each time; see :meth:`predict_cumulative_hazard_function`."""
        return np.exp(-self.predict_cumulative_hazard_function(X, times))

    def score(self, X: Any, y: Any, sample_weight: Any | None = None) -> float:
        """Harrell's concordance index of :meth:`predict`; 0.5 is no better than chance."""
        return concordance_index(_encode(y), self.predict(X), sample_weight)

    def _extra_config(self) -> dict:
        return {
            "event_times_": self.event_times_.tolist(),
            "baseline_hazard_": self.baseline_hazard_.tolist(),
            "score_shift_": self.score_shift_,
            "last_time_": self.last_time_,
        }

    def _restore_extra_config(self, config: dict) -> None:
        self.event_times_ = np.asarray(config["event_times_"], dtype=np.float64)
        self.baseline_hazard_ = np.asarray(config["baseline_hazard_"], dtype=np.float64)
        self.score_shift_, self.last_time_ = config["score_shift_"], config["last_time_"]
