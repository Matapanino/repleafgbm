"""RepLeafSurvival: sklearn-style estimator for right-censored times."""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np

from repleafgbm.core.linear_cox import LinearCox
from repleafgbm.core.metrics import BaseMetric
from repleafgbm.core.survival import (
    checked_time,
    concordance_index,
    encode_survival_target,
    log_baseline_hazard,
)
from repleafgbm.data import RepLeafDataset
from repleafgbm.encoders import LeafExpert
from repleafgbm.encoders.base import BaseEncoder
from repleafgbm.sklearn import BaseRepLeafModel
from repleafgbm.utils.validation import as_sample_weight

_FORMS = (
    "Pass a DataFrame or a structured array with one bool column (True = the event happened) "
    "and one numeric column (the time), or encode_survival_target(event, time) from "
    "repleafgbm.survival"
)
_FLAGS = (
    "Flags stored as numbers or text become bool by comparing them with the value that means "
    "the event happened, for example y['status'] == 'dead', or == 2 in many tables made with R; "
    "drop rows without a status first, because a comparison makes them False"
)
#: Times this close are the same: 0.1 in single precision is 0.10000000149.
_SAME = 1.0 + 1e-7


def _column(name: Any, values: Any) -> np.ndarray:
    """One column of the target as bool or float, or an error that says what is wrong with it."""
    values = np.asarray(values)
    if values.ndim == 0:
        raise ValueError(f"{name} must have one value per row. {_FORMS}")
    if not len(values):
        raise ValueError(f"{name} has no rows")
    if values.dtype.kind in "mM":
        raise ValueError(
            f"{name} holds dates or durations; convert it to a number first, "
            "for example (end - start).dt.days"
        )
    if values.dtype.kind in "OUT":  # pandas makes "O" of its nullable types and of text
        is_bool = [isinstance(v, (bool, np.bool_)) for v in values]
        if any(is_bool) and not all(is_bool):
            raise ValueError(f"{name} has missing values or mixes flags with other values")
        try:
            return values.astype(bool if any(is_bool) else np.float64)
        except (TypeError, ValueError):
            raise ValueError(f"{name} has missing or non-numeric values. {_FLAGS}") from None
    return values


def _signed(y: np.ndarray) -> np.ndarray:
    """A target that arrives as plain numbers, unless they cannot be signed times."""
    if y.dtype.kind == "u":
        raise ValueError(f"unsigned numbers cannot say which rows are censored. {_FORMS}")
    if y.dtype == bool or np.isin(y, (-1, 0, 1)).all():
        raise ValueError(f"the target holds event flags but no times. {_FORMS}")
    return y


def _encode(y: Any) -> np.ndarray:
    """One signed time per row from any accepted form of the target.

    Forms in which event flags and times could be swapped without an error are refused.
    """
    if hasattr(y, "columns"):  # a DataFrame
        names, frame = list(y.columns), True
    elif getattr(getattr(y, "dtype", None), "names", None):  # a structured array
        names, frame = list(y.dtype.names), False
    else:
        y = _column("the target", y)
        if y.ndim != 1:
            raise ValueError(f"it is not clear which column is the time. {_FORMS}")
        return _signed(y).astype(np.float64)
    columns = {name: _column(f"column {name!r} of the target", y[name]) for name in names}
    flags = [k for k, v in columns.items() if v.dtype == bool]
    times = [k for k, v in columns.items() if np.issubdtype(v.dtype, np.number)]
    if len(names) != 2 or len(flags) != 1 or len(times) != 1:
        found = ", ".join(f"{k!r} ({v.dtype})" for k, v in columns.items())
        raise ValueError(f"the target has the columns {found}. {_FORMS}. {_FLAGS}")
    flag = str(flags[0]).lower()
    # scikit-survival calls the flag of an event "cens" or "censor" in some of its tables.
    if "censored" in flag or frame and re.search("censor|(^|[^a-z])cens", flag):
        raise ValueError(
            f"it is not clear whether True in {flags[0]!r} means censored or not censored; "
            "pass a column named 'event' that is True where the event happened"
        )
    return encode_survival_target(columns[flags[0]], columns[times[0]])


class RepLeafSurvival(BaseRepLeafModel):
    """Gradient boosting for times that may be right-censored (Cox's model).

    The model learns ``F(x)``, the log of a row's hazard relative to a common baseline, by
    Cox's partial likelihood with Efron's treatment of ties. After training, the baseline is
    estimated from the training rows (Breslow's estimate, with ties
    treated as in the loss), which gives survival curves.

    The target ``y`` says for every row when it was last seen and whether the event happened
    then. It may be

    - a structured array or a DataFrame with one bool column (True = event) and one numeric
      column (time), as in scikit-survival; or
    - one signed number per row: the time of an event, minus the time of a censored row, as
      in XGBoost and CatBoost. ``encode_survival_target(event, time)`` in this module makes
      it. Use this form inside a :class:`~repleafgbm.RepLeafDataset`.

    Times must be positive. Rows censored at the time of an event were still at risk then.

    With ``linear_start`` (the default) boosting starts from the scores of a linear Cox model
    with a ridge penalty, and the trees learn what it misses. The model sees numbers
    standardized and cut at 5 standard deviations, and the 50 most frequent levels of a
    category; five-fold cross-fitting chooses its penalty and gives the training rows scores
    of models that did not see them. If early stopping finds that trees do not help,
    ``best_iteration_`` is 0; ``evals_result_`` begins after the first tree. Without an
    ``eval_set`` all trees are kept; with few events ``n_estimators=0``, the linear model
    alone, is often as good. See ``docs/survival.md`` for what the linear part needs.

    ``eval_metric`` is "cox_deviance" by default. "concordance" is available too, but it sees
    only the order of the rows and is noisy when there are few events. A function of your own
    receives the signed times and the scores, but no weights, and is minimized unless it is
    wrapped by ``make_metric(f, minimize=False)``. See
    :class:`~repleafgbm.sklearn.BaseRepLeafModel` for all hyperparameters.

    Attributes:
        event_times_: Distinct times at which training rows had the event.
        log_baseline_cumulative_hazard_: Log cumulative hazard of a row with score 0 at
            those times.
        last_time_: End of the follow-up of the training rows.
        linear_start_: The linear model boosting started from, or None. Feature importances
            do not include it: a column whose whole effect is straight may have none.

    Example:
        >>> y_train = pd.DataFrame({"event": status == "dead", "time": days})
        >>> model = RepLeafSurvival(n_estimators=1000, early_stopping_rounds=50, refit_factor=1.0)
        >>> model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
        >>> risk = model.predict(X_test)  # higher = earlier event
        >>> curves = model.predict_survival_function(X_test, times=[365, 730])
    """

    _objective_name = "cox"
    _eval_metric_name = "cox_deviance"
    _multi_output = False
    _censored = True

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.05,
        num_leaves: int = 8,
        max_depth: int = -1,
        grow_policy: str = "leafwise",
        min_samples_leaf: int = 10,
        leaf_model: str = "constant",
        leaf_gate_margin: float = 0.01,
        leaf_gate: str = "loo",
        leaf_fit_precision: str = "float64",
        encoder: str | BaseEncoder | None = "identity",
        encoder_params: dict | None = None,
        freeze_encoder: bool = True,
        max_leaf_emb_dim: int = 64,
        leaf_reduction: str = "random_projection",
        l2_leaf: float = 1.0,
        max_bins: int = 256,
        cat_smooth: float = 10.0,
        min_data_per_group: int = 20,
        max_cat_threshold: int = 32,
        subsample: float = 0.8,
        subsample_freq: int = 1,
        colsample_bytree: float = 0.8,
        split_backend: str = "auto",
        early_stopping_rounds: int | None = None,
        eval_metric: str | BaseMetric | Any | None = None,
        verbose: int = 0,
        random_state: int | None = 42,
        device: str = "cpu",
        leaf_experts: list[dict | LeafExpert] | None = None,
        leaf_only_features: list[str | int] | None = None,
        refit_factor: float | None = None,
        linear_start: bool = True,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=max_depth,
            grow_policy=grow_policy,
            min_samples_leaf=min_samples_leaf,
            leaf_model=leaf_model,
            leaf_gate_margin=leaf_gate_margin,
            leaf_gate=leaf_gate,
            leaf_fit_precision=leaf_fit_precision,
            encoder=encoder,
            encoder_params=encoder_params,
            freeze_encoder=freeze_encoder,
            max_leaf_emb_dim=max_leaf_emb_dim,
            leaf_reduction=leaf_reduction,
            l2_leaf=l2_leaf,
            max_bins=max_bins,
            cat_smooth=cat_smooth,
            min_data_per_group=min_data_per_group,
            max_cat_threshold=max_cat_threshold,
            subsample=subsample,
            subsample_freq=subsample_freq,
            colsample_bytree=colsample_bytree,
            split_backend=split_backend,
            early_stopping_rounds=early_stopping_rounds,
            eval_metric=eval_metric,
            verbose=verbose,
            random_state=random_state,
            device=device,
            leaf_experts=leaf_experts,
            leaf_only_features=leaf_only_features,
            refit_factor=refit_factor,
        )
        self.linear_start = linear_start

    def fit(
        self,
        X: Any,
        y: Any | None = None,
        *,
        sample_weight: Any | None = None,
        eval_set: list[RepLeafDataset | tuple] | None = None,
    ) -> RepLeafSurvival:
        """Fit on (X, y) or on a RepLeafDataset; the class describes the forms of ``y``.

        ``sample_weight`` can be given by name only, so that ``fit(X, time, event)`` is an
        error: time and event belong together in ``y``.
        """
        if self.leaf_model != "constant":
            raise ValueError(
                f"RepLeafSurvival has constant leaves only, got leaf_model={self.leaf_model!r}; "
                "straight effects are the task of linear_start"
            )
        before = dict(vars(self))
        try:
            return super().fit(X, y, sample_weight=sample_weight, eval_set=eval_set)
        except BaseException:  # also Ctrl-C: new trees must not meet the baseline of an old fit
            vars(self).clear()
            vars(self).update(before)
            raise

    def _build_dataset(self, X: Any, y: Any | None) -> RepLeafDataset:
        flags = hasattr(y, "columns") or getattr(getattr(y, "dtype", None), "names", None)
        if isinstance(X, RepLeafDataset):
            self._check_signed(X)
        dataset = super()._build_dataset(X, None if y is None else _encode(y))
        if not flags and dataset.y is not None and (dataset.y > 0).all():
            warnings.warn(
                "no row of the target is censored (negative). If some rows are, the model "
                "takes them for events. Weights of 0 leave rows out, they do not censor them. "
                f"{_FORMS}",
                UserWarning,
                stacklevel=4,
            )
        return dataset

    def _eval_dataset(self, item: RepLeafDataset | tuple, i: int) -> RepLeafDataset:
        if isinstance(item, RepLeafDataset):
            self._check_signed(item)
        return super()._eval_dataset(item, i)

    @staticmethod
    def _check_signed(dataset: RepLeafDataset) -> None:
        y = dataset.y
        if y is None:
            return  # refused later, with the message all estimators share
        if y.ndim != 1 or not np.issubdtype(y.dtype, np.number):
            raise ValueError(
                "inside a RepLeafDataset the target is one signed number per row, got "
                f"{y.ndim} dimension(s) of dtype {y.dtype}; use "
                "encode_survival_target(event, time) from repleafgbm.survival"
            )
        _signed(y)

    def _eval_tuple_to_dataset(self, item: tuple) -> RepLeafDataset:
        if isinstance(item, tuple) and len(item) == 2:
            item = (item[0], _encode(item[1]))
        return super()._eval_tuple_to_dataset(item)

    def _prepare_target(self, dataset: RepLeafDataset, is_train: bool) -> RepLeafDataset:
        dataset = super()._prepare_target(dataset, is_train)
        checked_time(dataset.y)
        if not (dataset.y > 0).any():
            raise ValueError("the target has no event; censored rows alone cannot be learned from")
        return dataset

    def _fit_start(self, dataset: RepLeafDataset) -> np.ndarray | None:
        self.linear_start_ = None
        if not isinstance(self.linear_start, (bool, np.bool_)):
            raise ValueError(f"linear_start must be True or False, got {self.linear_start!r}")
        if not self.linear_start:
            return None
        self.linear_start_ = LinearCox()
        return self.linear_start_.fit(
            dataset._X_raw,
            dataset.metadata.categorical_indices,
            dataset.y,
            dataset.sample_weight,
            seed=self.random_state,
        )

    def _start_scores(self, dataset: RepLeafDataset) -> np.ndarray | None:
        return None if self.linear_start_ is None else self.linear_start_.predict(dataset._X_raw)

    def _after_boosting(self, dataset: RepLeafDataset) -> None:
        """Estimate the baseline from the training rows, with the rounds that prediction uses.

        The rows count with the scores the trees saw, whose linear part did not see the row.
        """
        weight = dataset.sample_weight
        used = slice(None) if weight is None else weight > 0
        #: Log cumulative hazard, at every one of ``event_times_``, of a row with score 0.
        self.event_times_, self.log_baseline_cumulative_hazard_ = log_baseline_hazard(
            dataset.y, self._training_scores(dataset), weight
        )
        self.last_time_ = float(np.abs(dataset.y[used]).max())

    def _training_scores(self, dataset: RepLeafDataset) -> np.ndarray:
        scores = self._predict_raw(dataset)
        if dataset.start is None:
            return scores
        return scores - self._start_scores(dataset) + dataset.start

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
        log_base = np.r_[-np.inf, self.log_baseline_cumulative_hazard_]
        at = log_base[np.searchsorted(self.event_times_, times * _SAME, side="right")]
        out = np.exp(np.minimum(at[None, :] + raw[:, None], 700.0))
        out[:, times > self.last_time_ * _SAME] = np.nan
        return out

    def predict_survival_function(self, X: Any, times: Any | None = None) -> np.ndarray:
        """Chance of no event up to each time; see :meth:`predict_cumulative_hazard_function`."""
        return np.exp(-self.predict_cumulative_hazard_function(X, times))

    def score(self, X: Any, y: Any, *, sample_weight: Any | None = None) -> float:
        """Harrell's concordance index of :meth:`predict`; 0.5 is no better than chance."""
        if sample_weight is not None:
            sample_weight = as_sample_weight(sample_weight, n_rows=len(y))
        return concordance_index(_encode(y), self.predict(X), sample_weight)

    def summary(self, top_features: int = 10) -> str:
        """Description of the fitted model; its importances are those of the trees only."""
        text = super().summary(top_features)
        line = self.linear_start_
        if line is None or line.penalty_ is None:
            return text
        strongest = sorted(zip(line.columns_, line.coef_), key=lambda c: -abs(c[1]))
        names = [self.metadata_.feature_names[spec["feature"]] for spec, _ in strongest]
        return (
            f"{text}\nlinear start: {len(names)} columns, penalty {line.penalty_:.3g}, strongest "
            f"{', '.join(list(dict.fromkeys(names))[:top_features])} (not part of the gains above)"
        )

    def _extra_config(self) -> dict:
        return {
            "event_times_": self.event_times_.tolist(),
            "log_baseline_cumulative_hazard_": self.log_baseline_cumulative_hazard_.tolist(),
            "last_time_": self.last_time_,
            "linear_start_": None if self.linear_start_ is None else self.linear_start_.to_dict(),
        }

    def _restore_extra_config(self, config: dict) -> None:
        self.event_times_ = np.asarray(config["event_times_"], dtype=np.float64)
        self.log_baseline_cumulative_hazard_ = np.asarray(
            config["log_baseline_cumulative_hazard_"], dtype=np.float64
        )
        self.last_time_ = config["last_time_"]
        start = config["linear_start_"]
        self.linear_start_ = None if start is None else LinearCox.from_dict(start)
