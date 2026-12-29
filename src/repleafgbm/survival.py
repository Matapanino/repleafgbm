"""RepLeafSurvival: sklearn-style estimator for right-censored times."""

from __future__ import annotations

import copy
import os
import re
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import clone

from repleafgbm.core.booster import Booster, BoosterParams
from repleafgbm.core.linear_cox import LinearCox, deal, row_identity
from repleafgbm.core.metrics import BaseMetric
from repleafgbm.core.serialization import (
    FOLDS_FORMAT_VERSION,
    _dump_json,
    _load_json,
    _require_keys,
)
from repleafgbm.core.survival import (
    CoxDeviance,
    checked_time,
    concordance_index,
    encode_survival_target,
    log_baseline_hazard,
)
from repleafgbm.core.time_varying import (
    TimeBlocks,
    TimeVaryingBooster,
    TimeVaryingCox,
    TimeVaryingDeviance,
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
#: What follows from the columns and from constant leaves, so that all fold models agree on it.
_SHARED_BY_FOLDS = (
    "metadata_",
    "n_features_in_",
    "feature_names_in_",
    "routing_feature_names_",
    "encoder_",
    "leaf_embedding_input_dim_",
    "leaf_embedding_dim_",
    "leaf_reduction_",
    "linear_leaf_fraction_",
)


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


def _part(dataset: RepLeafDataset, weight: np.ndarray | None, rows: np.ndarray) -> RepLeafDataset:
    """The given rows of a dataset whose target has passed the checks as a whole."""
    part = copy.copy(dataset)
    part._X_raw, part._X_routing, part.y = dataset._X_raw[rows], None, dataset.y[rows]
    part.sample_weight = None if weight is None else weight[rows]
    part.clear_embedding_cache()
    part._target_checked = True
    return part


def _copies(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One number per row, which only copies of a row share.

    Equal rows are copies in a table with fine columns, but may be different people in one with
    coarse columns. There, rows with the same columns have different targets too.
    """
    _, columns = np.unique(row_identity(X, np.zeros(len(y))), return_inverse=True)
    _, first, same = np.unique(row_identity(X, y), return_index=True, return_inverse=True)
    columns, same = columns.ravel(), same.ravel()
    targets = np.bincount(columns[first])[columns]  # how many the rows with these columns have
    return np.where(targets == 1, same, len(first) + np.arange(len(y)))


class _OfOneModel:
    """An attribute that is set by fitting one model; a mean of fold models does not have it."""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, model: Any, owner: type) -> Any:
        if model is None:
            return self
        if model.fold_models_ is None:
            raise AttributeError(f"{owner.__name__!r} object has no attribute {self.name!r}")
        raise AttributeError(
            f"this is the mean of {len(model.fold_models_)} models; look at each of them, "
            f"for example fold_models_[0].{self.name}"
        )


class _OfOneScore(_OfOneModel):
    """An attribute that a model with ``time_varying`` does not have."""

    def __get__(self, model: Any, owner: type) -> Any:
        if model is not None and model._blocks_ is not None:
            raise AttributeError(
                "with time_varying the ratio of two hazards changes over time, so there is no "
                "baseline that predict() could be added to; "
                "use predict_cumulative_hazard_function"
            )
        return super().__get__(model, owner)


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

    With ``n_folds=4`` the rows are divided at random into 4 parts with about equal numbers of
    events. Four models are trained, each without another part, which tells it when to stop
    (``early_stopping_rounds`` is needed, ``eval_set`` is not). The prediction is the mean of
    their scores, each centred on the rows given to ``fit``; the baseline hazard takes every
    row with the score of the model that did not learn from it. Copies of a row, as in a
    bootstrap sample, stay together, unless other rows with the same columns have another target.

    With ``time_varying`` a row has two scores, and its hazard is that of the baseline times
    ``exp(F(x) + a(t) G(x))``, where ``a(t)`` rises from early to late events. Effects may then
    change over time and curves may cross; ``predict`` sums a curve up in one number. Training
    takes longer, and "cox_deviance" is the only metric.

    ``eval_metric`` is "cox_deviance" by default. "concordance" is available too, but it sees
    only the order of the rows and is noisy when there are few events. A function of your own
    receives the signed times and the scores, but no weights, and is minimized unless it is
    wrapped by ``make_metric(f, minimize=False)``. See
    :class:`~repleafgbm.sklearn.BaseRepLeafModel` for all hyperparameters. Those for linear
    leaves have no effect here, because leaves are constant: ``encoder``, ``encoder_params``,
    ``leaf_gate``, ``leaf_gate_margin``, ``leaf_reduction``, ``max_leaf_emb_dim`` and
    ``leaf_fit_precision``. ``leaf_only_features`` are seen by the linear start alone.

    Attributes:
        event_times_: Distinct times at which training rows had the event.
        log_baseline_cumulative_hazard_: Log cumulative hazard of a row with score 0 at
            those times. Not there with ``time_varying``.
        last_time_: End of the follow-up of the training rows.
        linear_start_: The linear model boosting started from, or None. Feature importances
            do not include it: a column whose whole effect is straight may have none.
        fold_models_: With ``n_folds``, the fitted models, else None. ``best_iteration_`` (rounded),
            ``best_score_`` and the importances are then means over them, ``evals_result_`` has
            an entry "fold_0", "fold_1", ... for each, and what only one model can have, such as
            ``booster_`` and ``linear_start_``, is found in them.

    Example:
        >>> y_train = pd.DataFrame({"event": status == "dead", "time": days})
        >>> model = RepLeafSurvival(n_estimators=1000, early_stopping_rounds=50, n_folds=4)
        >>> model.fit(X_train, y_train)
        >>> risk = model.predict(X_test)  # higher = earlier event
        >>> curves = model.predict_survival_function(X_test, times=[365, 730])
    """

    _objective_name = "cox"
    _eval_metric_name = "cox_deviance"
    _multi_output = False
    _censored = True

    fold_models_: list[RepLeafSurvival] | None = None
    booster_ = _OfOneModel()
    linear_start_ = _OfOneModel()
    phase_seconds_ = _OfOneModel()
    log_baseline_cumulative_hazard_ = _OfOneScore()
    #: Set by fitting with ``time_varying``: raw scores then have two columns.
    _blocks_: TimeBlocks | None = None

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
        n_folds: int | None = None,
        time_varying: bool = False,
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
        self.n_folds = n_folds
        self.time_varying = time_varying

    @classmethod
    def from_preset(cls, name: str, **params: Any) -> RepLeafSurvival:
        """Not available: the presets hold options that this model does not have."""
        raise NotImplementedError(
            "RepLeafSurvival has no presets: they were made for RepLeafRegressor and "
            "RepLeafClassifier and hold options that this model does not have"
        )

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
            for name in before:  # one model and a mean of fold models have different attributes
                if name.endswith("_"):
                    delattr(self, name)
            if self.n_folds is not None:
                return self._fit_folds(X, y, sample_weight, eval_set)
            return super().fit(X, y, sample_weight=sample_weight, eval_set=eval_set)
        except BaseException:  # also Ctrl-C: new trees must not meet the baseline of an old fit
            vars(self).clear()
            vars(self).update(before)
            raise

    def _fit_folds(
        self, X: Any, y: Any | None, sample_weight: Any | None, eval_set: list | None
    ) -> RepLeafSurvival:
        """Train one model per part of the rows, on the other parts, and keep them all."""
        n = self.n_folds
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
            raise ValueError(f"n_folds must be an integer of at least 2, or None, got {n!r}")
        if self.early_stopping_rounds is None:
            raise ValueError(
                "n_folds needs early_stopping_rounds, for example 50: the part that a model "
                "does not learn from tells it when to stop"
            )
        if eval_set:
            raise ValueError(
                "n_folds holds out rows by itself; add the rows of eval_set to X and y, "
                "or set n_folds=None"
            )
        if self.refit_factor is not None:
            raise ValueError(
                "with n_folds every row is learned from already; set refit_factor=None, "
                "or n_folds=None"
            )
        dataset = self._prepare_target(self._build_dataset(X, y), is_train=True)
        weight = self._resolve_sample_weight(dataset, sample_weight)
        used = np.arange(dataset.n_rows) if weight is None else np.flatnonzero(weight > 0)
        event = np.zeros(dataset.n_rows, dtype=bool)
        event[used] = dataset.y[used] > 0
        identity = -1 - np.arange(dataset.n_rows)
        identity[used] = _copies(dataset._X_raw[used], dataset.y[used])
        different = len(np.unique(identity[event]))
        if different < n:
            raise ValueError(
                f"each of the {n} parts needs an event, but only {different} different rows have "
                "one (copies count once, rows of weight 0 not at all); lower n_folds, or set "
                "n_folds=None, where early stopping needs an eval_set"
            )
        # Not the random numbers that the models draw from the same seed.
        seed = self.random_state
        rng = np.random.default_rng([seed, 4] if isinstance(seed, (int, np.integer)) else seed)
        fold = np.empty(dataset.n_rows, dtype=np.int64)
        for rows in (np.flatnonzero(event), np.flatnonzero(~event)):
            fold[rows] = deal(rows, identity[rows], n, rng)  # a copy must not stop its twin

        models, levels = [], []
        unseen = np.empty((dataset.n_rows, 2) if self.time_varying else dataset.n_rows)
        for k in range(n):
            model = clone(self).set_params(n_folds=None)
            held = _part(dataset, weight, fold == k)
            model.fit(_part(dataset, weight, fold != k), eval_set=[held])
            scores = model._predict_raw(dataset)
            level = np.average(scores, axis=0, weights=weight)
            unseen[fold == k] = scores[fold == k] - level
            models.append(model)
            levels.append(level)
        self._keep_folds(models, np.mean(levels, axis=0).tolist())
        self.evals_result_ = {f"fold_{k}": m.evals_result_["valid_0"] for k, m in enumerate(models)}
        if self.time_varying:
            self._blocks_ = TimeBlocks(dataset.y, weight)
        self._fit_baseline(dataset.y, unseen, weight)
        return self

    def _refit(self, all_rows: RepLeafDataset) -> None:
        all_rows._target_checked = True  # its two parts have been
        super()._refit(all_rows)

    def _keep_folds(self, models: list[RepLeafSurvival], level: float | list[float]) -> None:
        self.fold_models_ = models
        #: Mean score of the rows given to ``fit``, over all models; prediction takes it off.
        self._fold_level_ = level
        for name in _SHARED_BY_FOLDS:
            setattr(self, name, getattr(models[0], name))

    def _build_dataset(self, X: Any, y: Any | None) -> RepLeafDataset:
        flags = hasattr(y, "columns") or getattr(getattr(y, "dtype", None), "names", None)
        flags = flags or getattr(X, "_target_checked", False)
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
        if getattr(dataset, "_target_checked", False):
            return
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
        for name in ("linear_start", "time_varying"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be True or False, got {getattr(self, name)!r}")
        if self.time_varying:
            self._blocks_ = TimeBlocks(dataset.y, dataset.sample_weight)
        if not self.linear_start:
            return None
        self.linear_start_ = LinearCox()
        scores = self.linear_start_.fit(
            dataset._X_raw,
            dataset.metadata.categorical_indices,
            dataset.y,
            dataset.sample_weight,
            seed=self.random_state,
        )
        return self._with_second_score(scores)

    def _start_scores(self, dataset: RepLeafDataset) -> np.ndarray | None:
        if self.linear_start_ is None:
            return None
        return self._with_second_score(self.linear_start_.predict(dataset._X_raw))

    def _with_second_score(self, scores: np.ndarray) -> np.ndarray:
        """The linear effects do not change over time: their second score is 0."""
        if self._blocks_ is None:
            return scores
        return np.column_stack([scores, np.zeros(len(scores))])

    def _make_booster(self, params: BoosterParams) -> Booster:
        if self._blocks_ is None:
            return super()._make_booster(params)
        return TimeVaryingBooster(params, TimeVaryingCox(self._blocks_))

    def _resolve_eval_metric(self) -> BaseMetric:
        metric = super()._resolve_eval_metric()
        if self._blocks_ is None:
            return metric
        if type(metric) is not CoxDeviance:
            raise ValueError(
                "with time_varying a row has two scores, which only eval_metric='cox_deviance' "
                f"(the default) can read, got {metric.name!r}"
            )
        return TimeVaryingDeviance(self._blocks_)

    def _after_boosting(self, dataset: RepLeafDataset) -> None:
        """Estimate the baseline from the training rows, with the rounds that prediction uses.

        The rows count with the scores the trees saw, whose linear part did not see the row.
        """
        self._fit_baseline(dataset.y, self._training_scores(dataset), dataset.sample_weight)

    def _fit_baseline(self, y: np.ndarray, scores: np.ndarray, weight: np.ndarray | None) -> None:
        used = slice(None) if weight is None else weight > 0
        if self._blocks_ is not None:
            self.event_times_ = self._blocks_.fit_baseline(y, scores, weight)
        else:
            #: Log cumulative hazard, at every one of ``event_times_``, of a row with score 0.
            self.event_times_, self.log_baseline_cumulative_hazard_ = log_baseline_hazard(
                y, scores, weight
            )
        self.last_time_ = float(np.abs(y[used]).max())

    def _training_scores(self, dataset: RepLeafDataset) -> np.ndarray:
        scores = self._predict_raw(dataset)
        if dataset.start is None:
            return scores
        return scores - self._start_scores(dataset) + dataset.start

    def _check_is_fitted(self) -> None:
        if self.fold_models_ is None:
            super()._check_is_fitted()

    def _predict_raw(self, X: Any) -> np.ndarray:
        if self.fold_models_ is None:
            return super()._predict_raw(X)
        if self._is_dataframe(X):
            X = RepLeafDataset(X, metadata=self.metadata_)  # read once for all models
        return np.mean([m._predict_raw(X) for m in self.fold_models_], axis=0) - self._fold_level_

    def _mean_over_folds(self, name: str) -> float | None:
        values = [getattr(model, name) for model in self.fold_models_]
        return None if None in values else float(np.mean(values))

    @property
    def best_iteration_(self) -> int | None:
        """Best number of trees found by early stopping (None if unused/unfitted).

        0 is possible with ``linear_start``, if no tree improved on the linear model. With
        ``n_folds`` the rounded mean over ``fold_models_``, each of which uses its own number.
        """
        if self.fold_models_ is None:
            return super().best_iteration_
        mean = self._mean_over_folds("best_iteration_")
        return None if mean is None else round(mean)

    @property
    def best_score_(self) -> float | None:
        """Eval metric value at ``best_iteration_`` (None if unused/unfitted).

        With ``n_folds`` the mean over ``fold_models_``, each scored on the rows it did not
        learn from.
        """
        if self.fold_models_ is None:
            return super().best_score_
        return self._mean_over_folds("best_score_")

    def get_feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Importance of the routing features in the trees; with ``n_folds`` the mean of the models.

        See :meth:`~repleafgbm.sklearn.BaseRepLeafModel.get_feature_importance`.
        """
        if self.fold_models_ is None:
            return super().get_feature_importance(importance_type)
        return np.mean([m.get_feature_importance(importance_type) for m in self.fold_models_], 0)

    def predict(self, X: Any) -> np.ndarray:
        """Log relative hazard: the higher, the earlier the event is expected.

        With ``time_varying`` it is that of the row with a constant relative hazard whose survival
        curve has the same mean over up to 16 times, between which equal numbers of events lie. For
        a question about one time use :meth:`predict_survival_function`.
        """
        raw = self._predict_raw(X)
        return raw if self._blocks_ is None else self._blocks_.single_score(raw)

    def predict_cumulative_hazard_function(self, X: Any, times: Any | None = None) -> np.ndarray:
        """Cumulative hazard, one row per row of X and one column per time.

        ``times`` defaults to ``event_times_``. Columns for times after the end of the
        follow-up of the training rows are NaN, because nothing is known there.
        """
        raw = self._predict_raw(X)
        times = np.atleast_1d(np.asarray(self.event_times_ if times is None else times, float))
        if times.ndim != 1 or np.isnan(times).any():
            raise ValueError("times must be a list of numbers")
        upto = np.searchsorted(self.event_times_, times * _SAME, side="right")
        if self._blocks_ is not None:
            out = self._blocks_.cumulative_hazard(raw, upto)
        else:
            at = np.r_[-np.inf, self.log_baseline_cumulative_hazard_][upto]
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
        if self.fold_models_ is not None:
            n = len(self.fold_models_)
            texts = [f"mean of {n} models, each trained without another part of the rows"]
            for k, model in enumerate(self.fold_models_):
                texts.append(f"fold_models_[{k}]: {model.summary(top_features)}")
            return "\n\n".join(texts)
        text = super().summary(top_features)
        if self._blocks_ is not None:
            used = self.booster_.leaf_values_[: self.booster_.best_iteration_]
            second = sum(bool(v.bias[:, 1].any()) for v in used)
            text += f"\n{second} of the {len(used)} trees are for effects that change over time"
        line = self.linear_start_
        if line is None or line.penalty_ is None:
            return text
        strongest = sorted(zip(line.columns_, line.coef_), key=lambda c: -abs(c[1]))
        names = [self.metadata_.feature_names[spec["feature"]] for spec, _ in strongest]
        return (
            f"{text}\nlinear start: {len(names)} columns, penalty {line.penalty_:.3g}, strongest "
            f"{', '.join(list(dict.fromkeys(names))[:top_features])} (not part of the gains above)"
        )

    def save_model(self, path: str | Path) -> None:
        """Save the fitted model to a directory; fold models are saved to directories inside it."""
        if self.fold_models_ is None:
            return super().save_model(path)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written aside first, as in save_model_dir: a failure leaves the old model in place.
        with tempfile.TemporaryDirectory(prefix=".repleaf_save_", dir=path.parent) as aside:
            out = Path(aside) / "model"
            for k, model in enumerate(self.fold_models_):
                model.save_model(out / f"fold_{k}")
            config = self._serializable_config(self.get_params())
            config.update(self._extra_config())
            saved = {
                "format_version": FOLDS_FORMAT_VERSION,
                "model_class": type(self).__name__,
                "objective": self._objective_name,
                "config": config,
            }
            _dump_json(out / "model_config.json", saved)
            (out / "summary.txt").write_text(self.summary() + "\n")
            if path.exists():
                shutil.rmtree(path)
            os.replace(out, path)

    @classmethod
    def load_model(cls, path: str | Path) -> RepLeafSurvival:
        """Load a model saved with :meth:`save_model`."""
        path = Path(path)
        file = path / "model_config.json"
        saved = _load_json(file) if file.exists() else {}
        folded = saved.get("format_version") == FOLDS_FORMAT_VERSION
        if not folded and saved.get("model_class") != cls.__name__:
            return super().load_model(path)
        _require_keys(saved, ("config",), str(file))
        config = saved["config"]
        needed = ("n_fold_models", "fold_level") if folded else ("linear_start_",)
        _require_keys(config, (*needed, "event_times_", "last_time_"), str(file))
        # The fitted scores determine the baseline, even after set_params(time_varying=...).
        blocks = (
            isinstance(config["fold_level"], list)
            if folded else saved.get("objective") == TimeVaryingCox.name
        )
        baseline = "time_blocks_" if blocks else "log_baseline_cumulative_hazard_"
        _require_keys(config, (baseline,), str(file))
        if blocks:
            state = config[baseline] if isinstance(config[baseline], dict) else {}
            _require_keys(state, ("start", "value", "log_hazard"), f"{file} time_blocks_")
            starts, values, hazards = state["start"], state["value"], state["log_hazard"]
            times = config["event_times_"]
            error = f"{file} has inconsistent time_blocks_ lengths for event_times_"
            if not all(isinstance(v, list) for v in (starts, values, hazards, times)):
                raise ValueError(error)
            lengths = [len(h) if isinstance(h, list) else 0 for h in hazards]
            if not (
                len(starts) == len(values) == len(hazards) > 0
                and all(lengths)
                and sum(lengths) == len(times)
                and starts == [times[i] for i in np.cumsum([0, *lengths[:-1]])]
            ):
                raise ValueError(error)
        if not folded:
            return super().load_model(path)
        model = cls(**{k: config[k] for k in cls._get_param_names() if k in config})
        folds = [cls.load_model(path / f"fold_{k}") for k in range(config["n_fold_models"])]
        model._keep_folds(folds, config["fold_level"])
        model._restore_extra_config(config)
        return model

    def _serializable_config(self, config: dict) -> dict:
        config = super()._serializable_config(config)
        if config["n_folds"] is None:
            del config["n_folds"]
        if not config["time_varying"]:
            del config["time_varying"]
        return config

    def _extra_config(self) -> dict:
        config = {"event_times_": self.event_times_.tolist()}
        if self._blocks_ is None:
            log_hazard = self.log_baseline_cumulative_hazard_.tolist()
            config["log_baseline_cumulative_hazard_"] = log_hazard
        else:
            config["time_blocks_"] = self._blocks_.to_dict()
        config["last_time_"] = self.last_time_
        if self.fold_models_ is None:
            start = self.linear_start_
            return {**config, "linear_start_": None if start is None else start.to_dict()}
        return {**config, "n_fold_models": len(self.fold_models_), "fold_level": self._fold_level_}

    def _restore_extra_config(self, config: dict) -> None:
        self.event_times_ = np.asarray(config["event_times_"], dtype=np.float64)
        if "time_blocks_" in config:
            self._blocks_ = TimeBlocks.from_dict(config["time_blocks_"])
        else:
            self.log_baseline_cumulative_hazard_ = np.asarray(
                config["log_baseline_cumulative_hazard_"], dtype=np.float64
            )
        self.last_time_ = config["last_time_"]
        if self.fold_models_ is None:
            start = config["linear_start_"]
            self.linear_start_ = None if start is None else LinearCox.from_dict(start)
