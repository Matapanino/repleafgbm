"""sklearn-compatible base estimator shared by regressor and classifier.

This module glues the three core components together (dataset, encoder,
booster) and exposes the familiar fit/predict/save_model/load_model surface.
All heavy lifting lives in :mod:`repleafgbm.core`.
"""

from __future__ import annotations

import copy
import inspect
import warnings
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import NotFittedError
from sklearn.utils import check_array, check_X_y
from sklearn.utils.validation import column_or_1d

from repleafgbm.core.booster import Booster, BoosterParams
from repleafgbm.core.leaf_models import BaseLeafModel, make_leaf_model
from repleafgbm.core.metrics import BaseMetric, check_metric_target, get_metric, make_metric
from repleafgbm.core.objectives import BaseObjective, get_objective
from repleafgbm.core.profiling import PhaseProfiler, profiler_from_env, timed
from repleafgbm.core.serialization import load_model_dir, save_model_dir
from repleafgbm.data import RepLeafDataset
from repleafgbm.data.metadata import resolve_leaf_only_features
from repleafgbm.encoders import (
    ExpertBundleEncoder,
    LeafExpert,
    RandomProjectionEncoder,
    TargetCorrelationEncoder,
    _RemovedEncoderError,
    make_encoder,
)
from repleafgbm.encoders.base import BaseEncoder
from repleafgbm.utils.validation import as_sample_weight

_Model = TypeVar("_Model", bound="BaseRepLeafModel")
_STRONG = dict(
    leaf_model="constant",
    grow_policy="oblivious",
    max_depth=6,
    num_leaves=64,
    min_samples_leaf=1,
    subsample=0.8,
    subsample_freq=1,
    level_cat_subsets=True,
    min_data_per_group=10,
    split_pairs=1.0,
)

# scikit-learn renamed ``force_all_finite`` -> ``ensure_all_finite`` in 1.6 and
# removed the old name in 1.8. Pick whichever the installed version accepts so
# the estimators work across the supported range (scikit-learn >= 1.2).
_FINITE_KW = (
    "ensure_all_finite"
    if "ensure_all_finite" in inspect.signature(check_array).parameters
    else "force_all_finite"
)


def _allow_nan_kwargs() -> dict:
    """Validation kwargs that permit NaN (it routes left) but reject inf."""
    return {_FINITE_KW: "allow-nan"}


def _json_columns(columns: Any) -> list[int | str] | None:
    """Column specs as JSON-native ints/strings (numpy integers are accepted on input)."""
    if columns is None:
        return None
    return [int(c) if isinstance(c, (int, np.integer)) else str(c) for c in columns]


class BaseRepLeafModel(BaseEstimator):
    """Shared implementation for RepLeafRegressor / RepLeafClassifier.

    Args:
        n_estimators: Number of boosting rounds (trees).
        learning_rate: Shrinkage applied to every tree's contribution.
        num_leaves: Maximum leaves per tree (leaf-wise growth).
        max_depth: Maximum tree depth; -1 means unlimited.
        grow_policy: Tree growth strategy. "leafwise" (default) grows
            best-gain-first (controlled by num_leaves, like LightGBM);
            "depthwise" grows level-order to max_depth (like XGBoost);
            "symmetric" grows CatBoost-style oblivious trees where every node at
            a level shares one split, giving up to 2**max_depth leaves and strong
            implicit regularization; "oblivious" (experimental) does the same,
            but a node that cannot take the split sits the level out instead of
            vetoing it. All but "leafwise" require max_depth >= 1. "symmetric"
            and "oblivious" are numeric/scalar-only in v0 (categorical features
            route as ordered thresholds, not subset splits, unless
            ``level_cat_subsets`` is on, and multi-output targets are
            unsupported).
        min_samples_leaf: Minimum rows per leaf for a split to be valid.
        leaf_model: "constant", "embedded_linear", "raw_linear", or "adaptive"
            ("select" was removed in 1.14.0; see docs/adr/0012-remove-leaf-select.md).
            Defaults to "embedded_linear"; on unknown real-world tabular data the
            OpenML benchmark (docs/roadmap.md, Phase 25) found "constant" the
            honest practical choice — embedded leaves help mainly on
            smooth/periodic structure. "adaptive" (experimental, opt-in) chooses
            constant vs embedded_linear *per leaf* via a weighted leave-one-out
            test (``leaf_gate_margin``), keeping the linear fit only where it
            generalizes and falling back to constant elsewhere. In multi-seed
            real-data benchmarks it tracked the better of the two within seed
            noise — a robust per-leaf hedge, not a statistically separated
            accuracy gain (it is per-leaf model *selection*, not jointly-trained
            leaf embeddings). The default is kept for backwards compatibility and
            may change only in a major release.
        leaf_gate_margin: For leaf_model="adaptive" only (inert otherwise). A
            leaf keeps its linear fit only if its weighted leave-one-out error
            beats the constant leaf's by this relative margin: 0.0 keeps any
            non-worse linear fit, larger values demand a larger held-out
            improvement. Must be >= 0. Default 0.01.
        leaf_gate: For leaf_model="adaptive" only. "loo" (default,
            leverage-corrected held-out error) or "insample" (drops the leverage
            correction — a deliberately weak baseline for diagnostics).
        leaf_fit_precision: "float64" (default) or "float32_gram". A perf knob for
            the linear leaf models on **wide embeddings** (emb_dim > 128, where
            "float32_gram" takes the BLAS leaf-fit path): it accumulates only the
            per-leaf Gram and gradient projection in float32 (~1.6-2x faster on
            those reductions, ~15% faster wide-emb fit; also covers multi-output
            vector leaves) while the solve stays float64. The "float64" default
            itself stays on the fast native kernel up to 256 dims. Inert for
            "constant" and for narrow embeddings (emb_dim <= 128). Trade-off:
            "float32_gram" is allclose-not-bitwise and not guaranteed
            reproducible across BLAS vendors/platforms; "float64" is the
            reproducible, NumPy<->Rust bitwise-parity default. Opt-in only.
        encoder: Encoder name ("identity", "plr") or a BaseEncoder instance.
            Ignored for leaf_model="constant"; for "raw_linear" a standardizing
            identity encoder is always used. Defaults to "identity"; when
            ``leaf_experts`` is supplied, that unchanged default is ignored in
            favor of the bundle.
        encoder_params: Keyword arguments for the encoder constructor when
            ``encoder`` is a name (e.g. {"n_bins": 16} for "plr").
        leaf_experts: Named frozen encoder blocks. Each dict/LeafExpert provides
            ``name``, ``encoder``, optional ``columns`` in the ordered numerical
            block, and optional ``encoder_params``. Mutually exclusive with a
            non-default ``encoder`` or top-level ``encoder_params``; the expert
            name "constant" is reserved.
        leaf_only_features: Numerical names or input-column indices excluded
            from tree routing and appended, in declared order, to the encoder's
            ordered numerical block. Values must be finite, and at least one
            input column must stay routable.
        freeze_encoder: Must be True in v0. Encoder parameters are fitted once
            before boosting and never updated during boosting.
        max_leaf_emb_dim: Upper bound on the embedding dimension used by leaf
            models when ``leaf_reduction`` is not "none". This is the resolved
            output width after reduction, not a hidden native-engine cap.
        leaf_reduction: How encoder outputs wider than ``max_leaf_emb_dim`` are
            reduced: "random_projection" (compatibility default),
            "target_correlation" (learned supervised projection using the
            initial Newton residual), or "none" (no cap). A warning names the
            resolved input/output dimensions only when reduction is applied.
            With "none", a 665-D PLR embedding can require a float64 batched
            Gram of about 449 MB per 127-leaf tree, about 4.3e10 accumulation
            MACs and 1.2e10 solve FLOPs at 96,289 rows; use it deliberately.
        l2_leaf: Ridge penalty for leaf models and the split gain denominator.
        max_bins: Histogram bins per feature for split search.
        cat_smooth / min_data_per_group / max_cat_threshold: Categorical
            subset-split guards with LightGBM's default values:
            Hessian smoothing of the category sort ratio, minimum node rows
            for a category to be eligible for the left subset, and the cap
            on left-subset size (scanned from both ends of the sorted
            order). ``min_data_per_group`` applies to every single category,
            which is stricter than in LightGBM; on a small table with
            categorical columns try 10. See docs/categorical_features.md.
        level_cat_subsets: Experimental, for ``grow_policy="symmetric"`` and
            ``"oblivious"`` only (the other policies always choose a category subset per node and
            ignore it). When True, a level may split a categorical feature into
            two sets of categories, chosen once and shared by all its nodes,
            instead of cutting the category codes in order. The three guards
            above then apply to the rows of the whole level. A feature with
            fewer than two categories of ``min_data_per_group`` rows is not
            split at all, so lower that guard on small tables. Default False.
        subsample: Fraction of training rows used by each sampled tree, in
            ``(0, 1]``. Row sampling is active only when
            ``subsample_freq > 0``.
        subsample_freq: Row-sample refresh interval in boosting rounds. Zero
            disables row sampling even when ``subsample < 1``; a positive
            value reuses a sampled row set for this many rounds. Unsampled
            rows are excluded from both split histograms and leaf fitting.
        colsample_bytree: Fraction of raw routing features sampled independently
            per tree, in ``(0, 1]``. The leaf encoder remains unchanged and
            frozen; this controls raw-feature split candidates only.
        split_pairs: Experimental. Pair columns offered to every tree as extra
            split candidates, as a multiple of the number of numerical routing
            features (1.0 = one pair per feature, at most 400; 0 = off, the
            default). A pair is the difference, product, ratio, or a random
            weighted sum of two raw features, drawn anew for each tree with a
            preference for features that earned split gain. Routing stays a
            function of raw features only, and leaf models are unaffected.
            Importances credit half of a pair split to each feature. Training
            takes several times as long (docs/design.md). Not supported by the
            CUDA split backend.
        split_pair_keep: Share of the pair columns, best split gain first, that
            survives into the next tree's candidates, in ``[0, 1]``.
        linear_steps: Experimental. Number of straight-line steps taken before
            each tree (0 = off, the default; 20 is the value that was studied).
            Each step moves the prediction a little along one raw numerical
            column, so that trees need not build straight effects out of
            splits. A line must also lower the loss on the rows the round left
            out, so ``subsample < 1`` and ``subsample_freq >= 1`` are required.
            Lines do not appear in feature importances, and ``colsample_bytree``
            does not apply to them. Regression with one target (any loss but
            quantile) and binary classification only.
        split_backend: Split kernel implementation: "auto" (compiled Rust
            kernels when the optional ``repleafgbm_native`` extension is
            installed, NumPy otherwise), "numpy", "rust", or "cuda"
            (experimental GPU path via the optional CuPy dependency,
            docs/cuda.md; never chosen by "auto"). Backends agree to
            floating-point noise; same seed + same backend is fully
            deterministic.
        device: "cpu" (default) or "cuda". A convenience macro over the
            existing knobs, not a separate execution path: "cuda" resolves
            ``split_backend="auto"`` to "cuda" (GPU histograms + split scan +
            device leaf fit) and fills in ``device="cuda"`` for a named
            ``torch_*`` encoder's pretraining when ``encoder_params`` does not
            set one. Explicitly set values always win — e.g. ``device="cuda",
            split_backend="numpy"`` keeps the NumPy split path and only moves
            encoder pretraining to the GPU. Requires CuPy and an NVIDIA GPU
            when it selects the CUDA backend (ImportError otherwise); there is
            deliberately no "auto" device — GPU use is always an explicit
            opt-in. Prediction runs on the CPU either way. The GPU path is
            allclose-not-bitwise vs the CPU backends (docs/cuda.md).
        early_stopping_rounds: Stop training when the first eval_set's metric
            has not improved for this many rounds; ``best_iteration_`` is set
            and ``predict`` uses the best iteration. Requires eval_set.
        eval_metric: Metric for eval_set monitoring (and early stopping). A
            registered name ("rmse", "mae", "logloss", "auc", "accuracy"), a
            :class:`~repleafgbm.core.metrics.BaseMetric` instance, or a plain
            ``(y_true, y_pred) -> float`` callable (wrapped via
            :func:`~repleafgbm.core.metrics.make_metric`; assumed
            smaller-is-better — pass a ``make_metric(..., minimize=False)``
            result for greater-is-better metrics). Defaults to "rmse" for
            regression and "logloss" for classification. Custom metrics are
            saved by name only: a reloaded model must be given the metric
            object again before refitting with eval sets.
        verbose: Print eval_set scores to stdout every ``verbose`` boosting
            rounds (LightGBM-style ``[10]  valid_0's rmse: 0.123456`` lines,
            plus a best-iteration line when early stopping triggers). 0
            (default) is silent. Without an eval_set there is nothing to
            report, so training stays silent for any value.
        objective: Regression loss override: a registered name
            ("squared_error", "huber", "quantile", "poisson") or a
            :class:`~repleafgbm.core.objectives.BaseObjective` instance for
            non-default parameters (e.g. ``Huber(delta=2.0)``,
            ``Quantile(alpha=0.9)``). None uses the estimator's default
            (squared error). The classifier selects its objective from the
            target and rejects this parameter. Like custom metrics, objective
            instances are saved by registry name only: predictions reload
            exactly, but refitting a reloaded model uses the named
            objective's default parameters unless the instance is passed
            again.
        label_smoothing: Classification only (ignored by the regressor). If
            >0, hard targets are softened before computing gradients —
            ``y*(1-eps) + eps/2`` for binary, ``(1-eps)*onehot + eps/K`` for
            multiclass — which regularizes over-confident probabilities. It is
            restored from the saved config on reload (the objective itself
            serializes by name only). Must be in [0, 1).
        class_weight: Classification only (ignored by the regressor). Per-class
            weights folded into the per-row sample weight before boosting: a
            ``{label: weight}`` dict, or "balanced" to weight each class
            inversely to its frequency (``n_samples / (n_classes * count)``,
            via sklearn). Combined multiplicatively with any ``sample_weight``
            passed to :meth:`fit`. None (default) leaves the classes unweighted.
            Use it to optimize imbalanced targets toward balanced accuracy
            (pair with ``eval_metric="balanced_accuracy"``). Serialized with
            the model config.
        random_state: Seed controlling all internal randomness.
        refit_factor: If set, a fit that used early stopping is followed by a
            second one, from scratch, on the training rows and the rows of the
            first eval_set together, for ``refit_factor * best_iteration_``
            rounds (1.2 is the value that was measured). The second model is
            the one that is kept: ``best_iteration_`` counts its rounds, while
            ``best_score_`` and ``evals_result_`` stay those of the first,
            because no held-out rows are left to score it. Do not use it when
            the first eval_set must stay unseen (a test set, or rows for
            calibration). Needs ``early_stopping_rounds``. None (default)
            keeps the early-stopped model.
    """

    _objective_name: str = "squared_error"
    _eval_metric_name: str = "rmse"
    #: Whether this estimator can honor ``sample_weight`` / ``class_weight``.
    #: The native boosting path always can (it owns the gradients), so this is
    #: True here. Subclasses whose training cannot reweight rows — frozen-route
    #: replay (``RouterExtraction*``) — set it False; weights are then dropped
    #: with a UserWarning instead of raising, and the documented fallback is to
    #: train the plain loss, early-stop on a built-in metric, and compute
    #: balanced accuracy externally (docs/weighting_and_metrics.md).
    _supports_sample_weight: bool = True
    #: Whether the target must be numeric (regressor) or may be labels
    #: (classifier overrides to False). Drives array validation of ``y``.
    _y_numeric: bool = True

    def _more_tags(self) -> dict:
        # scikit-learn < 1.6 tag API. NaN is a supported value (missing routes
        # left), so check_estimator's finiteness checks should test
        # inf-rejection only, not NaN-rejection. Both estimators require y.
        return {"allow_nan": True, "requires_y": True}

    def __sklearn_tags__(self):
        # scikit-learn >= 1.6 tag API (the dataclass form). Implementing both
        # keeps the estimator working across sklearn versions (1.6 raises if
        # only ``_more_tags`` is defined). On < 1.6 ``BaseEstimator`` has no
        # ``__sklearn_tags__`` (it reads ``_more_tags`` via ``_get_tags``);
        # sklearn never calls this method there, but guard the super() call so
        # a direct invocation fails with a clear message instead of an opaque
        # AttributeError about the missing base implementation.
        if not hasattr(super(), "__sklearn_tags__"):
            raise AttributeError(
                "__sklearn_tags__ is only available with scikit-learn >= 1.6"
            )
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.target_tags.required = True
        return tags

    @classmethod
    def from_preset(cls: type[_Model], name: str, **params: Any) -> _Model:
        """Return an unfitted estimator with the named tree settings.

        The "strong" preset supports single-target regression and classification
        on CPU. Explicit parameters override the preset. Use get_params() to
        inspect the resolved values, which may change between releases.
        """
        if name != "strong":
            raise ValueError(f"Unknown preset {name!r}. Known presets: 'strong'")
        return cls(**(_STRONG | params))

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        num_leaves: int = 31,
        max_depth: int = -1,
        grow_policy: str = "leafwise",
        min_samples_leaf: int = 20,
        leaf_model: str = "embedded_linear",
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
        min_data_per_group: int = 100,
        max_cat_threshold: int = 32,
        subsample: float = 1.0,
        subsample_freq: int = 0,
        colsample_bytree: float = 1.0,
        split_backend: str = "auto",
        early_stopping_rounds: int | None = None,
        eval_metric: str | BaseMetric | Any | None = None,
        verbose: int = 0,
        objective: str | BaseObjective | None = None,
        label_smoothing: float = 0.0,
        class_weight: dict | str | None = None,
        random_state: int | None = 42,
        device: str = "cpu",
        leaf_experts: list[dict | LeafExpert] | None = None,
        leaf_only_features: list[str | int] | None = None,
        level_cat_subsets: bool = False,
        split_pairs: float = 0.0,
        split_pair_keep: float = 0.0,
        linear_steps: int = 0,
        refit_factor: float | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.grow_policy = grow_policy
        self.min_samples_leaf = min_samples_leaf
        self.leaf_model = leaf_model
        self.leaf_gate_margin = leaf_gate_margin
        self.leaf_gate = leaf_gate
        self.leaf_fit_precision = leaf_fit_precision
        self.encoder = encoder
        self.encoder_params = encoder_params
        self.leaf_experts = leaf_experts
        self.leaf_only_features = leaf_only_features
        self.refit_factor = refit_factor
        self.freeze_encoder = freeze_encoder
        self.max_leaf_emb_dim = max_leaf_emb_dim
        self.leaf_reduction = leaf_reduction
        self.l2_leaf = l2_leaf
        self.max_bins = max_bins
        self.cat_smooth = cat_smooth
        self.min_data_per_group = min_data_per_group
        self.max_cat_threshold = max_cat_threshold
        self.level_cat_subsets = level_cat_subsets
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.colsample_bytree = colsample_bytree
        self.split_pairs = split_pairs
        self.split_pair_keep = split_pair_keep
        self.linear_steps = linear_steps
        self.split_backend = split_backend
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        self.verbose = verbose
        self.objective = objective
        self.label_smoothing = label_smoothing
        self.class_weight = class_weight
        self.random_state = random_state
        self.device = device

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X: Any,
        y: Any | None = None,
        sample_weight: Any | None = None,
        eval_set: list[RepLeafDataset | tuple] | None = None,
    ) -> BaseRepLeafModel:
        """Fit on (X, y) arrays/DataFrames or a RepLeafDataset.

        Args:
            X: Feature matrix or a RepLeafDataset that already contains y.
            y: Target vector; must be None when X is a RepLeafDataset.
            sample_weight: Optional per-row weights (length n_rows). Non-negative
                and finite; they scale each row's gradient/Hessian (and the init
                score) during boosting. The classifier multiplies these by the
                weights implied by ``class_weight``. None means uniform weights.
            eval_set: Optional list of RepLeafDataset (or (X, y) tuples)
                evaluated after every boosting round; results are stored in
                ``evals_result_``.
        """
        if not self.freeze_encoder:
            raise NotImplementedError(
                "freeze_encoder=False (encoder updates during boosting) is not "
                "supported in v0; see docs/roadmap.md"
            )
        self._validate_refit_factor()
        # Validates ``device`` and applies the macro before any work happens;
        # the resolved backend feeds BoosterParams below.
        split_backend = self._resolved_split_backend()

        # Internal phase profiler (None unless REPLEAFGBM_PROFILE is set); threaded
        # through preprocessing, the encoder, and the booster, then exposed as the
        # fitted ``phase_seconds_`` attribute. Off by default — see core.profiling.
        profiler = profiler_from_env()
        with timed(profiler, "preprocessing"):
            dataset = self._build_dataset(X, y)
            source = copy.copy(dataset)  # target and weights as given, for the refit
            if dataset is X:
                # The target and the weights are replaced below; the caller's
                # dataset keeps its own. The routing matrix is materialized
                # first so that the view shares it.
                dataset.get_raw_features()
                dataset = copy.copy(dataset)
            dataset = self._prepare_target(dataset, is_train=True)
            weight = self._resolve_sample_weight(dataset, sample_weight)
            dataset.sample_weight = self._enforce_weight_capability(weight)
        # Robust regression objectives (huber/quantile) are fit in standardized
        # target space (so a fixed delta=1 is ~1 sigma); identity otherwise. Done
        # before the encoder so a learned encoder's supervised pretrain target is
        # coherent. The booster un-standardizes predictions/eval (set below).
        target_transform = self._resolve_target_transform(dataset)
        if target_transform is not None:
            loc, scale = target_transform
            dataset.y = (dataset.y - loc) / scale
        self.metadata_ = dataset.metadata
        self.n_features_in_ = dataset.n_features
        self.feature_names_in_ = np.asarray(dataset.feature_names, dtype=object)
        self.routing_feature_names_ = np.asarray(
            dataset.metadata.routing_feature_names, dtype=object
        )

        leaf_model = make_leaf_model(
            self.leaf_model,
            l2=self.l2_leaf,
            min_samples_linear=2 * self.min_samples_leaf,
            leaf_gate_margin=self.leaf_gate_margin,
            leaf_gate=self.leaf_gate,
            leaf_fit_precision=self.leaf_fit_precision,
        )
        if self._censored:
            w = dataset.sample_weight
            leaf_model.small_hessians = 1.0 if w is None else float(w.mean())
            leaf_model.log_steps = True
        self._validate_leaf_expert_options()
        if self.early_stopping_rounds is not None and not eval_set:
            raise ValueError(
                "early_stopping_rounds requires eval_set; pass eval_set=[...] to fit()"
            )
        with timed(profiler, "linear_start"):
            dataset.start = self._fit_start(dataset)
        train = self._fit_leaf_encoder(dataset, leaf_model, profiler)

        eval_sets = self._prepare_eval_sets(eval_set)
        if self.refit_factor is not None:
            self._check_weights_for_refit(source, sample_weight, eval_sets[0][1])
        params = BoosterParams(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            grow_policy=self.grow_policy,
            min_samples_leaf=self.min_samples_leaf,
            l2_leaf=self.l2_leaf,
            max_bins=self.max_bins,
            cat_smooth=self.cat_smooth,
            min_data_per_group=self.min_data_per_group,
            max_cat_threshold=self.max_cat_threshold,
            level_cat_subsets=self.level_cat_subsets,
            subsample=self.subsample,
            subsample_freq=self.subsample_freq,
            colsample_bytree=self.colsample_bytree,
            split_pairs=self.split_pairs,
            split_pair_keep=self.split_pair_keep,
            linear_steps=self.linear_steps,
            random_state=self.random_state,
            split_backend=split_backend,
            early_stopping_rounds=self.early_stopping_rounds,
            verbose=self.verbose,
        )
        self.booster_ = self._make_booster(params)
        if target_transform is not None:
            self.booster_.target_loc_, self.booster_.target_scale_ = target_transform
        self.booster_.fit(
            train,
            self.encoder_,
            leaf_model,
            eval_sets=eval_sets or None,
            eval_metric=self._resolve_eval_metric(),
            profiler=profiler,
        )
        self.evals_result_ = self.booster_.evals_result_
        self.linear_leaf_fraction_ = self._linear_leaf_fraction()
        self._after_boosting(train)
        if profiler is not None:
            #: Per-phase fit wall-clock seconds (only when profiling is enabled);
            #: ``_predict_raw`` adds a "predict" entry. Internal/benchmark aid.
            self.phase_seconds_ = profiler.as_dict()
        if self.refit_factor is not None:
            # Joined only now, and the first training's matrices are let go, so that
            # neither training has those of the other in memory.
            all_rows = source.append_rows(self._eval_dataset(eval_set[0], 0))
            del source, dataset, train, eval_sets
            self._refit(all_rows)
        return self

    def _fit_start(self, dataset: RepLeafDataset) -> np.ndarray | None:
        """Subclass hook: one score per training row that boosting starts from."""
        return None

    def _start_scores(self, dataset: RepLeafDataset) -> np.ndarray | None:
        """Subclass hook: what :meth:`_fit_start` learned, for rows that are not trained on."""
        return None

    def _after_boosting(self, dataset: RepLeafDataset) -> None:
        """Subclass hook: learn what prediction needs besides the trees."""

    def _validate_refit_factor(self) -> None:
        factor = self.refit_factor
        if factor is None:
            return
        if (
            isinstance(factor, bool)
            or not isinstance(factor, (int, float, np.integer, np.floating))
            or not (np.isfinite(factor) and factor > 0)
        ):
            raise ValueError(f"refit_factor must be a positive number or None, got {factor!r}")
        if self.early_stopping_rounds is None:
            raise ValueError("refit_factor requires early_stopping_rounds")

    def _check_weights_for_refit(
        self, train: RepLeafDataset, sample_weight: Any | None, held: RepLeafDataset
    ) -> None:
        """Attach the weights to ``train``; both parts must have them, or neither."""
        if sample_weight is not None:
            train.sample_weight = as_sample_weight(sample_weight, n_rows=train.n_rows)
        if (train.sample_weight is None) != (held.sample_weight is None):
            raise ValueError(
                "refit_factor needs a sample_weight for both the training rows and "
                "eval_set[0], or for neither; pass eval_set[0] as a RepLeafDataset "
                "to give its weights"
            )

    def _refit(self, all_rows: RepLeafDataset) -> None:
        """Replace the early-stopped model by one trained on ``all_rows``."""
        # 0 rounds stay 0: the first training found that trees do not help.
        rounds = round(self.refit_factor * self.best_iteration_)
        if self.best_iteration_ > 0:
            rounds = max(1, rounds)
        best_score, evals_result = self.best_score_, self.evals_result_
        final = clone(self).set_params(
            n_estimators=rounds, early_stopping_rounds=None, refit_factor=None
        )
        final.fit(all_rows)
        vars(self).update({k: v for k, v in vars(final).items() if k.endswith("_")})
        self.evals_result_ = self.booster_.evals_result_ = evals_result
        self.booster_.best_iteration_, self.booster_.best_score_ = rounds, best_score

    def get_feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Raw routing-feature importance ("gain" or "split"), aligned with
        ``routing_feature_names_``. Leaf-only columns are absent. Aggregated
        over the trees prediction uses (up to ``best_iteration_`` under early
        stopping)."""
        self._check_is_fitted()
        return self.booster_.feature_importance(
            len(self.routing_feature_names_), importance_type=importance_type
        )

    @property
    def feature_importances_(self) -> np.ndarray:
        """Gain-based importances normalized to sum to 1 (sklearn convention)."""
        importance = self.get_feature_importance("gain")
        total = importance.sum()
        return importance / total if total > 0 else importance

    @property
    def best_iteration_(self) -> int | None:
        """Best number of trees found by early stopping (None if unused/unfitted).

        0 is possible with ``linear_start``, if no tree improved on the linear model.
        """
        booster = getattr(self, "booster_", None)
        return None if booster is None else booster.best_iteration_

    @property
    def best_score_(self) -> float | None:
        """Eval metric value at ``best_iteration_`` (None if unused/unfitted)."""
        booster = getattr(self, "booster_", None)
        return None if booster is None else booster.best_score_

    def _make_booster(self, params: BoosterParams) -> Booster:
        """Hook: the classifier overrides this to return a
        :class:`~repleafgbm.core.multiclass.MulticlassBooster` for 3+ classes."""
        return Booster(params, self._build_objective())

    def _resolve_target_transform(
        self, dataset: RepLeafDataset
    ) -> tuple[float | np.ndarray, float | np.ndarray] | None:
        """Hook: per-output target standardization ``(loc, scale)`` applied to
        the training target before boosting, or ``None`` for no transform (the
        base/classifier default). The regressor returns ``(median, 1.4826*MAD)``
        for the saturated-gradient robust objectives (huber/quantile) so a fixed
        ``delta=1`` lands at ~1 sigma across target scales — see
        docs/proposals/robust-target-standardization.md."""
        return None

    def _build_objective(self) -> BaseObjective:
        """Resolve the ``objective`` parameter (name, instance, or None for
        the estimator default). Subclasses with a reduced __init__ (router
        extraction) have no ``objective`` attribute and get the default."""
        objective = getattr(self, "objective", None)
        if objective is None:
            return get_objective(self._objective_name)
        if isinstance(objective, BaseObjective):
            objective = copy.deepcopy(objective)
        else:
            objective = get_objective(objective)
        if objective.censored and not self._censored:
            raise ValueError(
                f"objective {objective.name!r} is for censored times; use RepLeafSurvival"
            )
        if self._censored and not objective.censored:
            raise ValueError(
                f"objective {objective.name!r} does not know censored rows; "
                f"{type(self).__name__} needs one that does, such as 'cox'"
            )
        return objective

    def _resolve_sample_weight(
        self, dataset: RepLeafDataset, sample_weight: Any | None
    ) -> np.ndarray | None:
        """Validate the per-row sample weights to attach to the dataset.

        An explicit ``sample_weight`` passed to :meth:`fit` overrides any
        weights already carried by a RepLeafDataset; None falls back to the
        dataset's own. The classifier overrides this to fold in ``class_weight``.
        """
        if sample_weight is None:
            return dataset.sample_weight
        return as_sample_weight(sample_weight, n_rows=dataset.n_rows)

    def _enforce_weight_capability(
        self, weight: np.ndarray | None
    ) -> np.ndarray | None:
        """Drop resolved weights (with a UserWarning) for estimators that
        cannot honor them, rather than raising. Estimators that can
        (``_supports_sample_weight``, the default) return the weight unchanged.
        """
        if weight is not None and not self._supports_sample_weight:
            warnings.warn(
                f"{type(self).__name__} cannot apply sample_weight/class_weight "
                "(it replays frozen routes); the weights are ignored. Train on "
                "the plain loss, early-stop on a built-in metric, and compute "
                "balanced accuracy externally for reporting "
                "(docs/weighting_and_metrics.md).",
                UserWarning,
                stacklevel=3,
            )
            return None
        return weight

    def _resolve_eval_metric(self) -> BaseMetric:
        """Accept a metric name, BaseMetric instance, or plain callable."""
        metric = self.eval_metric
        if metric is None:
            metric = self._eval_metric_name
        if not isinstance(metric, BaseMetric):
            metric = make_metric(metric) if callable(metric) else get_metric(metric)
        return check_metric_target(metric, self._censored)

    #: Regression supports 2-D multi-output targets; the classifier does not.
    _multi_output: bool = True
    #: Whether the target holds signed, possibly censored times (RepLeafSurvival).
    _censored: bool = False

    @staticmethod
    def _is_dataframe(X: Any) -> bool:
        """Duck-typed pandas DataFrame check (avoids a hard import here)."""
        return hasattr(X, "iloc") and hasattr(X, "columns")

    def _validate_array_X(self, X: Any) -> Any:
        """sklearn-conformant validation for plain array-likes (rejects sparse,
        complex, infinite, empty, and 1-D inputs with the standard messages).
        DataFrame / RepLeafDataset inputs keep their own preprocessing path,
        which handles categoricals. NaN is allowed (it routes left)."""
        return check_array(
            X, accept_sparse=False, dtype="numeric", **_allow_nan_kwargs()
        )

    def _validate_array_Xy(self, X: Any, y: Any) -> tuple[Any, Any]:
        X, y = check_X_y(
            X,
            y,
            accept_sparse=False,
            dtype="numeric",
            multi_output=self._multi_output,
            y_numeric=self._y_numeric,
            **_allow_nan_kwargs(),
        )
        # A single-column 2-D target is raveled with a DataConversionWarning,
        # matching sklearn convention; a genuine multi-output (n, k>1) target
        # is kept (regression vector leaves, Phase 22).
        if self._multi_output and y.ndim == 2 and y.shape[1] == 1:
            y = column_or_1d(y, warn=True)
        return X, y

    def _build_dataset(self, X: Any, y: Any | None) -> RepLeafDataset:
        if isinstance(X, RepLeafDataset):
            if y is not None:
                raise ValueError("Pass y inside the RepLeafDataset, not separately")
            leaf_only_features = getattr(self, "leaf_only_features", None)
            if leaf_only_features is not None:
                expected = resolve_leaf_only_features(
                    X.metadata.feature_names, leaf_only_features
                )
                if X.metadata.leaf_only_features != expected:
                    raise ValueError(
                        "leaf_only_features differs from the RepLeafDataset metadata"
                    )
            return X
        if not self._is_dataframe(X):
            if y is None:
                raise ValueError(
                    f"This {type(self).__name__} estimator requires y to be "
                    "passed, but the target y is None."
                )
            X, y = self._validate_array_Xy(X, y)
        return RepLeafDataset(
            X, y, leaf_only_features=getattr(self, "leaf_only_features", None)
        )

    def _prepare_eval_sets(self, eval_set: Any) -> list[tuple[str, RepLeafDataset]]:
        """Normalize eval_set entries (datasets or (X, y) tuples) for the booster."""
        eval_sets = []
        for i, item in enumerate(eval_set or []):
            ds = self._prepare_target(self._eval_dataset(item, i), is_train=False)
            start = self._start_scores(ds)
            if start is not None:
                ds.get_raw_features()  # materialize once; the view shares it
                ds = copy.copy(ds)
                ds.start = start
            eval_sets.append((f"valid_{i}", ds))
        return eval_sets

    def _eval_dataset(self, item: RepLeafDataset | tuple, i: int) -> RepLeafDataset:
        if isinstance(item, RepLeafDataset):
            self._check_metadata_compatible(item, context=f"eval_set[{i}]")
            return item
        return self._eval_tuple_to_dataset(item)

    def _eval_tuple_to_dataset(self, item: tuple) -> RepLeafDataset:
        if not (isinstance(item, tuple) and len(item) == 2):
            raise ValueError(
                "eval_set entries must be RepLeafDataset objects or (X, y) tuples"
            )
        # Re-apply the training metadata so preprocessing matches.
        return RepLeafDataset(item[0], item[1], metadata=self.metadata_)

    def _prepare_target(self, dataset: RepLeafDataset, is_train: bool) -> RepLeafDataset:
        """Hook for label handling; classifier overrides to map labels to 0/1."""
        if dataset.y is None:
            raise ValueError("Training data must include a target (y)")
        if not np.issubdtype(dataset.y.dtype, np.number):
            raise ValueError(
                f"Regression target must be numeric, got dtype {dataset.y.dtype}"
            )
        return dataset

    def _resolved_split_backend(self) -> str:
        """``split_backend`` after applying the ``device`` macro.

        ``device="cuda"`` only upgrades the "auto" default; an explicit
        ``split_backend`` always wins (ADR 0007). Also validates ``device``,
        so :meth:`fit` calls this before doing any work.
        """
        if self.device not in ("cpu", "cuda"):
            raise ValueError(
                f"device={self.device!r} is not supported; use 'cpu' or "
                "'cuda' (the CUDA path needs the optional CuPy dependency "
                "and an NVIDIA GPU, see docs/cuda.md)"
            )
        if self.device == "cuda" and self.split_backend == "auto":
            return "cuda"
        return self.split_backend

    def _build_and_fit_encoder(self, dataset: RepLeafDataset) -> BaseEncoder:
        reduction = getattr(self, "leaf_reduction", "random_projection")
        allowed = ("none", "random_projection", "target_correlation")
        if reduction not in allowed:
            raise ValueError(
                f"leaf_reduction={reduction!r} is not supported; use one of {allowed}"
            )
        if self.max_leaf_emb_dim < 1:
            raise ValueError(
                f"max_leaf_emb_dim must be >= 1, got {self.max_leaf_emb_dim}"
            )
        if self.leaf_experts is not None:
            encoder = self._build_expert_bundle(dataset, reduction)
        elif self.leaf_model == "raw_linear":
            encoder: BaseEncoder = make_encoder("identity", standardize=True)
        elif isinstance(self.encoder, BaseEncoder):
            encoder = copy.deepcopy(self.encoder)
        else:
            encoder_params = dict(self.encoder_params or {})
            encoder_name = self.encoder or "identity"
            # device="cuda" macro: named torch_* encoders pretrain on the GPU
            # unless encoder_params pins a device. Encoder *instances* are
            # user-constructed and never mutated (explicit wins, ADR 0007).
            # getattr: router-extraction estimators reuse this method but do
            # not expose ``device`` in their signature.
            device = getattr(self, "device", "cpu")
            if device == "cuda" and encoder_name.startswith("torch_"):
                encoder_params.setdefault("device", "cuda")
            encoder = make_encoder(
                encoder_name,
                _default_random_state=self.random_state,
                **encoder_params,
            )

        X_num = dataset.get_numerical_features()
        if X_num.shape[1] == 0:
            raise ValueError(
                f"leaf_model={self.leaf_model!r} requires at least one numerical "
                "feature; use leaf_model='constant' for all-categorical data"
            )
        # The encoder is fitted once here and frozen for all of boosting. The
        # effective per-row weight (sample x class weights) flows into the
        # supervised pretraining target and loss so learned encoders honor it;
        # fixed encoders ignore it.
        weight = dataset.sample_weight
        target = self._pretrain_target(dataset, sample_weight=weight)
        train_embeddings = encoder.fit_transform_train(
            X_num, y=target, sample_weight=weight
        )
        self.leaf_embedding_input_dim_ = encoder.output_dim
        self.leaf_reduction_ = "none"
        if isinstance(encoder, ExpertBundleEncoder):
            self.leaf_embedding_input_dim_ = sum(encoder.input_dims_)
            self.leaf_reduction_ = (
                "per_expert"
                if any(name != "none" for name in encoder.reduction_names_)
                else "none"
            )
            for name, input_dim, reduction_name in zip(
                encoder.expert_names,
                encoder.input_dims_,
                encoder.reduction_names_,
            ):
                if reduction_name != "none":
                    warnings.warn(
                        f"Expert {name!r} output dimension {input_dim} exceeds "
                        f"max_leaf_emb_dim {self.max_leaf_emb_dim}; "
                        f"leaf_reduction={reduction_name!r} reduces that expert "
                        f"to {self.max_leaf_emb_dim} dimensions.",
                        UserWarning,
                        stacklevel=2,
                    )
        elif encoder.output_dim > self.max_leaf_emb_dim and reduction != "none":
            input_dim = encoder.output_dim
            warnings.warn(
                f"Encoder output dimension {input_dim} exceeds max_leaf_emb_dim "
                f"{self.max_leaf_emb_dim}; leaf_reduction={reduction!r} reduces "
                f"{input_dim} to {self.max_leaf_emb_dim} dimensions. Random "
                "projection degraded accuracy in experiments/results/"
                "plr_projection_gap.md; inspect leaf_embedding_input_dim_, "
                "leaf_embedding_dim_, and leaf_reduction_ after fit.",
                UserWarning,
                stacklevel=2,
            )
            if reduction == "random_projection":
                encoder = RandomProjectionEncoder(
                    encoder,
                    out_dim=self.max_leaf_emb_dim,
                    random_state=self.random_state,
                ).fit_reduction(X_num)
            else:
                encoder = TargetCorrelationEncoder(
                    encoder, out_dim=self.max_leaf_emb_dim
                ).fit_reduction(X_num, target, weight, base_embeddings=train_embeddings)
            train_embeddings = train_embeddings @ encoder.projection_
            self.leaf_reduction_ = reduction
        dataset.set_embeddings(encoder, train_embeddings)
        self.leaf_embedding_dim_ = encoder.output_dim
        return encoder

    def _fit_leaf_encoder(
        self,
        dataset: RepLeafDataset,
        leaf_model: BaseLeafModel,
        profiler: PhaseProfiler | None = None,
    ) -> RepLeafDataset:
        """Fit the leaf encoder; return the training dataset.

        Shared by :meth:`fit` and router extraction. ``fit_transform_train``
        may differ from ``transform`` (for example, an OOF target encoding),
        so every embedding encoder is fitted on a shallow view. The caller's
        dataset therefore keeps the ordinary ``transform()`` lifecycle when
        reused as an eval_set entry or as predict input. The routing matrix is
        materialized before copying so the view shares it.
        """
        train = dataset
        if leaf_model.uses_embeddings:
            dataset.get_raw_features()  # materialize once; the view shares it
            train = copy.copy(dataset)
        with timed(profiler, "encoder"):
            self.encoder_ = (
                self._build_and_fit_encoder(train) if leaf_model.uses_embeddings else None
            )
            if self.encoder_ is None:
                self.leaf_embedding_input_dim_ = 0
                self.leaf_embedding_dim_ = 0
                self.leaf_reduction_ = "none"
        return train

    def _validate_leaf_expert_options(self) -> None:
        """Reject ``leaf_experts`` combinations the public contract excludes.

        Shared by :meth:`fit` and the router-extraction fit path so neither can
        silently ignore experts (``constant``) or replace the ``raw_linear``
        standardized encoder with a bundle.
        """
        if self.leaf_experts is None:
            return
        if self.leaf_model not in ("embedded_linear", "adaptive"):
            raise ValueError(
                "leaf_experts requires leaf_model='embedded_linear' or 'adaptive'"
            )
        if self.encoder not in (None, "identity") or self.encoder_params is not None:
            raise ValueError(
                "leaf_experts and a non-default encoder/encoder_params cannot "
                "be specified together; put every encoder in leaf_experts"
            )

    def _build_expert_bundle(
        self, dataset: RepLeafDataset, reduction: str
    ) -> ExpertBundleEncoder:
        """Resolve public expert specs against the ordered numerical block."""
        names: list[str] = []
        encoders: list[BaseEncoder] = []
        subsets: list[list[int]] = []
        numerical_names = dataset.metadata.ordered_numerical_features
        for raw in self.leaf_experts or []:
            if isinstance(raw, LeafExpert):
                spec = raw
            elif isinstance(raw, dict):
                unknown = set(raw) - {"name", "encoder", "columns", "encoder_params"}
                if unknown:
                    raise ValueError(f"Unknown leaf expert keys: {sorted(unknown)}")
                try:
                    spec = LeafExpert(**raw)
                except TypeError as exc:
                    raise ValueError(f"Invalid leaf expert specification: {exc}") from exc
            else:
                raise ValueError("leaf_experts entries must be dict or LeafExpert")
            if not isinstance(spec.name, str) or not spec.name:
                raise ValueError("leaf expert name must be a non-empty string")
            if spec.name == "constant":
                raise ValueError(
                    "leaf expert name 'constant' is reserved (it names the "
                    "constant leaf model); choose another expert name"
                )
            if spec.name in names:
                raise ValueError(f"leaf expert name {spec.name!r} is duplicated")
            names.append(spec.name)
            if isinstance(spec.encoder, BaseEncoder):
                if spec.encoder_params:
                    raise ValueError(
                        f"leaf expert {spec.name!r} supplies encoder_params with "
                        "an encoder instance"
                    )
                child = copy.deepcopy(spec.encoder)
            elif isinstance(spec.encoder, str):
                params = dict(spec.encoder_params or {})
                device = getattr(self, "device", "cpu")
                if device == "cuda" and spec.encoder.startswith("torch_"):
                    params.setdefault("device", "cuda")
                child = make_encoder(
                    spec.encoder,
                    _default_random_state=self.random_state,
                    **params,
                )
            else:
                raise ValueError(
                    f"leaf expert {spec.name!r} encoder must be a registry name "
                    "or BaseEncoder instance"
                )
            encoders.append(child)
            if spec.columns is None:
                subset = list(range(len(numerical_names)))
            elif isinstance(spec.columns, (str, bytes)):
                raise ValueError(
                    f"leaf expert {spec.name!r} columns must be a list of column "
                    "names or indices, not a single string"
                )
            else:
                subset = []
                for column in spec.columns:
                    if isinstance(column, (int, np.integer)):
                        index = int(column)
                        if index < 0 or index >= len(numerical_names):
                            raise ValueError(
                                f"leaf expert {spec.name!r} column index {index} "
                                f"is invalid for the {len(numerical_names)}-column "
                                "ordered numerical block"
                            )
                    else:
                        name = str(column)
                        if name not in numerical_names:
                            raise ValueError(
                                f"leaf expert {spec.name!r} column {name!r} is not "
                                "in the ordered numerical block"
                            )
                        index = numerical_names.index(name)
                    if index in subset:
                        raise ValueError(
                            f"leaf expert {spec.name!r} columns contain duplicates"
                        )
                    subset.append(index)
                if not subset:
                    raise ValueError(f"leaf expert {spec.name!r} columns must not be empty")
            subsets.append(subset)
        if not names:
            raise ValueError("leaf_experts must contain at least one expert")
        return ExpertBundleEncoder(
            expert_names=names,
            encoders=encoders,
            column_subsets=subsets,
            max_output_dim=self.max_leaf_emb_dim,
            reduction=reduction,
            random_state=self.random_state,
        )

    def _linear_leaf_fraction(self) -> float:
        """Fraction of prediction-used leaves retaining nonzero linear weights."""
        booster = self.booster_
        n_values = len(booster.leaf_values_)
        if booster.best_iteration_ is not None:
            n_values = booster.best_iteration_ * getattr(booster, "n_classes", 1)
        values = booster.leaf_values_[:n_values]
        total = sum(len(value.bias) for value in values)
        linear = sum(
            int(np.any(value.weights != 0.0, axis=tuple(range(1, value.weights.ndim))).sum())
            for value in values
            if value.weights.shape[1] > 0
        )
        return linear / max(total, 1)

    def _pretrain_target(
        self, dataset: RepLeafDataset, sample_weight: np.ndarray | None = None
    ) -> np.ndarray | None:
        """Supervised pretraining target for learned encoders: the Newton
        residual at the initial score (y - mean for regression, y - sigmoid(F0)
        for binary). ``sample_weight`` makes F0 the *weighted* initial score so
        the residual matches the booster's weighted starting point (None leaves
        it unweighted, identical to before). Unlearned encoders ignore it. The
        classifier and regressor override this to return the ``(n_rows, K)``
        residual *matrix* for multiclass / multi-output targets, which learned
        encoders pretrain a K-output head on (docs/math.md)."""
        objective = self._build_objective()
        f0 = np.full(
            dataset.n_rows, objective.init_score(dataset.y, weight=sample_weight)
        )
        if dataset.start is not None:
            f0 = f0 + dataset.start
        if not objective.censored or sample_weight is None:
            return -objective.grad_hess(dataset.y, f0)[0]
        # Here weights shape the risk sets, so they cannot be left out. Encoders weigh
        # the rows themselves; the row's own weight is taken out again.
        grad0, _ = objective.weighted_grad_hess(dataset.y, f0, sample_weight)
        return -grad0 / np.where(sample_weight > 0, sample_weight, 1.0)

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def _predict_raw(self, X: Any) -> np.ndarray:
        self._check_is_fitted()
        if isinstance(X, RepLeafDataset):
            self._check_metadata_compatible(X, context="predict input")
            dataset = X
        else:
            if not self._is_dataframe(X):
                X = self._validate_array_X(X)
                if X.shape[1] != self.n_features_in_:
                    # Standard scikit-learn message (matches check_estimator).
                    raise ValueError(
                        f"X has {X.shape[1]} features, but "
                        f"{type(self).__name__} is expecting "
                        f"{self.n_features_in_} features as input."
                    )
                # A numeric ndarray cannot carry category labels: its float
                # codes never match the training string category maps, so every
                # row would silently route through the missing branch. Refuse it
                # and point at the supported categorical inputs instead of
                # returning quietly wrong predictions.
                if self.metadata_.categorical_features:
                    raise ValueError(
                        f"{type(self).__name__} was trained with categorical "
                        f"features {self.metadata_.categorical_features}, which a "
                        "numeric array cannot represent. Pass a pandas DataFrame "
                        "with the original category labels, or a RepLeafDataset "
                        "built with this model's metadata."
                    )
            dataset = RepLeafDataset(X, metadata=self.metadata_)
        X_raw = dataset.get_raw_features()
        Z = dataset.get_embeddings(self.encoder_) if self.encoder_ is not None else None
        profiler = profiler_from_env()
        with timed(profiler, "predict"):
            out = self.booster_.predict_raw(X_raw, Z)
            start = self._start_scores(dataset)
            if start is not None:
                out = out + start
        if profiler is None:
            return out
        # Merge into any fit-time phases so a profiled fit+predict reports both.
        self.phase_seconds_ = {**getattr(self, "phase_seconds_", {}), **profiler.as_dict()}
        return out

    def _check_metadata_compatible(self, dataset: RepLeafDataset, context: str) -> None:
        """Reject datasets whose preprocessing differs from training.

        A RepLeafDataset built independently from a different sample can map
        the same category to a different ordinal code (e.g. when the sample is
        missing a category), which would silently corrupt evaluation or
        prediction. Equality of the metadata is required; share it explicitly:

            valid = RepLeafDataset(X, y, metadata=train_data.metadata)
        """
        if dataset.metadata is self.metadata_:
            return
        if dataset.metadata.to_dict() != self.metadata_.to_dict():
            raise ValueError(
                f"{context} was built with feature metadata that differs from "
                "the training data (feature names/types or categorical code "
                "maps do not match), which would silently mis-encode features. "
                "Construct it with the training metadata: "
                "RepLeafDataset(X, y, metadata=train_data.metadata) or "
                "metadata=model.metadata_."
            )

    def _check_is_fitted(self) -> None:
        if getattr(self, "booster_", None) is None:
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet; call "
                "fit() with appropriate arguments before using this estimator."
            )

    # ------------------------------------------------------------------ #
    # Save / load
    # ------------------------------------------------------------------ #
    def save_model(self, path: str | Path) -> None:
        """Save the fitted model to a directory (docs/serialization.md)."""
        self._check_is_fitted()
        config = self._serializable_config(self.get_params())
        config.update(self._extra_config())
        save_model_dir(
            path,
            model_class=type(self).__name__,
            config=config,
            booster=self.booster_,
            encoder=self.encoder_,
            metadata=self.metadata_,
        )
        # Informational only; the loader never reads it.
        (Path(path) / "summary.txt").write_text(self.summary() + "\n")

    def summary(self, top_features: int = 10) -> str:
        """Human-readable description of the fitted model.

        Also written to ``summary.txt`` inside the model directory by
        :meth:`save_model` so a saved model can be inspected without loading
        it.
        """
        self._check_is_fitted()
        booster = self.booster_
        n_trees = len(booster.trees_)
        md = self.metadata_

        lines = [f"{type(self).__name__} (objective: {booster.objective.name})"]
        n_classes = getattr(booster, "n_classes", None)
        if n_classes is not None:  # multiclass: best_iteration_ counts rounds
            n_rounds = n_trees // n_classes
            used_rounds = n_rounds if booster.best_iteration_ is None else booster.best_iteration_
            used = (
                f"trees: {n_trees} grown ({n_rounds} rounds x {n_classes} "
                f"classes), {used_rounds * n_classes} used for prediction"
            )
        else:
            n_used = n_trees if booster.best_iteration_ is None else booster.best_iteration_
            used = f"trees: {n_trees} grown, {n_used} used for prediction"
        if booster.best_iteration_ is not None:
            used += f" (early stopping, best_score={booster.best_score_:.6g})"
        lines.append(used)
        # Subclasses (e.g. router extraction) drop some hyperparameters, so
        # describe only what this estimator actually has.
        params = self.get_params()
        leaf_line = f"leaf_model: {params.get('leaf_model', 'constant')}"
        if self.encoder_ is not None:
            leaf_line += (
                f", encoder: {self.encoder_.name} "
                f"(output_dim={self.encoder_.output_dim})"
            )
        lines.append(leaf_line)
        feats = (
            f"features: {md.n_features} ({len(md.numerical_features)} numerical, "
            f"{len(md.categorical_features)} categorical"
        )
        if md.frequency_maps:
            feats += f", {len(md.frequency_maps)} frequency-encoded"
        if md.leaf_only_features:
            feats += (
                f", {len(md.leaf_only_features)} leaf-only, "
                f"{len(md.routing_feature_names)} routable"
            )
        lines.append(feats + ")")
        shown = [
            f"{k}={params[k]}"
            for k in ("num_leaves", "learning_rate", "l2_leaf",
                      "min_samples_leaf", "max_bins")
            if k in params
        ]
        if shown:
            lines.append(", ".join(shown))

        importance = self.feature_importances_
        order = np.argsort(importance)[::-1]
        top = [i for i in order[:top_features] if importance[i] > 0]
        if top:
            lines.append(
                f"top features by gain (of {len(md.routing_feature_names)} routable):"
            )
            lines += [
                f"  {self.routing_feature_names_[i]}: {importance[i]:.1%}" for i in top
            ]
        return "\n".join(lines)

    def _serializable_config(self, config: dict) -> dict:
        """Make get_params() JSON-safe; subclasses extend for their params."""
        # Encoder instances are not JSON; persist the fitted encoder separately
        # and record only its registry name here.
        if isinstance(config.get("encoder"), BaseEncoder):
            encoder = config["encoder"]
            if isinstance(encoder, ExpertBundleEncoder) and config.get("encoder_params") is None:
                # A bundle cannot be rebuilt from its name alone (it needs its
                # children); keep its constructor configuration for refits.
                config["encoder_params"] = encoder.get_config()
            config["encoder"] = encoder.name
        elif config.get("encoder") is None and config.get("leaf_experts") is None:
            # Preserve the historical serialized default for pre-v9 readers.
            config["encoder"] = "identity"
        if config.get("leaf_only_features") is not None:
            config["leaf_only_features"] = _json_columns(config["leaf_only_features"])
        if config.get("leaf_experts") is not None:
            serialized = []
            for raw in config["leaf_experts"]:
                spec = raw if isinstance(raw, LeafExpert) else LeafExpert(**raw)
                encoder = spec.encoder
                if isinstance(encoder, BaseEncoder):
                    # Keep the instance's constructor configuration (get_config
                    # is the registry's constructor contract) so a reloaded
                    # estimator refits the same encoder, not registry defaults.
                    name, params = encoder.name, encoder.get_config()
                else:
                    name, params = encoder, spec.encoder_params
                serialized.append(
                    {
                        "name": spec.name,
                        "encoder": name,
                        "columns": _json_columns(spec.columns),
                        "encoder_params": params,
                    }
                )
            config["leaf_experts"] = serialized
        # Metric objects/callables are saved by name only; registered names
        # resolve on refit, custom metrics must be passed in again.
        metric = config.get("eval_metric")
        if isinstance(metric, BaseMetric):
            config["eval_metric"] = metric.name
        elif metric is not None and not isinstance(metric, str):
            config["eval_metric"] = getattr(metric, "__name__", str(metric))
        # Objective instances likewise persist by registry name; the fitted
        # booster's objective governs prediction either way.
        if isinstance(config.get("objective"), BaseObjective):
            config["objective"] = config["objective"].name
        return config

    def _extra_config(self) -> dict:
        """Subclass hook for extra serialized state (e.g. class labels)."""
        return {}

    @classmethod
    def load_model(cls, path: str | Path) -> BaseRepLeafModel:
        """Load a model saved with :meth:`save_model`."""
        try:
            parts = load_model_dir(path)
        except _RemovedEncoderError as error:
            raise ValueError(
                f"The model at {path} was trained with encoder "
                f"{error.encoder_name!r}, which was removed in repleafgbm 1.14.0 "
                "(docs/adr/0013-remove-space-encoders.md). Load it with repleafgbm "
                "1.13.x, or retrain with a remaining encoder (for example "
                "'identity')."
            ) from error
        if parts["model_class"] != cls.__name__:
            raise ValueError(
                f"Model directory contains a {parts['model_class']}, "
                f"but load_model was called on {cls.__name__}"
            )
        if parts["config"].get("leaf_model") == "select":
            raise ValueError(
                f"The model at {path} was trained with leaf_model='select', which "
                "was removed in repleafgbm 1.14.0 "
                "(docs/adr/0012-remove-leaf-select.md). Load it with repleafgbm "
                "1.13.x, or retrain with leaf_model='embedded_linear' and fixed "
                "leaf_experts blocks (or leaf_model='adaptive')."
            )
        init_params = set(inspect.signature(cls.__init__).parameters) - {"self"}
        kwargs = {k: v for k, v in parts["config"].items() if k in init_params}
        model = cls(**kwargs)
        model.booster_ = parts["booster"]
        model.encoder_ = parts["encoder"]
        model.metadata_ = parts["metadata"]
        model.n_features_in_ = parts["metadata"].n_features
        model.feature_names_in_ = np.asarray(parts["metadata"].feature_names, dtype=object)
        model.routing_feature_names_ = np.asarray(
            parts["metadata"].routing_feature_names, dtype=object
        )
        if model.encoder_ is None:
            model.leaf_embedding_input_dim_ = model.leaf_embedding_dim_ = 0
            model.leaf_reduction_ = "none"
        else:
            model.leaf_embedding_dim_ = model.encoder_.output_dim
            if isinstance(model.encoder_, (RandomProjectionEncoder, TargetCorrelationEncoder)):
                model.leaf_embedding_input_dim_ = model.encoder_.base.output_dim
                model.leaf_reduction_ = model.encoder_.name
            elif isinstance(model.encoder_, ExpertBundleEncoder):
                # Per-expert reduction wraps a child the same way; report the
                # pre-reduction widths like fit() does.
                reduced = [
                    isinstance(child, (RandomProjectionEncoder, TargetCorrelationEncoder))
                    for child in model.encoder_.encoders
                ]
                model.leaf_embedding_input_dim_ = sum(
                    child.base.output_dim if is_reduced else child.output_dim
                    for child, is_reduced in zip(model.encoder_.encoders, reduced)
                )
                model.leaf_reduction_ = "per_expert" if any(reduced) else "none"
            else:
                model.leaf_embedding_input_dim_ = model.encoder_.output_dim
                model.leaf_reduction_ = "none"
        model.linear_leaf_fraction_ = model._linear_leaf_fraction()
        model._restore_extra_config(parts["config"])
        return model

    def _restore_extra_config(self, config: dict) -> None:
        """Subclass hook mirroring :meth:`_extra_config`."""
