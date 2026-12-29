"""The boosting loop: stage-wise additive training of routing trees with
representation-conditioned leaf models.

Responsibilities are split as documented in docs/design.md:

* :class:`~repleafgbm.data.RepLeafDataset` owns data and metadata,
* the encoder owns the representation z_theta(x) (frozen during boosting),
* the Booster owns gradients, tree growth, and leaf fitting.

The encoder is fitted once before boosting and never updated afterwards.
Updating it mid-boosting would silently change the outputs of already-built
trees and break the stage-wise additive assumption (docs/math.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from repleafgbm.backends import make_split_backend
from repleafgbm.backends.base import BaseSplitBackend
from repleafgbm.core.leaf_models import BaseLeafModel, LeafValues
from repleafgbm.core.linear_terms import LinearSteps, LinearTerms, make_linear_steps
from repleafgbm.core.metrics import BaseMetric
from repleafgbm.core.objectives import BaseObjective
from repleafgbm.core.pair_growth import with_split_pairs
from repleafgbm.core.prediction import predict_raw
from repleafgbm.core.profiling import PhaseProfiler, timed
from repleafgbm.core.sampling import TreeSampler, row_fingerprint
from repleafgbm.core.splitter import Splitter
from repleafgbm.core.tree import Tree, TreeGrower
from repleafgbm.core.verbose import EvalLogger
from repleafgbm.data import RepLeafDataset
from repleafgbm.encoders.base import BaseEncoder


def weight_grad_hess(
    grad: np.ndarray, hess: np.ndarray, weight: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Scale per-row gradients/Hessians by sample weights (no-op when None).

    Scaling both ``g`` and ``h`` by ``w`` yields the weighted Newton step
    ``-Σwg / (Σwh + λ)`` and the weighted split gain ``(Σwg)² / (Σwh + λ)``,
    so every downstream histogram, split, and leaf fit becomes weighted
    without touching the split backends. ``grad``/``hess`` may be 1-D (scalar
    boosting) or (n_rows, K) matrices (multiclass / multi-output); the weight
    is always per-row.
    """
    if weight is None:
        return grad, hess
    w = weight if grad.ndim == 1 else weight[:, None]
    return grad * w, hess * w


@dataclass
class BoosterParams:
    """Hyperparameters consumed by the boosting loop."""

    n_estimators: int = 100
    learning_rate: float = 0.1
    num_leaves: int = 31
    max_depth: int = -1
    #: Tree growth strategy: "leafwise" (best-gain-first, the default),
    #: "depthwise" (level-order to max_depth), "symmetric" (CatBoost-style
    #: oblivious trees), or "oblivious" (the same, but nodes may skip a level).
    #: All but "leafwise" require max_depth >= 1.
    grow_policy: str = "leafwise"
    min_samples_leaf: int = 20
    l2_leaf: float = 1.0
    max_bins: int = 256
    #: Categorical subset-split guards (see docs/categorical_features.md).
    cat_smooth: float = 10.0
    min_data_per_group: int = 100
    max_cat_threshold: int = 32
    #: "symmetric" and "oblivious" only: split a categorical feature into two sets of categories
    #: shared by the whole level, instead of cutting its codes in order (ADR 0016).
    level_cat_subsets: bool = False
    #: LightGBM-style row/column sampling. ``subsample_freq=0`` disables row
    #: sampling; otherwise rows refresh at that round interval. Features are
    #: sampled independently for every tree.
    subsample: float = 1.0
    subsample_freq: int = 0
    colsample_bytree: float = 1.0
    #: Pair columns offered to every tree, as a multiple of the numerical
    #: routing features (0 = off), and the share kept for the next tree.
    split_pairs: float = 0.0
    split_pair_keep: float = 0.0
    #: Straight-line steps on single columns before each tree (0 = off, ADR 0017).
    linear_steps: int = 0
    random_state: int | None = 42
    #: Split kernel implementation: "auto" (Rust extension when installed,
    #: NumPy otherwise), "numpy", or "rust".
    split_backend: str = "auto"
    #: Stop when the first eval set's metric has not improved for this many
    #: rounds. None disables early stopping. Requires eval_sets + eval_metric.
    early_stopping_rounds: int | None = None
    #: Print eval-set scores to stdout every ``verbose`` rounds (0 = silent).
    #: Only reports when eval sets are present; see core/verbose.py.
    verbose: int = 0


class Booster:
    """Trains and stores the additive ensemble.

    The booster is constructed unfitted; ``fit`` consumes a dataset, an
    already-fitted (frozen) encoder, a leaf model, and an objective.
    """

    #: Lines fitted before the trees; None without ``linear_steps`` and in older pickles.
    linear_terms_: LinearTerms | None = None

    def __init__(self, params: BoosterParams, objective: BaseObjective) -> None:
        self.params = params
        self.objective = objective
        self.init_score_: float = 0.0
        self.trees_: list[Tree] = []
        self.leaf_values_: list[LeafValues] = []
        self.evals_result_: dict[str, dict[str, list[float]]] = {}
        #: Number of trees of the best model found by early stopping
        #: (None when early stopping was not used). All grown trees are kept;
        #: prediction uses the first ``best_iteration_`` trees by default.
        self.best_iteration_: int | None = None
        self.best_score_: float | None = None
        #: Lines fitted before the trees (None without ``linear_steps``).
        self.linear_terms_: LinearTerms | None = None
        #: The split backend constructed for the last native ``fit`` (None until
        #: fitted, and for the frozen-route replay path which never splits). A
        #: runtime-only introspection handle — never serialized — so profiling
        #: tools can read backend-private stats (e.g. the CUDA backend's
        #: transfer counters) after an end-to-end fit.
        self.split_backend_: BaseSplitBackend | None = None
        #: Target standardization carried by the booster (identity by default).
        #: Robust regression objectives (huber/quantile) are fit in standardized
        #: target space (the estimator sets these); ``predict_raw`` and the eval
        #: loop un-standardize so predictions and metrics are on the raw target
        #: scale. See docs/proposals/robust-target-standardization.md.
        self.target_loc_: float | np.ndarray = 0.0
        self.target_scale_: float | np.ndarray = 1.0
        #: Compact fit diagnostics. Row sets are represented by counts and
        #: fingerprints to avoid retaining O(n_rows * n_trees) indices.
        self.sampled_row_counts_: list[int] = []
        self.sampled_row_fingerprints_: list[str] = []
        self.sampled_features_: list[np.ndarray] = []

    def __getstate__(self) -> dict:
        # ``split_backend_`` is a runtime-only handle that can wrap an
        # unpicklable native module (Rust) or CuPy device state; drop it so the
        # fitted model stays picklable (sklearn check_estimator / joblib.dump).
        # Persisted models use the JSON directory format, not pickle, so this
        # affects only pickling; the handle restores to None on unpickle.
        return {**self.__dict__, "split_backend_": None}

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(
        self,
        dataset: RepLeafDataset,
        encoder: BaseEncoder | None,
        leaf_model: BaseLeafModel,
        eval_sets: list[tuple[str, RepLeafDataset]] | None = None,
        eval_metric: BaseMetric | None = None,
        profiler: PhaseProfiler | None = None,
    ) -> Booster:
        """Grow trees natively; see :meth:`_run_boosting` for the loop."""
        p = self.params
        splitter = Splitter(
            dataset.get_raw_features(),
            max_bins=p.max_bins,
            min_samples_leaf=p.min_samples_leaf,
            l2=p.l2_leaf,
            backend=make_split_backend(p.split_backend),
            categorical_indices=dataset.metadata.routing_categorical_indices,
            cat_smooth=p.cat_smooth,
            min_data_per_group=p.min_data_per_group,
            max_cat_threshold=p.max_cat_threshold,
            level_cat_subsets=p.level_cat_subsets,
            profiler=profiler,
        )
        self.split_backend_ = splitter.backend
        # Hand the backend to the leaf model for the duration of this fit: a
        # capable backend (CUDA) computes leaf-fit statistics on-device. The
        # leaf model is a fit-local, so the handle is never serialized; it is
        # still reset afterwards in case a caller reuses the leaf model.
        leaf_model.fit_backend = splitter.backend
        grower = with_split_pairs(
            TreeGrower(
                splitter,
                num_leaves=p.num_leaves,
                max_depth=p.max_depth,
                grow_policy=p.grow_policy,
            ),
            dataset,
            p,
        )
        try:
            return self._run_boosting(
                dataset, encoder, leaf_model,
                next_tree=grower.grow,
                n_rounds=p.n_estimators,
                eval_sets=eval_sets,
                eval_metric=eval_metric,
                profiler=profiler,
                lines=make_linear_steps(dataset, p, self.objective),
            )
        finally:
            leaf_model.fit_backend = None
            splitter.backend.release()  # ``split_backend_`` outlives the fit

    def fit_with_routes(
        self,
        dataset: RepLeafDataset,
        encoder: BaseEncoder | None,
        leaf_model: BaseLeafModel,
        trees: list[Tree],
        eval_sets: list[tuple[str, RepLeafDataset]] | None = None,
        eval_metric: BaseMetric | None = None,
        profiler: PhaseProfiler | None = None,
    ) -> Booster:
        """Sequential replay over frozen routing trees (router_extraction).

        Identical to :meth:`fit` except tree *growth* is replaced by looking
        up the next frozen tree: leaf models are still fitted stage-wise on
        the current Newton targets, so the stage-wise additive structure is
        preserved (docs/adr/0002-router-extraction.md). ``n_estimators`` is
        ignored (the route list bounds the rounds); ``learning_rate`` must be
        the *base model's* rate. Eval sets and early stopping work exactly as
        in native training — replay simply stops consuming routes.
        """
        X_raw = dataset.get_raw_features()
        tree_iter = iter(trees)

        def next_tree(
            grad: np.ndarray,
            hess: np.ndarray,
            rows: np.ndarray | None = None,
            features: np.ndarray | None = None,
        ) -> tuple[Tree, list[np.ndarray]]:
            tree = next(tree_iter)
            leaf_idx = tree.apply(X_raw)
            leaf_rows = [np.where(leaf_idx == i)[0] for i in range(tree.n_leaves)]
            return tree, leaf_rows

        return self._run_boosting(
            dataset, encoder, leaf_model,
            next_tree=next_tree,
            n_rounds=len(trees),
            eval_sets=eval_sets,
            eval_metric=eval_metric,
            profiler=profiler,
        )

    def _run_boosting(
        self,
        dataset: RepLeafDataset,
        encoder: BaseEncoder | None,
        leaf_model: BaseLeafModel,
        next_tree,
        n_rounds: int,
        eval_sets: list[tuple[str, RepLeafDataset]] | None,
        eval_metric: BaseMetric | None,
        profiler: PhaseProfiler | None = None,
        lines: LinearSteps | None = None,
    ) -> Booster:
        """The boosting loop, generic over where trees come from.

        ``next_tree(grad, hess) -> (tree, leaf_rows)`` either grows a tree
        (native fit) or looks up the next frozen route (replay).
        """
        if dataset.y is None:
            raise ValueError("Training dataset must contain a target (y)")
        y = dataset.y
        w = dataset.sample_weight
        if leaf_model.uses_embeddings:
            with timed(profiler, "encoder"):
                Z = dataset.get_embeddings(encoder)
        else:
            Z = None

        p = self.params
        if p.early_stopping_rounds is not None and not eval_sets:
            raise ValueError(
                "early_stopping_rounds requires at least one eval_set to monitor"
            )

        self.init_score_ = self.objective.init_score(y, weight=w)
        F = self._first_scores(dataset)

        # Each eval set keeps an incrementally updated raw-score cache, so
        # per-round evaluation costs one tree, not the whole ensemble.
        evals: list[tuple[str, np.ndarray, tuple, np.ndarray | None, np.ndarray]] = []
        if eval_sets:
            for name, ds in eval_sets:
                if ds.y is None:
                    raise ValueError(f"eval_set {name!r} must contain a target (y)")
                Ze = ds.get_embeddings(encoder) if leaf_model.uses_embeddings else None
                Fe = self._first_scores(ds)
                we = ds.sample_weight if eval_metric.weighted else None
                truth = (ds.y,) if we is None else (ds.y, we)
                evals.append((name, ds.get_raw_features(), truth, Ze, Fe))
            self.evals_result_ = {name: {eval_metric.name: []} for name, *_ in evals}

        leaf_idx = np.empty(y.shape[0], dtype=np.int64)
        best_score: float | None = None
        rounds_since_best = 0
        if p.early_stopping_rounds is not None and dataset.start is not None:
            # The start is a model of its own, so keeping no tree at all is a candidate.
            _, _, (ye, *we), _, Fe = evals[0]
            pred = self.objective.transform(self.target_loc_ + self.target_scale_ * Fe)
            self.best_score_ = best_score = eval_metric(ye, pred, *we)
            self.best_iteration_ = 0
        logger = EvalLogger(p.verbose)
        sampler = TreeSampler(
            y.shape[0],
            dataset.get_raw_features().shape[1],
            p.subsample,
            p.subsample_freq,
            p.colsample_bytree,
            p.random_state,
        )
        X_raw = dataset.get_raw_features()
        eval_codes: list[np.ndarray] = []
        if lines is not None:
            self.linear_terms_ = LinearTerms()
            eval_codes = [lines.codes(Xe) for _, Xe, *_ in evals]
        for it in range(n_rounds):
            grad, hess = self.objective.weighted_grad_hess(y, F, w)
            sampled_rows = sampler.rows(it)
            sampled_features = sampler.features()
            self.sampled_row_counts_.append(sampled_rows.shape[0])
            self.sampled_row_fingerprints_.append(row_fingerprint(sampled_rows))
            self.sampled_features_.append(sampled_features.copy())
            if lines is not None:
                with timed(profiler, "lines"):
                    F += lines.step(it, grad, hess, sampled_rows, self.linear_terms_)
                    for (*_, Fe), codes in zip(evals, eval_codes):
                        Fe += lines.move(self.linear_terms_, it, codes)
                    grad, hess = weight_grad_hess(*self.objective.grad_hess(y, F), w)
            tree, leaf_rows = next_tree(
                grad, hess, sampled_rows, sampled_features
            )
            with timed(profiler, "leaf_fit"):
                leaf_values = leaf_model.fit_leaves(leaf_rows, grad, hess, Z)
            self.trees_.append(tree)
            self.leaf_values_.append(leaf_values)

            with timed(profiler, "eval"):
                # Update the training-score cache with the new tree only; the
                # row partition is already known, no re-routing needed.
                if sampled_rows.shape[0] == y.shape[0]:
                    for i, rows in enumerate(leaf_rows):
                        leaf_idx[rows] = i
                    update = leaf_values.predict(leaf_idx, Z, clip=False)
                else:
                    leaf_idx[:] = tree.apply(X_raw)
                    # Unsampled rows may lie outside the fitted leaf's z-range;
                    # apply the same extrapolation guard prediction will use.
                    update = leaf_values.predict(leaf_idx, Z)
                F += p.learning_rate * update

            if evals and eval_metric is not None:
                with timed(profiler, "eval"):
                    for name, Xe, (ye, *we), Ze, Fe in evals:
                        Fe += p.learning_rate * leaf_values.predict(tree.apply(Xe), Ze)
                        # eval_set y is on the raw scale; un-standardize the
                        # std-space score before the metric (identity by default).
                        pred = self.objective.transform(self.target_loc_ + self.target_scale_ * Fe)
                        self.evals_result_[name][eval_metric.name].append(
                            eval_metric(ye, pred, *we)
                        )
                logger.log_round(it + 1, self.evals_result_)
                if p.early_stopping_rounds is not None:
                    # Monitor the first eval set, honoring the metric direction.
                    score = self.evals_result_[evals[0][0]][eval_metric.name][-1]
                    improved = eval_metric.improves(score, best_score)
                    if improved:
                        best_score = score
                        self.best_iteration_ = self.n_trees
                        self.best_score_ = score
                        rounds_since_best = 0
                    else:
                        rounds_since_best += 1
                        if rounds_since_best >= p.early_stopping_rounds:
                            logger.log_early_stop(
                                self.best_iteration_, self.evals_result_
                            )
                            break
        return self

    def _first_scores(self, dataset: RepLeafDataset) -> np.ndarray:
        shape = (dataset.n_rows, *np.shape(self.init_score_))
        scores = np.full(shape, self.init_score_, dtype=np.float64)
        return scores if dataset.start is None else scores + dataset.start

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict_raw(
        self, X_raw: np.ndarray, Z: np.ndarray | None, n_trees: int | None = None
    ) -> np.ndarray:
        """Raw scores. Uses the early-stopping best iteration by default."""
        if n_trees is None:
            n_trees = self.best_iteration_  # None -> all trees
        raw = predict_raw(
            self.trees_,
            self.leaf_values_,
            self.init_score_,
            self.params.learning_rate,
            X_raw,
            Z,
            n_trees=n_trees,
        )
        if self.linear_terms_ is not None:
            raw += self.linear_terms_.predict(X_raw, self.n_trees if n_trees is None else n_trees)
        # Identity by default; un-standardizes for robust objectives fit in
        # standardized target space (core/prediction.py stays pure for parity).
        return self.target_loc_ + self.target_scale_ * raw

    def feature_importance(
        self, n_features: int, importance_type: str = "gain"
    ) -> np.ndarray:
        """Per-feature importance aggregated over the predicting trees.

        Uses the first ``best_iteration_`` trees when early stopping was
        active — the same trees prediction uses.

        Args:
            importance_type: "gain" (total split gain) or "split" (number of
                times the feature was split on).
        """
        if importance_type not in ("gain", "split"):
            raise ValueError(
                f"importance_type must be 'gain' or 'split', got {importance_type!r}"
            )
        importance = np.zeros(n_features, dtype=np.float64)
        n_trees = self.n_trees if self.best_iteration_ is None else self.best_iteration_
        for tree in self.trees_[:n_trees]:
            tree.add_importance(importance, importance_type)
        return importance

    @property
    def n_trees(self) -> int:
        return len(self.trees_)
