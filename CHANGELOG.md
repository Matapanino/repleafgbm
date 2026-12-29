# Changelog

All notable changes to RepLeafGBM are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); from 1.0.0 the project
adheres to [Semantic Versioning](https://semver.org) for the public API defined
in [docs/adr/0003-api-stability.md](docs/adr/0003-api-stability.md).

## [Unreleased]

## [1.17.0] - 2026-12-29

Adds `RepLeafSurvival`, an experimental estimator for times that may be right-censored. The other
estimators keep their defaults, their predictions, and the format of their saved models.

### Added

- `RepLeafSurvival` (experimental): right-censored times with Cox's partial likelihood (Efron's
  treatment of ties, weights inside the risk sets), the metrics `cox_deviance` and `concordance`,
  and survival curves. Boosting starts from a linear Cox model (`linear_start=False` turns this
  off). See [docs/survival.md](docs/survival.md) and [ADR 0018](docs/adr/0018-censored-times.md).
  With `n_folds=4` the error was a little lower than that of CatBoost, XGBoost and scikit-survival,
  each with one split, on ten public tables that were not used for development ([numbers and
  limits](docs/survival.md#how-accurate-it-is)).
- `n_folds` for `RepLeafSurvival`: `fit` without an `eval_set` trains that many models, each of
  which leaves out another part of the rows for early stopping, and predicts with their mean.
  On 30 public tables this was better than one split, for three to four times the training time.
  Off by default. Such models are saved as one directory per fold model (format v12); all others
  keep their format.
- `time_varying` for `RepLeafSurvival`: a second score per row for effects that change over time,
  so that survival curves may cross. Together with `n_folds=4` it was a little better than one
  score on 30 public tables and on ten others, for two to five times the training time. Off by
  default; see [docs/survival.md](docs/survival.md#effects-that-change-over-time). Such models are
  saved in format v6.

### Changed

- A target with several columns that NumPy does not read as numbers is refused with a message that
  says what to do. Before, it failed later with a message about the number of rows, or, in a few
  shapes, was flattened into one column.

## [1.16.1] - 2026-12-29

Makes the Rust part available on Python 3.13 and later. Models and defaults are unchanged.

### Fixed

- `pip install repleafgbm-native` found no ready-made file on Python 3.13 and later, so it
  needed a Rust compiler or failed, and training used the slower NumPy code.
  `repleafgbm-native` 0.6.1 has one file per system that works on Python 3.10 and later.
- If `repleafgbm-native` is installed but cannot be loaded, `split_backend="auto"` now says
  so in a warning. Before, it used the slower NumPy code without a word.

## [1.16.0] - 2026-12-29

Adds a named setting, `from_preset("strong")`, that is about as accurate as CatBoost's
defaults in less time, and makes the experimental growth options faster together with
`repleafgbm-native` 0.6.0. Defaults are unchanged, and existing models predict as before.

### Added

- `RepLeafRegressor.from_preset("strong")` and `RepLeafClassifier.from_preset("strong")`
  provide tree settings for single-target CPU fits. On 91 public tables the test loss was
  6% lower on average than with the constructor's defaults, for 2.2 times the training time;
  see [docs/design.md](docs/design.md#the-strong-preset). Explicit keywords override
  the preset. Constructor defaults stay the same.

### Changed

- The Rust backend grows whole trees for `grow_policy="symmetric"` and `"oblivious"` in one
  call, takes the steps of `linear_steps` in one call, and bins the columns of `split_pairs`
  faster. On made-up tables of 600 to 10,000 rows and one thread, a round with all four
  experimental growth options takes about half the time it took on small tables, 75% to 83%
  on wide numerical ones, and a quarter on one with only categorical columns. Lines, trees,
  and predictions are bit for bit the same. Needs `repleafgbm-native` 0.6.0; with an older
  one the Python code runs as before.
- Pandas categorical columns are mapped once per label instead of once per row.

### Fixed

- Saved files of the same fit no longer differ in the sign of a threshold at zero.

## [1.15.1] - 2026-12-27

Fixes categorical columns that were silently ignored, and makes the experimental growth
options faster together with `repleafgbm-native` 0.5.0. If you train on pandas categoricals
with integer or date labels and missing rows, upgrade and retrain. All other
models predict as before.

### Changed

- The Rust backend now has kernels for the split search of `grow_policy="symmetric"` and
  `"oblivious"` and for binning the columns of `split_pairs`. On made-up tables of 6,000 to
  10,000 rows, a round with all four experimental growth options takes 45% of the time it
  took on one thread, and 27% to 37% on four. Thresholds, trees, and predictions are bit for
  bit the same. Needs `repleafgbm-native` 0.5.0; with an older one the NumPy code runs as
  before.

### Fixed

- A missing row in a pandas categorical column with integer labels no longer makes
  every row count as missing, in training, validation, and prediction; nor does one in a
  column of dates. Retrain models that were fitted on such a column: they did not see it.
  A saved model that used it in `frequency_encoded_features` holds labels like `"1.0"` for
  `1`; these no longer match, and a warning now says so.
- Pair columns no longer hold -0.0. Next to 0.0 it made the sign of a threshold at zero
  random, so two equal fits could save files that differ in that sign. Predictions were and
  are the same.

## [1.15.0] - 2026-12-26

Adds training on all rows after early stopping, four experimental ways to grow stronger
models, faster binning, and bug fixes. Defaults are unchanged, and models that use none of
the new pair columns or straight-line steps keep format v9. The optional
`repleafgbm-native` extension stays at 0.4.0.

### Added

- Experimental `split_pairs` and `split_pair_keep`: trees may also split on the
  difference, product, ratio, or a weighted sum of two raw numerical features
  ([ADR 0014](docs/adr/0014-split-pairs.md)). Off by default. Models that use a
  pair column are saved in format v10; all other models keep their format.
- Experimental `grow_policy="oblivious"`: one shared split per level, like
  `"symmetric"`, but a node that cannot take the split skips the level instead of
  vetoing it ([ADR 0015](docs/adr/0015-oblivious-growth.md)).
- Experimental `level_cat_subsets` for `grow_policy="symmetric"` and `"oblivious"`: a
  level may split a categorical feature into two sets of categories, chosen once and
  shared by all its nodes, instead of cutting the category codes in order
  ([ADR 0016](docs/adr/0016-level-category-sets.md)). Off by default; the model
  format is unchanged.
- Experimental `linear_steps`: small straight-line steps on single numerical columns
  before each tree, so that trees need not build straight effects out of splits
  ([ADR 0017](docs/adr/0017-linear-steps.md)). Off by default. Regression with one
  target and binary classification only; needs row sampling. Models that use it are
  saved in format v11; all other models keep their format.
- The four options above together lowered the test loss by 7.9% on average against the
  defaults on 72 public tables (95% interval 4.0 to 11.7; median 3.3%; better on 64 of
  72). Training takes about ten times as long, and the options were developed on the same
  tables, so expect less on new data. The exact setting is in
  [docs/design.md](docs/design.md#the-experimental-growth-options-together).
- `refit_factor` (default `None`, no change). After early stopping, the model is
  trained again on the training rows and the first `eval_set` together, for
  `refit_factor * best_iteration_` rounds. On 35 public tables `refit_factor=1.2`
  lowered the test loss by 5.3% on average (95% interval 2.3 to 8.1; median 2.0%;
  better on 30 of 35). Training takes about twice as long.

### Changed

- Binning is faster: on one thread, a column of 10,000 or more distinct values takes about
  a third to a half of the time it took. The thresholds, the bins, and the models are bit
  for bit the same. Whole fits gain about a tenth on a table of 5,000 rows, and nothing
  measurable on 100,000 rows, where binning already ran in parallel.

### Fixed

- One infinite value in a DataFrame turned every prediction into NaN, with nothing but a
  NumPy warning, for all leaf models except `"constant"`. It now counts as missing in the
  leaves; the trees still route it as a very large or small number. Arrays with infinite
  values are refused, as before.
- Building a dataset from a DataFrame looked up all column labels again for every column. A
  frame with 5,000 columns now takes a fraction of a second instead of 11 seconds.
- `save_model` raised a `TypeError` when a parameter was a NumPy scalar such as
  `np.int64(100)`, which search tools often pass.
- A model fitted with the Rust backend kept two binned copies of the training data in
  memory for as long as it lived. With `refit_factor`, the matrices of the first
  training are now freed before the second starts.
- `booster_.params` of a loaded model showed the default `grow_policy`, `cat_smooth`,
  `min_data_per_group`, and `max_cat_threshold` instead of the ones used. Predictions
  and the estimator's own parameters were right.
- `fit` no longer changes the `RepLeafDataset` it is given. With
  `objective="huber"` or `"quantile"` it replaced the target by its standardized
  version, so a second fit on the same dataset learned, and predicted, the
  standardized values, and an `eval_set` holding the training dataset was scored
  on the wrong scale. A `sample_weight` passed to `fit` also stayed on the
  dataset. Arrays and DataFrames were not affected.
- Rows with `sample_weight=0` no longer switch off linear leaves. With
  `leaf_model="adaptive"`, a leaf that held one such row always fell back to a
  constant.
- Early stopping no longer settles on the first round when the metric is NaN
  there. Any later number now counts as better than NaN.
- Predicting now warns when a categorical value was not seen in training but is
  the same number as a category that was: a column trained as `True`/`False` and
  passed as `1`/`0`, or trained as `1` and passed as `1.0`. Categories are matched
  by their text, so such rows counted as missing without a word. Predictions are
  unchanged.
- `cat_smooth=0` no longer stops training with a Rust panic when every row of a
  category has weight 0.
- `max_cat_threshold=0` turns categorical subset splits off in the NumPy backend
  too, as it did in the Rust backend, instead of raising an error.

### Documentation

- `min_data_per_group` was described as having LightGBM's semantics. It is
  stricter: every single category needs that many rows in the node. The docs now
  say so and suggest `min_data_per_group=10` for small tables with categorical
  columns. No behaviour changes.

## [1.14.1] - 2026-12-24

Bug-fix release. Public API, defaults, and model format v9 are unchanged. The
optional `repleafgbm-native` extension stays at 0.4.0.

### Fixed

- A numerical feature with no value at all in the training data made every
  linear-leaf prediction NaN (encoders `identity`, `cross`, `torch_mlp`), and with
  the Rust backend and a categorical feature training could abort. Such a column
  is now ignored by the leaf models.

## [1.14.0] - 2026-10-24

Removal release: the experimental `leaf_model="select"` and the six
experimental space encoders added in 1.13.0 are removed after the S6E10
MatGBM wave-4 experiments (ADR 0012, ADR 0013). They were Experimental (not
SemVer-gated), so this is a minor release with no deprecation cycle; the
stable API, defaults, and model format v9 are unchanged. Models saved by
1.13.x that used a removed feature do not load in 1.14.0. The optional
`repleafgbm-native` extension moves from 0.3.1 to 0.4.0 (the
`leaf_select_stats` kernel is removed); 1.14.0 works with either native
build, and 1.13.x falls back to NumPy on 0.4.0.

### Removed

- Removed the experimental `leaf_model="select"` (`SelectLeafModel`) and its
  fitted `expert_selection_counts_` / `expert_selection_fraction_` attributes
  ([ADR 0012](docs/adr/0012-remove-leaf-select.md)). In the S6E10 MatGBM
  experiments (wave 4, 5 folds) it lost to fixed `embedded_linear` expert
  blocks on every fold (mean AUC −0.000722 against the 0.000128 bar). Passing
  `leaf_model="select"` now raises a `ValueError` naming the replacement
  (`embedded_linear` with fixed `leaf_experts`, or `adaptive`); loading a model
  saved with `leaf_model="select"` via `save_model` raises a `ValueError` that
  points to repleafgbm 1.13.x (a pickled 1.13.x `select` estimator still
  predicts but cannot be refit). It was Experimental (not SemVer-gated), so
  there is no deprecation cycle.
- Removed the `leaf_select_stats` fast path from the optional
  `repleafgbm-native` extension. repleafgbm 1.13.x checks for it with
  `hasattr` and falls back to NumPy, so it keeps working with the new native
  build.
- Removed the `select` null-calibration experiment script and the
  select-statistics benchmark; the 1.13.0 calibration report stays in
  `experiments/results/` as history.
- Removed the experimental space encoders `pca`, `quantile`, `spline`, `rff`,
  `row_stats`, and `prototype` (`PCAEncoder`, `QuantileEncoder`,
  `SplineEncoder`, `RandomFourierEncoder`, `RowStatsEncoder`,
  `PrototypeDistanceEncoder`) added in 1.13.0
  ([ADR 0013](docs/adr/0013-remove-space-encoders.md)). In the S6E10 MatGBM
  wave-4 encoder screen (5 folds, one arm per encoder) none beat constant
  leaves by the 0.000128 bar: `spline` lost on every fold (mean AUC
  −0.000364) and the other five stayed within the bar. Naming one now raises a
  `ValueError` that lists the remaining encoders; loading a `save_model`
  directory that used one raises a `ValueError` that points to repleafgbm
  1.13.x (a pickled 1.13.x estimator holding one no longer unpickles). They
  were Experimental (not SemVer-gated), so there is no deprecation cycle. The
  `"quantile"` regression objective is unaffected.

## [1.13.0] - 2026-10-23

Feature release: experimental leaf-only features, named frozen expert bundles,
per-leaf expert selection, fold-safe target encoding, and a NumPy-only space
encoder bank. Existing defaults are unchanged, and model format v9 is written
only when leaf-only metadata or expert bundles are used. The optional
`repleafgbm-native` extension moves from 0.3.0 to 0.3.1.

### Added

- Added `repleafgbm-native` 0.3.1 with an optional rayon-parallel fused
  `leaf_select_stats` fast path for per-block ridge and weighted-LOO selection.
- Added `leaf_only_features`, named frozen `leaf_experts`, the fold-safe
  `BaseEncoder.fit_transform_train` hook, and `leaf_model="select"` with
  per-leaf weighted-LOO expert diagnostics. Models using leaf-only metadata or
  bundles write format v9; unaffected configurations retain older formats.
  The public `encoder="identity"` default is preserved; `leaf_experts` takes
  precedence over that exact default, while non-default encoder settings remain
  mutually exclusive.
- Added the NumPy-only `target_encoding` expert with seeded K-fold OOF training
  values, exact/round/quantile-bin scales, weighted empirical-Bayes smoothing,
  optional count features, rare-key backoff, and recursive save/load support.
- Add CPU-only NumPy space encoders `pca`, `quantile`, `spline`, `rff`,
  `row_stats`, and `prototype`, with deterministic seeded fitting and
  array-only save/load state; defaults are chosen and unbenchmarked.

## [1.12.0] - 2026-09-12

Feature release: explicit learned-leaf dimensionality control, routed numeric
encoders, and deterministic LightGBM-style row/column sampling. Defaults keep
1.11 behavior. The optional `repleafgbm-native` extension is unchanged at
0.3.0.

### Added
- Explicit learned-leaf dimensionality controls on both estimators:
  `leaf_reduction={"random_projection", "target_correlation", "none"}` keeps
  the existing seeded projection as the compatibility default while allowing
  supervised frozen reduction or a deliberately uncapped embedding. Fitted
  input/output dimensions, the applied policy, and linear-leaf fraction are
  inspectable attributes.
- Composable `column_subset` encoder for applying PLR or another registered
  encoder to selected positions in the numerical-feature block.
- LightGBM-style deterministic sampling controls on both estimators:
  `subsample` plus `subsample_freq` for periodically refreshed row subsets,
  and `colsample_bytree` for a fresh raw-feature subset per tree. Unsampled
  rows are excluded from split histograms and leaf fits, `min_samples_leaf`
  counts sampled rows, and fitted boosters expose compact row-count/fingerprint
  and feature-index diagnostics.

### Serialization
- Model format v8 is written only for routed or target-correlation encoder
  configs; the recursive config/state round-trips, versions 1–7 remain
  readable, and unaffected models retain their older written format.
- Sampling hyperparameters round-trip in the existing model config. No format
  bump is needed: the layout is unchanged and older saved configs load with
  disabled-sampling defaults.

### Documentation
- Added S6E9-scale profiling at 130k rows × 151 columns. Across three 50-round
  Rust runs, median wall time was 8.2972 seconds (0.16594 s/round); histogram
  construction, split scan, and one-time binning were the top three phases.

## [1.11.0] - 2026-07-07

Feature release: a one-switch GPU opt-in (`device="cuda"`), a self-hosted
coverage badge, and honest roadmap closure for the scale-out and
encoder-evolution tracks. The optional `repleafgbm-native` extension is
unchanged (still 0.3.0).

### Added
- **`device` parameter** (`"cpu"` default / `"cuda"`) on `RepLeafRegressor` /
  `RepLeafClassifier` (ADR 0007): a thin macro over the existing knobs —
  `device="cuda"` resolves `split_backend="auto"` to `"cuda"` (GPU histograms
  + split scan + device leaf fit) and moves a named `torch_*` encoder's
  pretraining to the GPU when `encoder_params` does not pin a device.
  Explicitly set values always win; there is deliberately no `"auto"` device
  (GPU stays an explicit opt-in); CuPy/GPU absent raises the existing clear
  `ImportError`; prediction stays on the CPU. No new execution paths and no
  serialization format change. T4-validated: 51 parity tests pass and the
  macro is bitwise-equal to spelling `split_backend="cuda"` out.
- **Coverage badge**, self-hosted: the docs workflow runs the suite with
  coverage (94% at release) and ships a shields.io endpoint `coverage.json`
  with the GitHub Pages site; the README badge reads it. No external service
  or token (Codecov deliberately not adopted).

### Documentation
- Roadmap honesty pass: `device="cuda"` marked shipped; the stale "GPU leaf
  fitting (C1) deferred" line corrected (it shipped in v1.10.x); multi-GPU /
  distributed / out-of-core explicitly **deferred pending demand evidence**;
  the encoder-evolution track put **on hold** with the accumulated evidence
  and an explicit resume condition; the Windows/macOS docs/torch source-build
  smoke closed as not adopted.
- ADR number collision fixed: the second "ADR 0004" (weighting/metric
  separation) is now ADR 0008; `docs/api_freeze.md`'s stale
  `format_version = 6` corrected to 7.

## [1.10.1] - 2026-07-07

Performance patch: the CUDA device leaf-fit statistics introduced in 1.10.0 now
cover the two remaining leaf-fit paths — pooled multiclass and shared-routing
multi-output vector leaves. No API changes and no numeric-contract changes; the
optional `repleafgbm-native` extension is unchanged (still 0.3.0).

### Performance
- **Device leaf-fit statistics for pooled multiclass**
  (`split_backend="cuda"`): `leaf_fit_stats_mc` gathers each row's class column
  on device (`grad[order, leaf_class[seg]]`) and reuses the shared scalar stats
  core; the float64 ridge solve + shared-leverage LOO gate stay on the host,
  preserving the exact native `leaf_linear_stats_mc` contract. T4: multiclass
  K=5, 30k x 200f = 1.14x fit (-12.3%, 5/5) vs the pooled native Rust baseline;
  prediction parity 50/50.
- **Device leaf-fit statistics for multi-output vector leaves**: the shared
  hessian-column invariant collapses the per-output Newton cross terms to pure
  gradient sums, so the device returns `C = -Z'G` and the host assembles the
  centered K-column system in float64. T4: wide MO5 30k x 200f emb200 = 1.26x
  (-20.6%, 5/5). The vector path gets its own device crossover
  `_GPU_LEAF_FIT_MIN_CELLS_VECTOR = 4e6` (narrow cases stay on the fast native
  path); the `REPLEAFGBM_CUDA_LEAF_FIT[_MIN_CELLS]` kill switches/overrides
  apply to both paths unchanged.

## [1.10.0] - 2026-07-05

Feature + performance + evidence release: training verbosity, scale-consistent
robust objectives (a behavior change for `huber`/`quantile`), a substantially
faster leaf-fit path on both CPU (wide embeddings 1.62x) and GPU (device leaf-fit
statistics 1.72x wide + leafwise batched scans), and a 10-seed production rerun of
the fair Grinsztajn leaderboard backing every published number. Model format gains
a backward-compatible v7 (bump-on-use for robust-objective models); all v3-v6
models load bit-for-bit. The optional `repleafgbm-native` extension is unchanged
(still 0.3.0).

### Added
- **`verbose` parameter on the estimators**: `verbose=N` prints eval_set scores
  to stdout every N boosting rounds in the familiar GBM-CLI format
  (`[10]  valid_0's rmse: 0.123456`), plus a best-iteration line when early
  stopping triggers. Works identically for scalar, multiclass, and multi-output
  boosting. Default `verbose=0` keeps training silent; without an eval_set
  there is nothing to report, so training stays silent for any value.

### Changed
- **Robust regression objectives (`huber`, `quantile`) now auto-standardize the
  target per output** (median / 1.4826·MAD) before boosting, and un-standardize
  predictions + eval metrics. This fixes a scale bug: a fixed `delta=1` / unit
  quantile step under-fit large-scale targets (per-output σ in the hundreds — e.g.
  the Mulan multi-target sets), so robust objectives could lose to squared error
  even on clean data. They are now a consistent win under contamination across
  target scales (diagnosis:
  `experiments/results/2026-06-29-robust-delta-diagnosis.md`). **Behavior change:**
  `objective="huber"/"quantile"` and `Huber(delta=...)` / `Quantile(alpha=...)`
  now produce different (improved) predictions, and `delta` is effectively in
  robust-σ units. `squared_error` (default), `poisson`, and classification are
  unchanged. See `docs/proposals/robust-target-standardization.md`.

### Serialization
- **Model format → v7** (bump-on-use): models carrying a non-identity target
  transform (the robust regression objectives above) persist per-output
  `target_loc`/`target_scale` in `tree_ensemble.json`. Squared-error / multiclass
  / multi-output-squared models keep writing v3/v5/v6, and all v3–v6 models load
  bit-for-bit (identity transform). Backward-compatible read; minor version bump.

### Performance
- **Leafwise children-pair batched CUDA scan (Task B).** The leafwise grower
  (the default `grow_policy`) scans the two children of each heap expansion in
  one batched device call instead of one launch per child — attacking the
  32.2% split_scan share measured on leafwise CUDA fits (the depthwise A/B put
  per-node device-scan launch overhead at ~89%). On by default for
  `split_backend="cuda"`; `REPLEAFGBM_CUDA_LEAFWISE_BATCH=0` is the kill
  switch. Heap tie-breaking and candidate order are preserved exactly: host
  NumPy/Rust trees are bitwise-identical (tested on tie-heavy data).
- **Device leaf-fit statistics for `split_backend="cuda"` (GPU leaf ridge,
  roadmap Phase 4.3).** Scalar leaf fitting — measured at 65-73% of CUDA fit
  time once the split scans went on-device — now computes its per-leaf weighted
  Gram stacks, gradient projections, and z-range guards on the GPU
  (`CudaSplitBackend.leaf_fit_stats`); the embedding matrix uploads once per fit
  (identity-cached). Centering, the ridge solve, and the adaptive LOO gate stay
  host float64 (the same assembly code as the native path), so parity is
  allclose + quality-equivalent per ADR 0005. On by default with an adaptive
  work crossover (`REPLEAFGBM_CUDA_LEAF_FIT_MIN_CELLS`, provisional default 1e6
  cells pending the T4 sweep); `REPLEAFGBM_CUDA_LEAF_FIT=0` is the kill switch.
  `leaf_fit_precision="float32_gram"` narrows the two large device reductions to
  float32. Multiclass-pooled and multi-output vector leaves still fit on the
  host (follow-up). NumPy/Rust paths untouched.
- **Wide-embedding scalar leaf fits (float64) stay native up to 256 dims** (gate
  raised from 128; `_NATIVE_STATS_MAX_DIM_SCALAR_F64`). An interleaved A/B probe
  showed the rayon `leaf_linear_stats` kernel beats the per-leaf BLAS Gram loop at
  every width to 256 in both threading regimes (small per-leaf GEMMs thread
  pathologically inside BLAS): end-to-end wide fit (60k rows, 200-dim identity
  embedding) is **1.62x faster** with default BLAS threading / 1.47x with
  OMP_NUM_THREADS=1. The `leaf_fit_precision="float32_gram"` opt-in keeps its BLAS
  path above 128 dims (that is where its float32 reductions apply), and the
  pooled-multiclass kernel keeps the 128 gate; wide multiclass fallbacks now take
  the native scalar path per class. Same allclose-vs-BLAS parity class as the
  earlier 64→128 raise (docs/perf-notes/experiment-log.md iter 011).

## [1.9.0] - 2026-06-25

Performance release: faster wide-embedding leaf fitting on the CPU path and a faster
CUDA training path, plus a new opt-in precision knob. No public API break, no
leaf-math change on the default path, model format unchanged (still v6) — existing
models load and predict identically. The optional `repleafgbm-native` extension is
unchanged (still 0.3.0).

### Added
- **`leaf_fit_precision` constructor param** (`"float64"` default | `"float32_gram"`)
  on `RepLeafRegressor` / `RepLeafClassifier` — an opt-in knob that accumulates the
  two large wide-embedding (emb>128) per-leaf reductions (the weighted Gram and the
  gradient/target projection) in float32 while the centering and the ridge solve stay
  float64. Covers both scalar leaves and shared-routing multi-output **vector** leaves
  (`core.multioutput.fit_vector_leaves`). ~1.18x faster wide scalar fit and ~5.5%
  faster wide (emb=256) multi-output fit, quality-equivalent (allclose, not bitwise —
  near-tied leaf-gate decisions can flip). The default `"float64"` path is
  byte-identical and remains the bitwise NumPy<->Rust parity path.
- **Node-batched CUDA depthwise split scan** (`split_backend="cuda"`,
  `grow_policy="depthwise"`, scalar targets) — the grower scans a whole level's M
  frontier histograms in one device kernel launch instead of one call per node,
  amortizing the launch that dominates the GPU scan. **On by default**; set the
  private `REPLEAFGBM_CUDA_BATCHED_SCAN=0` as a kill switch. The host NumPy/Rust path
  is bitwise-identical (the batched scan loops the per-node scan there); only the
  device launch count changes. T4: split_scan 5-9x, whole depthwise fit 1.9-3.9x,
  quality-equivalent
  (`experiments/results/2026-06-25-batched-scan-ab.md`,
  `experiments/results/2026-06-25-batched-scan-default-on.md`).

### Performance
- **Native leaf-fit gate raised 64 -> 128** (`_NATIVE_STATS_MAX_DIM`). The rayon
  native `leaf_linear_stats` now handles embeddings up to 128 dims (the per-leaf BLAS
  Gram only wins past 128, the measured crossover), giving **1.65x fit at emb=128** —
  default path, float64, quality-identical. (`leaf_fit_precision="float32_gram"` now
  applies only to the emb>128 BLAS path.)
- **Device-resident multi-output CUDA split scan.** The K per-output histograms stay
  resident on the GPU and the summed-gain scan runs on-device (was host stack + host
  scan), returning only the winning split — ~2.95x wide-200f multi-output fit (device
  scan off->on) on a T4. The host NumPy/Rust defaults reproduce the prior behavior
  bitwise; `REPLEAFGBM_CUDA_MO_DEVICE_SCAN=0` is a kill switch.

## [1.8.0] - 2026-06-24

Performance + tree-growth release. The CPU training and prediction paths are
substantially faster — Rust now owns histogram construction, leaf statistics, row
partitioning, and tree routing — and a new `grow_policy` adds depthwise and
symmetric (oblivious) growth alongside the leafwise default. No public API break,
no leaf-math change, model format unchanged (still v6); existing models load and
predict identically. The optional `repleafgbm-native` extension is bumped
0.1.0 → 0.3.0 (new `partition_rows` and `apply_tree` symbols plus the rayon
histogram/leaf and fused predict kernels); it stays optional and feature-detected,
so pure-NumPy installs are unaffected and older extensions fall back gracefully.

### Added
- **`grow_policy` {leafwise, depthwise, symmetric}** (#27, ADR 0006) — choose how
  each tree expands. `leafwise` (default) is the unchanged best-gain-first heap;
  `depthwise` is XGBoost-style level-order growth to `max_depth`; `symmetric` is
  CatBoost-style oblivious growth (one shared split per level, chosen by the
  summed per-node Newton gain). `depthwise`/`symmetric` require `max_depth >= 1`;
  `symmetric` is numeric/scalar-only in v0. The level scan is host-side NumPy
  shared by both backends, so NumPy↔Rust parity is automatic with no model-format
  bump. Default stays `leafwise` pending a real-data comparison
  (`experiments/results/2026-06-23-grow-policy-verdict.md`).
- **`leaf_model="adaptive"`** (#28, experimental) — a per-leaf gate that keeps the
  embedded-linear ridge leaf only when it beats a constant leaf in weighted
  leave-one-out error, else falls back to a constant. Default stays
  `embedded_linear`; host-side only, no format bump. Experimental: the real-data
  gain is within seed noise (a robust per-leaf hedge, not a separated accuracy win).
- **`benchmarks/predict_profile.py`** (#31) — decomposes `predict` into routing
  (`Tree.apply`) vs leaf-eval (`LeafValues.predict`) across rows/trees/classes/
  leaf_model plus a categorical/missing case, with a CPU-safe smoke test. The
  evidence that grounded the native router below
  (`experiments/results/2026-06-24-prediction-traversal-bench.md`).

### Performance
- **Native tree routing** — `apply_tree` (#32): `Tree.apply` now routes per row in
  Rust (one rayon pass of root→leaf descents) when the extension is built, with
  the NumPy path as fallback. Numeric, missing-value direction (incl. external
  `default_left=False`), and categorical subset splits, at exact leaf-id parity.
  Routing 7.8–13.0× faster; end-to-end predict 3.3–9.6× (largest for constant
  leaves and multiclass; embedded_linear is Amdahl-capped by the already-native
  leaf-eval). `experiments/results/2026-06-24-native-routing-apply-tree.md`.
- **Native row partitioning** — `partition_rows` (#30): a fused single-pass Rust
  kernel replaces NumPy's multi-pass boolean-index partition; multiclass fit −12%
  (medium 100k×100) / −9% (large 500k×200), index-identical.
- **Multiclass leaf pooling + fused predict kernel** (#26) — cross-K leaf pooling
  for one parallel leaf-fit pass and a fused `predict_linear`: multiclass fit −17%
  and prediction/eval −85%, bitwise-identical.
- **Rayon leaf-fit** (#24) — leaf-parallel `leaf_linear_stats` (across leaves, not
  threading BLAS) with the native fast-path gate widened to emb=64: pooled fit
  −25.8% on medium emb=64.
- **Thread-pool binning** (#25) — feature-parallel binning: fit +24% (large) /
  +16–18% (medium).
- **Rayon histogram** (#23) — feature-parallel, feature-major `build_histograms`:
  2.2× single-output / 1.7× multiclass, bitwise-identical to the serial scan.
- **CUDA split-scan profiling harness** — a private `REPLEAFGBM_CUDA_SCAN_MIN_CELLS`
  override and benchmark scan-threshold sweeps; the default threshold is unchanged.

### Internal
- `repleafgbm-native` 0.1.0 → 0.3.0: adds `partition_rows`, `apply_tree`, the rayon
  feature-parallel `build_histograms`, leaf-parallel `leaf_linear_stats` /
  `leaf_linear_stats_mc`, and the fused `predict_linear`. Optional and
  feature-detected — pure-NumPy installs and older extensions fall back to the
  NumPy reference paths.

## [1.7.0] - 2026-06-19

### Added
- **Internal per-phase profiler** (`repleafgbm.core.profiling`) — fills the
  `benchmarks/gpu_profile.py` `phase_seconds` field (`docs/gpu_roadmap.md` Phase
  0). Off by default and **not** part of the public API: set the
  `REPLEAFGBM_PROFILE` environment variable to build a `PhaseProfiler` for one
  fit/predict, threaded through the splitter and booster, and read the breakdown
  (preprocessing, encoder, binning, histogram, split scan, partition, leaf fit,
  eval, predict) off the fitted estimator's `phase_seconds_` attribute. When
  unset, every record site is a single `is None` branch — no clock reads — so the
  default training/prediction path, model format (still v6), and NumPy/Rust/CUDA
  parity are unchanged. `gpu_profile.py` enables it around its timed fit/predict
  and writes the breakdown into the JSONL row (and the `summary.md` table).

## [1.6.0] - 2026-06-18

GPU/native acceleration **measurement** release: a benchmark/profiling harness
and CUDA transfer counters that quantify where the GPU path spends its
host↔device traffic, so later kernel work is evidence-driven. Pure additions —
no kernel, default, leaf math, model format (still v6), or NumPy/Rust/CUDA
parity change; existing models load and predict bit-for-bit identically.

### Added
- **`benchmarks/gpu_profile.py`** — single-case benchmark runner that appends a
  JSONL row (timings, quality, peak host RSS via stdlib `resource`, peak GPU
  pool bytes, per-fit `transfer_bytes`, environment) and regenerates a
  `summary.md`. Reuses the synthetic signal / argparse helpers in
  `benchmarks/common.py`; `numpy`/`rust` backends run on CPU, `cuda` on a GPU.
  `--size {small,medium,large}`, `--task {regression,binary,multiclass}`, and a
  `--parity` twin check. `phase_seconds` is reserved but emitted empty
  (per-phase core timers deferred to keep the boosting loop untouched).
- **CUDA backend transfer counters.** `CudaSplitBackend` now tracks per-fit H2D
  upload bytes (binned, rows, grad/hess), small-scan histogram copy-back,
  categorical-slice copy-back, and the winning-split scalar copy-back, exposed
  via `get_transfer_stats()` / `reset_transfer_stats()`. Counters are private
  integer adds at the existing transfer points — no kernel or `BaseSplitBackend`
  contract change, and the numpy/rust paths are untouched.
- **`Booster.split_backend_`** (also on `MulticlassBooster` /
  `MultiOutputBooster`) — a runtime-only introspection handle to the split
  backend a fit used, so profilers can read the CUDA counters after an
  end-to-end fit. Never serialized; `None` on reloaded models and the
  frozen-route replay path.
- **GPU acceleration audit + roadmap** (`docs/gpu_audit.md`,
  `docs/gpu_roadmap.md`, `benchmarks/README_gpu.md`) and a Colab loop extension:
  `scripts/colab_remote_test.py` runs a `gpu_profile` smoke and appends a
  transfer-counter table to the parity report; `scripts/colab_gpu_test.sh` pulls
  the JSONL back.

### Validated
- Tesla T4 (`experiments/results/2026-06-18-cuda-parity.md`): parity suite green
  (15 tests inc. the new counters); histogram micro-bench 49× vs NumPy;
  end-to-end 1.39× (narrow 100k×30) / 2.22× (wide 50k×200). The counters confirm
  the audit's headline finding — the per-node grad/hess host gather is the
  dominant remaining H2D upload (≈37–61 MB/fit, ≫ the once-cached binned matrix),
  the target of the next optimization (device-resident grad/hess).

## [1.5.0] - 2026-06-17

Multi-output robust objectives and opt-in GPU encoder pretraining. Both are
backward-compatible additions — the defaults (squared-error multi-output,
CPU pretraining, `identity` encoder), the leaf math, the model format, and
NumPy/Rust/CUDA parity are unchanged; existing models load and predict
bit-for-bit identically.

### Added
- **Multi-output Huber and quantile losses.** `RepLeafRegressor` with a 2-D `y`
  now accepts `objective="huber"`/`"quantile"` (or instances like
  `Quantile(alpha=0.9)`) in addition to squared error, closing the Phase 22
  "squared-error only" limitation. Because these losses keep a constant Hessian
  (`h = 1`), the shared-Gram vector-leaf solve and the multi-output split scan
  are reused unchanged — only the gradient (clipped / pinball residual) and the
  per-output init score (median / alpha-quantile) differ (docs/math.md).
  `objective="poisson"` stays rejected for multi-output (non-constant Hessian).
  New `MultiOutputHuber` / `MultiOutputQuantile` objectives; serialization
  (format v6, unchanged) reconstructs the loss by name on load.
- **Opt-in GPU pretraining for learned encoders.** The torch encoders
  (`torch_periodic`, `torch_plr`, `torch_periodic_plr`, `torch_mlp`) take a
  `device` knob (`"cpu"` default, `"cuda"`, `"auto"`) via `encoder_params`.
  Only the one-time pretraining `fit` uses the device; `transform`/serialization
  stay NumPy (no torch at predict). All random draws use a CPU generator, so the
  stream is device-independent and `device="cpu"` reproduces prior pretraining
  **byte-for-byte**; GPU is allclose-only (CPU stays the deterministic default),
  validated on the Colab loop (docs/cuda.md).
- **`experiments/multioutput_real_and_robust.py`** — real multi-output
  validation (OpenML energy-efficiency) plus a robustness study. Under 8%
  heavy-tailed contamination of the training targets, huber (real RMSE 2.22,
  r² 0.94) and quantile (3.87) decisively beat squared error (12.49, r² −0.77);
  RepLeaf multi-output beats a per-output LightGBM reference (1.32 vs 1.71) and
  the `(n, K)` vector-pretraining before/after gap is seed noise on real data.

### Changed
- Multi-output robust-loss support documented in the `RepLeafRegressor`
  docstring, `docs/roadmap.md` (Phase 31), and `docs/math.md` (the
  constant-Hessian family); NumPy↔Rust parity extended to the new objectives.

## [1.4.0] - 2026-06-17

Vector `(n, K)` encoder pretraining target: learned encoders now pretrain
*supervised* on multiclass and multi-output targets, closing the scalar-target
limitation noted in 1.3.0. Opt-in and backwards-compatible — the default encoder
(`identity`), the leaf math, the model format, and NumPy/Rust/CUDA parity are
unchanged; scalar (regression / binary / single-output) pretraining is
**bit-for-bit identical**.

### Changed
- **Learned-encoder pretraining generalized to an `(n, K)` target.** For 3+
  classes and multi-output regression, `_pretrain_target` now returns the
  negative-gradient residual *matrix* at the initial score (`onehot -
  softmax(F0)` for multiclass, `Y - mean` for multi-output) and the throwaway
  pretraining head emits `K` outputs (per-output standardization, loss averaged
  over rows and outputs; docs/math.md). Previously these encoders fit
  *unsupervised* because the residual is a matrix. torch is still needed only at
  fit time — `transform` and serialization stay NumPy, and saved models load and
  predict without torch.
  - Consequence: a `torch_*` encoder chosen for a multiclass / multi-output
    model now **requires torch at fit** (it pretrains) rather than silently
    fitting unsupervised.
  - Scalar targets are unchanged: `weight=None` / `K=1` reproduces the prior
    pretraining bit-for-bit.

### Added
- **`experiments/vector_target_pretraining.py`** — before/after study isolating
  the vector-target change on real OpenML multiclass (`wine`, `vehicle`) and a
  synthetic multi-output target (seeds ≥ 5, mean ± std). On the
  encoder-favorable multi-output target it is a clear win (`torch_periodic_plr`
  RMSE 0.51 → 0.41, best overall); on the small real multiclass sets the gain is
  within seed noise.
- `benchmarks/trainable_embeddings.py` summary now reports **mean ± std** over
  seeds.

### Notes
- No default changed; `repleafgbm-native` is unchanged (no Rust changes).

## [1.3.0] - 2026-06-17

Trainable-embeddings track: a new learned encoder and weighted encoder
pretraining. Opt-in and backwards-compatible — the default encoder
(`identity`), the leaf math, the model format, and NumPy/Rust/CUDA parity are
all unchanged.

### Added
- **`torch_periodic_plr` encoder** (optional `[torch]` extra): the full rtdl
  *PeriodicEmbeddings* (Gorishniy et al. 2022) — learned periodic features
  followed by a per-feature linear map + ReLU, supervised-pretrained on the
  initial Newton residual and then frozen to NumPy. torch is needed only at fit
  time; `transform` and serialization stay NumPy. Complements `torch_plr`
  (= rtdl *PiecewiseLinearEmbeddings*) and `torch_periodic` (= lite
  *PeriodicEmbeddings*).
- **Trainable-embeddings benchmark harness**:
  `benchmarks/trainable_embeddings.py` (CPU `--quick` + full run) and a Colab
  driver (`scripts/colab_trainable_embeddings.{py,sh}`) comparing the encoder
  families and optional external GBMs across regression/binary/multiclass.

### Changed
- **Learned-encoder pretraining now honors `sample_weight`/`class_weight`**: the
  pretraining target is taken at the *weighted* initial score and the
  pretraining loss is per-row weighted, so a weighted fit with a `torch_*`
  encoder now produces a (correctly) different frozen encoder than before.
  Unweighted fits are **bit-for-bit unchanged**; the fixed encoders
  (`identity`/`plr`/`periodic`/`cross`) and the model format are unaffected.

### Notes
- Learned-encoder pretraining stays **scalar-target only**, so multiclass /
  multi-output encoders fit *unsupervised* (the Newton residual is a matrix
  there). A vector-target pretraining path is on the roadmap (docs/roadmap.md).

## [1.2.0] - 2026-06-17

Experimental CUDA split backend (`split_backend="cuda"`). Opt-in and
backwards-compatible — the default backend (`"auto"`: Rust→NumPy) and the model
format are unchanged, and `"auto"` never selects the GPU.

### Added
- **CUDA split backend** (`split_backend="cuda"`, optional `[cuda]` extra,
  CuPy-based): per-node histogram construction on an NVIDIA GPU via a
  `cupy.RawKernel` (Phase A), with the binned matrix uploaded once and cached
  on-device (Phase B1). Raises a clear `ImportError` when CuPy or a usable GPU
  is missing — it never silently falls back. See `docs/cuda.md` and ADR 0005.
- **Resident histograms + adaptive GPU numeric split scan** (Phase B2):
  `build_histograms` returns the histogram resident on the GPU (the tree
  grower's sibling-subtraction `parent - child` runs on-device), and the numeric
  gain sweep + argmax run on-device for large per-node histograms — small
  histograms fall back to the host reference scan, so narrow fits do not regress
  (`_GPU_SCAN_MIN_CELLS`). Categorical subset splits and multi-output scans stay
  on the host. Measured on a Tesla T4: ~52x histogram micro-benchmark, ~2.1x
  end-to-end on a wide fit (50k×200), ~1.5x on narrow (100k×30).

### Notes
- Parity for the CUDA path is **allclose, not bitwise** (GPU atomic-add /
  reduction ordering is not fixed) and not reproducible run-to-run; use
  `"numpy"` or `"rust"` for bitwise determinism. The NumPy⇄Rust pair is
  unchanged (still bitwise-identical histograms).
- GPU validation runs through the Colab dev loop (`scripts/colab_gpu_test.sh`),
  not CI — CI and macOS skip the CUDA tests.

## [1.1.0] - 2026-06-16

Imbalanced-classification support and an explicit loss/metric separation. All
additions are opt-in and backwards-compatible — defaults reproduce prior
behavior, and the model format is unchanged.

### Added
- **`sample_weight`** on `fit` (regressor and classifier, including multiclass
  and multi-output): per-row weights scale each row's gradient/Hessian and the
  init score (`core.booster.weight_grad_hess`). The Newton leaf target `-g/h`
  is invariant, so weighting reweights split gains and leaf magnitudes without
  distorting per-row targets. Weighting happens upstream of the histogram, so
  the NumPy/Rust split backends and their parity are untouched. `RepLeafDataset`
  gains an optional `sample_weight`.
- **`class_weight`** estimator parameter (classifier only): `None`,
  `"balanced"`, or a `{label: weight}` dict, expanded to per-row weights via
  sklearn `compute_sample_weight` and composed multiplicatively with
  `sample_weight`. Serialized with the model config.
- **`balanced_accuracy`** eval metric (mean per-class recall, greater-is-better;
  matches `sklearn.metrics.balanced_accuracy_score`) for monitoring/early
  stopping on imbalanced targets. `get_metric` is now exported.
- **Capability layer** (`_supports_sample_weight`): estimators that cannot
  reweight rows — frozen-route replay (`RouterExtraction*`) — drop weights with
  a `UserWarning` instead of raising. Documented fallback: train the plain loss,
  early-stop on a built-in metric, and compute balanced accuracy externally.
- **Docs**: `docs/weighting_and_metrics.md` (usage + the loss / early-stopping /
  report-metric / regularizer separation), ADR 0004, and the weighted-Newton
  derivation in `docs/math.md`. `label_smoothing` is clarified as a regularizer,
  not a class rebalancer.

## [1.0.2] - 2026-06-15

OSS-quality hardening; no public API or model-format changes.

### Added
- **PEP 561 typing marker** (`py.typed`): the shipped package now advertises its
  inline type hints, so type checkers (mypy, pyright) resolve `repleafgbm`'s
  public API.
- **Cross-platform native wheels**: the optional Rust extension
  `repleafgbm-native` is now built and published as Linux/macOS/Windows wheels
  for CPython 3.10-3.12 (`.github/workflows/publish-native.yml`, maturin +
  OIDC trusted publishing). `pip install repleafgbm-native` now gives PyPI users
  the Rust split/leaf kernels (auto-detected) instead of a NumPy-only fallback.
- **Coverage gate**: the test suite runs under `pytest-cov` on the Linux/3.12
  lane with a `fail_under` floor (`pytest-cov` added to the `dev` extra;
  `[tool.coverage]` configured in `pyproject.toml`).

### Changed
- **Cross-platform CI**: the `test` and `rust-backend` jobs now run on
  ubuntu/macos/windows (`OMP_NUM_THREADS=1` to avoid the torch+lightgbm libomp
  deadlock; `shell: bash` for uniform scripting). scikit-learn floor/1.6 pins
  stay on Linux; macOS/Windows smoke-test the latest stack.
- `CONTRIBUTING.md` documents the deprecation cycle (summarizing ADR 0003).

## [1.0.1] - 2026-06-15

### Fixed
- **Compatibility with scikit-learn >= 1.6** (1.0.0 broke on modern sklearn):
  estimators now implement `__sklearn_tags__` in addition to `_more_tags`, and
  array validation selects `ensure_all_finite` vs the removed `force_all_finite`
  keyword depending on the installed version. Verified against scikit-learn 1.9.
- `predict` on an array with the wrong number of features now raises the
  standard "X has N features, but ... is expecting M features" message.

### Changed
- The `check_estimator` compliance battery (`tests/test_sklearn_compat.py`)
  runs on scikit-learn >= 1.6 (where the modern contract is stable) and is
  skipped on older installs; the hand-written compatibility tests still run.
- CI/publish workflows opt into the Node.js 24 action runtime.

## [1.0.0] - 2026-06-15

First stable release. The API, on-disk model format, and registered
encoder/objective/metric names are now covered by SemVer.

### Added — models & training
- `RepLeafRegressor` / `RepLeafClassifier`: gradient boosting that routes on
  raw features and predicts with ridge-regularized linear models over a frozen
  representation inside each leaf (constant / `embedded_linear` / `raw_linear`).
- Regression objectives: squared error, `Huber`, `Quantile`, `PoissonRegression`.
- Binary and multiclass (softmax) classification; `label_smoothing`.
- Multi-output regression with shared-routing vector leaves.
- Encoders (frozen): `identity`, `plr`, `periodic`, `cross`, and optional
  learned `torch_periodic` / `torch_plr` / `torch_mlp` (pretrained then frozen;
  torch only needed at fit time).
- Early stopping (`early_stopping_rounds`, `best_iteration_`/`best_score_`),
  metrics (RMSE, MAE, AUC, accuracy, logloss, multi_logloss) and
  user-supplied metrics via `make_metric`.
- Per-leaf extrapolation guard (z clipped to the leaf's training support).

### Added — data, backends & integrations
- `RepLeafDataset` with pandas/categorical support (ordinal codes, native
  gradient-sorted subset splits, frequency encoding, embedding cache).
- Optional Rust split/leaf kernels (`split_backend="auto"`, parity-tested).
- `external_model` mode for LightGBM, XGBoost, CatBoost (OOF + stacking
  helpers); `router_extraction` mode (LightGBM regression/binary).
- Directory-based save/load (`format_version` 6, full read ladder from v1).

### Added — quality & docs (1.0 work)
- Full scikit-learn `check_estimator` compliance (Phase 24).
- ADR 0003 (API stability/versioning) and `docs/api_freeze.md`.
- OpenML benchmark suite: 9-dataset reproducible leaderboard vs
  LightGBM/XGBoost/CatBoost/HistGB (`benchmarks/openml_suite.py`, Phase 25).
- API reference generation (`scripts/build_docs.sh`, pdoc) + CI docs job.

### Changed
- `_check_is_fitted` now raises `sklearn.exceptions.NotFittedError`.
- Array inputs are validated with `check_array`/`check_X_y` (NaN allowed —
  it routes left; sparse/complex/inf/empty/1-D rejected with clear messages).
- README: the "APIs will change without notice" warning is replaced by the
  SemVer stability policy.

### Fixed
- DataFrames with non-string column labels (e.g. an integer `RangeIndex`)
  raised `KeyError`; columns are now matched by stringified label.

For the full development history (Phases 0–25), see
[docs/roadmap.md](docs/roadmap.md).
