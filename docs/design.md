# RepLeafGBM Design

Status: v0. Everything described as "implemented" exists and is tested;
future plans are explicitly marked.

## Core architecture

RepLeafGBM is a stage-wise additive ensemble:

```text
F_T(x) = F_0 + eta * sum_t f_t(x)
f_t(x) = b_{t, l_t(x_raw)} + w_{t, l_t(x_raw)}^T z_theta(x)
```

where `l_t(x_raw)` is the leaf index produced by routing on **raw features**
and `z_theta(x)` is a representation produced by a **frozen encoder**.

The design is deliberately asymmetric:

| Concern | Component | Why |
|---|---|---|
| Discontinuities, interactions, local regions | Tree (raw splits) | Axis-aligned splits on raw features are the proven strength of GBDTs |
| Smooth interpolation / extrapolation inside a region | Leaf model over `z_theta(x)` | Numerical embeddings capture smooth nonlinear structure cheaply |

## Component responsibilities

```text
RepLeafDataset  -> owns data + metadata, lazy/cached embeddings
Encoder         -> owns z_theta(x); fitted once, then frozen
Booster         -> owns gradients, tree growth, leaf fitting, prediction
sklearn wrapper -> glues the three together; public API
```

The booster consumes a dataset and an encoder (`booster.fit(dataset,
encoder, leaf_model, ...)`) and internally calls
`dataset.get_raw_features()` and `dataset.get_embeddings(encoder)`. It never
constructs encoders or parses pandas objects. This keeps the path open for
batch / GPU / out-of-core data access without touching boosting logic.

Internal training state is kept in separate, plainly-typed buffers —
raw feature matrix, binned feature matrix (uint16), embedding matrix,
gradient/Hessian buffers, per-leaf row indices, flat tree arrays, leaf
parameter arrays, prediction cache — exactly the layout a future native
backend would want.

## Raw-feature routing

- Histogram-based: features are quantized once per `fit` into ≤ `max_bins`
  bins (`core/histogram.py`); split search scans per-bin gradient/Hessian
  sums (`backends/numpy_backend.py`).
- Leaf-wise (best-gain-first) growth like LightGBM, controlled by
  `num_leaves`, with optional `max_depth` and `min_samples_leaf`.
- Split gain is the standard Newton gain `G_L^2/(H_L+λ) + G_R^2/(H_R+λ) -
  G^2/(H+λ)`.
- Declared categorical features are routed with gradient-sorted **subset
  splits** (one bin per category, categories sorted by `G/(H+λ)` and scanned
  as prefixes — the LightGBM trick); ordered-threshold fallback above
  `max_bins` categories. See docs/categorical_features.md.
- Missing values (NaN) always route left in *native training*; learned
  default directions are future work. The `Tree` structure itself carries a
  per-node `missing_left` flag, used by extracted LightGBM routes
  (router_extraction) to represent learned directions exactly.

## Why not split on embeddings

1. GBDT strength lies in axis-aligned splits on raw features.
2. Splitting on embedding dimensions multiplies histogram-building cost by
   the embedding width.
3. Interpretability of routing is lost.
4. High-dimensional split search invites the curse of dimensionality.
5. Missing-value and categorical handling become entangled with the encoder.

Embeddings therefore appear only in leaf outputs.

## Why the encoder is frozen in v0

Every fitted leaf weight `w_{t,l}` is tied to the encoder parameters theta at
the time tree `t` was fitted. If theta changes later, the outputs of **all
previous trees** change, the cached predictions used to compute gradients
become stale, and the stage-wise additive assumption of boosting silently
breaks. v0 therefore fits the encoder once before boosting and enforces
`freeze_encoder=True` (passing False raises `NotImplementedError`).
Alternating optimization, stage-wise snapshot encoders, per-stage low-rank
adapters, and prediction-cache invalidation schemes are roadmap items.

## Leaf model variants

| `leaf_model` | Leaf output | Z source |
|---|---|---|
| `constant` | `b` (Newton step) | — |
| `embedded_linear` | `b + w^T z` | encoder (`identity`, `plr`, `periodic`) |
| `raw_linear` | `b + w^T x_num` | standardized raw numericals (LightGBM `linear_tree` analogue) |
| `adaptive` | `embedded_linear`, gated per leaf | encoder, with a weighted-LOO fallback to `constant` where the linear fit does not generalize |

Encoders (all NumPy, frozen; see `encoders/`):

- `identity` — standardized raw numericals; the most robust default.
- `plr` — simplified quantile piecewise-linear basis (Gorishniy et al. 2022),
  `n_bins` components per feature plus, by default, an appended standardized
  linear term so leaves can extrapolate beyond the training range.
- `periodic` — PBLD-style (RealMLP) sinusoidal features with random frozen
  frequencies/phases plus a linear term. With frozen random frequencies it
  never beat `identity`; kept as the initialization/baseline for the learned
  version.
- `torch_periodic` / `torch_plr` / `torch_periodic_plr` (optional `[torch]`
  extra) — the learned versions, mirroring rtdl-num-embeddings (Gorishniy
  et al. 2022): `torch_plr` is the full *PiecewiseLinearEmbeddings* (a learned
  per-feature Linear+ReLU over the PLE basis), `torch_periodic` is the *lite*
  *PeriodicEmbeddings* (learned frequencies/phases only), and
  `torch_periodic_plr` is the full *PeriodicEmbeddings* (periodic basis + a
  learned per-feature Linear+ReLU). Parameters are pretrained on the initial
  Newton residual and then frozen, so the v0 frozen-encoder rule holds — they
  are pretrained-then-frozen, **not** joint-trainable. torch is required only
  at fit time; transform and serialization are NumPy. **Specialist tools**:
  decisively best on targets with genuine per-feature smooth/oscillatory
  structure (encoder_variants.md), but they overfit and lose to `identity`
  on all real datasets tested (real_data_validation.md Phase 14) — keep
  `identity` as the first choice on real tabular data. Pretraining is
  regularized by default (AdamW weight decay + validation early stopping
  with best-epoch restore, Phase 14b); this preserves the synthetic win and
  cuts pretraining cost but does not change the real-data verdict
  (torch_pretrain_regularization.md).
- `cross` / `torch_mlp` (Phase 16) — the *interaction-aware* line: `cross`
  appends the pairwise products most correlated with the initial residual
  (NumPy, deterministic); `torch_mlp` learns a small feature-mixing MLP
  (frozen after pretraining like the other torch encoders). Both decisively
  beat `identity` when the target is dominated by feature products
  (encoder_interactions.md home turf) and both lose to `identity` on every
  real dataset tested — the router already captures the interactions that
  matter there. Opt-in specialists, like the per-feature learned encoders.

Learned-encoder pretraining is **supervised on a scalar Newton residual** and
honors `sample_weight`/`class_weight`: the residual is taken at the *weighted*
initial score and the pretraining loss is per-row weighted. It is therefore
active for regression and binary classification only — for **multiclass and
multi-output** the residual is a per-row matrix, so those encoders fit
**unsupervised** (a scalar multiclass/multi-output pretraining target is a
roadmap item, docs/roadmap.md). Fixed encoders (`identity`/`plr`/`periodic`/
`cross`) ignore weights.

All linear leaves are fitted by Hessian-weighted ridge regression on Newton
targets (docs/math.md). Overfitting guards, all implemented:

- `l2_leaf` ridge penalty (intercept unpenalized),
- constant fallback when the leaf has fewer than
  `max(2*min_samples_leaf, emb_dim + 2)` rows or the normal equations are
  singular,
- **extrapolation guard**: each linear leaf stores the per-dimension min/max
  of the embeddings it was fitted on; at prediction time Z is clipped to
  that range, so beyond its training support a leaf extrapolates as a
  constant. Added in Phase 7 after real-data validation showed unguarded
  leaf-linear extrapolation blowing up on feature outliers
  (experiments/results/real_data_validation.md),
- `max_leaf_emb_dim` + `leaf_reduction`: encoders wider than the configured
  width use the selected explicit policy. `"random_projection"` is the
  behavior-preserving default, `"target_correlation"` learns a deterministic
  projection from the initial Newton residual, and `"none"` leaves the width
  uncapped. A warning fires only when a reduction is applied and the fitted
  `leaf_embedding_input_dim_`, `leaf_embedding_dim_`, and `leaf_reduction_`
  attributes expose the resolved path. The fitted `linear_leaf_fraction_`
  records how often the dimensionality/sample gate retained a linear leaf.
- `encoder="column_subset"` composes any registered base encoder with a list
  of zero-based positions in `RepLeafDataset.get_numerical_features()`. For
  example, `encoder_params={"columns": [0, 3], "base_name": "plr",
  "base_config": {"n_bins": 4}}` applies PLR only to those two raw numeric
  columns; categorical/full-matrix positions are deliberately not accepted.

## Row and column sampling

`subsample` follows LightGBM's enabling rule: `subsample_freq=0` disables row
sampling, while a positive frequency reuses a without-replacement row subset
for that many rounds. The subset is the tree root, so unsampled rows enter
neither histograms nor leaf-model statistics and `min_samples_leaf` counts only
sampled rows. Training scores are still updated for every row by routing the
full training matrix through the fitted tree.

`colsample_bytree` draws a fresh raw-feature subset for every tree (including
each class tree in multiclass rounds). `Splitter` slices the already-built
histogram before calling the existing backend scan and remaps the winning
feature index. This host-side design keeps NumPy/Rust semantics aligned and
works with older native wheels; it does not yet avoid histogram construction
for excluded features. The frozen encoder and its inputs are unaffected.

All draws use `check_random_state(random_state)`. Boosters retain compact
`sampled_row_counts_`, `sampled_row_fingerprints_`, and `sampled_features_`
diagnostics; full row-index sets are intentionally not retained.

## Pair columns (experimental)

`split_pairs > 0` offers each tree extra split candidates computed from two raw
numerical features (difference, product, ratio, or a random weighted sum). The
grower appends the binned columns to the raw matrix before growing a tree, and
the finished tree keeps the definitions it uses, so `Tree.apply` can rebuild
them from raw features. Leaf models and encoders never see these columns. See
[ADR 0014](adr/0014-split-pairs.md).

## Straight-line steps (experimental)

`linear_steps > 0` lets the booster take small straight-line steps on single raw
numerical columns before each tree (`core/linear_terms.py`). They change the scores and
hence the gradients the tree sees; the tree, the splitter, and the leaf models are
unchanged. Prediction adds one bin lookup per column that has a line. See
[ADR 0017](adr/0017-linear-steps.md).

## The experimental growth options together

`split_pairs`, `grow_policy="oblivious"`, `level_cat_subsets`, and `linear_steps` can be
on in one fit (tests/test_all_growth_options.py). Together they are the most accurate
setting measured so far, at about three times the training time of the defaults with
`repleafgbm-native` 0.6.0. [The strong preset](#the-strong-preset) leaves out
`linear_steps`: it is nearly as accurate and works for three or more classes.

```python
model = RepLeafRegressor(
    n_estimators=3000, learning_rate=0.05, early_stopping_rounds=100,
    leaf_model="constant",
    grow_policy="oblivious", max_depth=6, num_leaves=64, min_samples_leaf=1,
    level_cat_subsets=True, min_data_per_group=10,     # the default guard of 100 rows is strict
    split_pairs=1.0,
    linear_steps=20, subsample=0.8, subsample_freq=1,  # lines need rows that a round leaves out
)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
```

For three or more classes leave `linear_steps` out.

**Evidence.** 72 public tables with at most 10,000 training rows, two splits each. The rules
were fixed before the run. Both sides had the same rounds, rate, and early stopping, and
nothing was tuned per table. The numbers are changes of the test loss:

| Comparison | Mean | 95% interval | Median | Tables improved |
|---|---|---|---|---|
| this setting against the defaults | -7.9% | -11.7% to -4.0% | -3.3% | 64 of 72 |
| `grow_policy="oblivious"` instead of leaf-wise trees, the rest on | -2.7% | -5.3% to 0.0% | -0.3% | 44 of 72 |
| with `level_cat_subsets`, the rest on | -2.0% | -4.0% to +0.1% | 0.0% | 21 of 40 |
| with `split_pairs`, the rest on | -1.5% | -3.0% to +0.1% | -0.5% | 49 of 72 |
| with `linear_steps`, the rest on | -0.5% | -1.1% to +0.2% | -0.2% | 36 of 61 |

One table got more than 5% worse (SGEMM_GPU, +5.1%). The options were developed on these same
tables with a research trainer, so expect less on new data. The gain of a single option is
small on the typical table and rests on a few tables.

| Fit | Not available |
|---|---|
| three or more classes | `linear_steps` |
| several targets | `linear_steps`, `grow_policy="oblivious"` and `"symmetric"` |
| `objective="quantile"` | `linear_steps` |
| CUDA split backend | `split_pairs` |

These raise an error. With fewer than two numerical routing features `split_pairs` has no
effect and says so in a warning.

**Time.** The costs multiply. Over the 72 tables the median fit took 43 seconds,
against 4 seconds with the defaults, both with four fits side by side on one Kaggle CPU
machine. That was before the Rust backend had kernels for the level scan and for binning
the pair columns (`repleafgbm-native` 0.5.0), which cut the time per round to less than
half (`benchmarks/level_growth_bench.py`). With them, one made-up table with 10,000
training rows, 40 numerical features and a categorical one, with constant leaves,
`subsample=0.8`, and early stopping after 30 rounds, took on a laptop with four threads:

| Settings | Seconds | Best round |
|---|---|---|
| leaf-wise trees, `learning_rate=0.1` | 1.2 | 325 |
| oblivious trees, category sets, lines | 1.6 | 222 |
| the same and pairs | 3.0 | 190 |
| the same and `learning_rate=0.05` | 5.9 | 415 |
| the same and `refit_factor=1.2` | 13.5 | 415, then 498 |

Every tree computes the quantiles of its pair columns anew over all rows.

**Memory.** Pairs set the peak (the sum is in [ADR 0014](adr/0014-split-pairs.md)); lines
add 2 bytes per row and numerical feature. With `refit_factor` the second fit works on a
joined copy of the training rows and the first `eval_set`; the matrices of the first fit
are freed before it starts.

### The strong preset

`RepLeafRegressor.from_preset("strong")` and `RepLeafClassifier.from_preset("strong")`
return unfitted estimators with these settings:

```python
strong = dict(
    leaf_model="constant", grow_policy="oblivious", max_depth=6, num_leaves=64,
    min_samples_leaf=1, subsample=0.8, subsample_freq=1,
    level_cat_subsets=True, min_data_per_group=10, split_pairs=1.0,
)
```

Any keyword you pass overrides the preset. It leaves `linear_steps`, the number
of rounds, the learning rate and early stopping at their constructor defaults.
It supports binary and multiclass classification and single-target regression.
Oblivious trees cannot fit several targets. The CUDA split backend cannot use pairs.

We tested on 91 public tables with 403 to 10,000 rows. None helped choose the
preset. We fixed the rules before the run and used two splits per table. We
shuffled category codes so their order gave no clues. Both sides used a learning
rate of 0.05 and early stopping. We tuned nothing per table.

Negative values mean lower test loss with `"strong"`.

| Comparison | Mean | 95% interval | Median | Tables improved |
|---|---|---|---|---|
| `"strong"` against the constructor's defaults | -6.0% | -9.4% to -2.5% | -1.7% | 77 of 91 |
| `"strong"` against CatBoost's defaults | -1.7% | -3.6% to +0.3% | +0.2% | 40 of 91 |

On no table was the test loss, averaged over the two splits, more than 2% higher than
with the constructor's defaults. The preset was about as accurate as CatBoost's defaults.

**Use it with many rounds and early stopping.** On the same tables and splits, with the
constructor's 100 rounds, rate 0.1, and no early stopping, the preset was still better than
the constructor's trees: -7.8% on average (-11.4% to -3.9%), median -3.4%, 75 of 91 tables.
But eight tables got more than 2% worse, and on one (mocap_hand_postures) the loss doubled.
There the preset needs far more trees: with early stopping it used 1,900 and was better.

With one thread and `repleafgbm-native` 0.6.0, training took 2.2 times as long
as the constructor's defaults and 0.65 times as long as CatBoost's defaults
(0.50 to 0.85). These ratios are geometric means across tables. On three made-up
tables version 0.5.0 took 1.1 to 2.0 times as long as 0.6.0, and NumPy without the
Rust package 3 to 7 times.

## Multiclass training

Targets with three or more classes use softmax boosting with one tree per
class per round (`core/multiclass.py`): the per-round softmax
gradients/Hessians are computed once on the (n_rows, n_classes) score
matrix, then class k's tree is grown on column k with the same splitter,
grower, and Newton-target leaf models as scalar training. The loop is a
deliberate mirror of `Booster._run_boosting` rather than a generalization of
it, keeping the scalar boosting loop readable. Trees are stored round-major
in a flat list so serialization and feature importance reuse the per-tree
code paths; `best_iteration_` counts rounds.

## Dataset abstraction

`RepLeafDataset` (docs/dataset_and_memory.md) holds the encoded raw matrix,
target, and `FeatureMetadata` (names, types, category maps). Embeddings are
computed lazily per encoder and cached. Prediction-time inputs are re-encoded
with the training metadata so train/predict preprocessing always matches.

## Backend abstraction

`backends/BaseSplitBackend` isolates the numeric split-search kernel: it sees
only integer bin matrices and float buffers. v0 ships `NumPySplitBackend`;
the contract is designed to be implementable in Rust/C++/CUDA without
changing `TreeGrower`. Multi-GBM backends (LightGBM/XGBoost/CatBoost) are a
separate, higher-level axis described in docs/backend_strategy.md.

## Known risks

- **Leaf linear overfitting** on small leaves — mitigated as above, but the
  right defaults need empirical study.
- **Embedding dimension blow-up** — random projection is a blunt instrument;
  learned projections / per-leaf feature selection are open questions.
- **Python tree construction speed** — acceptable for research-scale data
  only; the native backend is the long-term answer.
- **Frozen encoder quality** — supervised pretraining on the initial Newton
  residual wins only when the target has structure trees route poorly:
  per-feature oscillations (Phases 13/14b) or dominant feature products
  (Phase 16). On real tabular targets both encoder families found nothing
  the router doesn't, even regularized — `identity` is the evidence-backed
  default, and the learned encoders are opt-in specialists.
- **eval on embedded leaves costs one transform per eval set** — fine in
  memory, needs batching out-of-core.

## Future extensions

See docs/roadmap.md for the full shipped-vs-planned breakdown. Early stopping,
multiclass/vector leaves, external GBM backends (`external_model`,
`router_extraction` modes), PyTorch encoders with optional pretraining, and the
native high-performance backend have all **shipped** (Phases 1–22); the
remaining genuinely future work is GPU / multi-GPU / distributed training.
