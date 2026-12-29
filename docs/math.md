# RepLeafGBM Mathematical Notes

## Additive boosting formulation

Given a loss `L(y, F)`, RepLeafGBM builds

```text
F_0(x) = argmin_c sum_i L(y_i, c)
F_t(x) = F_{t-1}(x) + eta * f_t(x)
```

At round `t`, with per-row gradients and Hessians of the loss at the current
raw score,

```text
g_i = dL(y_i, F)/dF |_{F=F_{t-1}(x_i)}
h_i = d2L(y_i, F)/dF2 |_{F=F_{t-1}(x_i)}
```

the second-order (Newton) approximation of the round-`t` objective is

```text
sum_i [ g_i f(x_i) + (1/2) h_i f(x_i)^2 ] + regularization
  = (1/2) sum_i h_i ( f(x_i) - t_i )^2 + const,    t_i = -g_i / h_i .
```

So every leaf model — constant or linear — is fitted by **h-weighted least
squares on the Newton targets** `t_i`. For squared error (`h_i = 1`,
`t_i = residual_i`) this is exact, not an approximation.

### Sample weights

Per-row sample weights `w_i >= 0` scale each row's loss term, so the round-`t`
objective becomes `sum_i w_i [ g_i f + (1/2) h_i f^2 ]`. Equivalently, every
appearance of `g_i, h_i` is replaced by `w_i g_i, w_i h_i`: the Newton target
`t_i = -g_i/h_i` is unchanged but its fitting weight becomes `w_i h_i`, the
constant leaf is `b_l = -sum w_i g_i / (sum w_i h_i + λ)`, and the split gain
uses the weighted sums `G = sum w_i g_i`, `H = sum w_i h_i`. The optimal init
score `F_0` is likewise the weighted optimum (weighted mean / log-odds /
class-prior / quantile). Because the weighting is folded into `g, h` *before*
the histogram is built, the split backends and leaf-fitting kernels are
untouched and NumPy/Rust parity is preserved. `min_samples_leaf` continues to
count **raw rows** (it guards leaf sample size, not weight mass), so integer
weights are *not* identical to row duplication in a histogram GBM (duplication
would also shift the per-feature quantile bin edges). Uniform weights, however,
cancel exactly when `λ = 0` (`core.booster.weight_grad_hess`, `docs` tests).

## Tree growth (routing)

Splits are scored with the standard Newton gain

```text
gain = G_L^2/(H_L + λ) + G_R^2/(H_R + λ) - G^2/(H + λ)
```

over histogram bins of raw features, with `min_samples_leaf` enforced on both
children and missing values fixed to the left child. The split feature/threshold
is always chosen from **raw features only** (the representation never enters
routing); this holds for every growth policy below.

`grow_policy` selects how the tree is expanded:

- **`leafwise`** (default): best-gain-first. A heap pops the leaf with the
  largest single-split gain until `num_leaves` leaves exist (`max_depth` an
  optional cap). Highest capacity per tree.
- **`depthwise`**: level-order (breadth-first) expansion to `max_depth`, scoring
  each node with the same Newton gain; nodes with no valid positive-gain split
  become leaves. `num_leaves` is an optional secondary cap.
- **`symmetric`** (oblivious): every node at a given depth shares **one**
  `(feature, threshold)`. Because the gain is nonlinear in `(G, H)`, the shared
  split cannot be chosen from a summed histogram; it is chosen to maximize the
  **sum of per-node gains** over the `m` nodes at the level,

  ```text
  (f*, b*) = argmax_{f,b}  Σ_{j=1..m} gain_j(f, b)
  ```

  evaluated only over candidates `(f, b)` that satisfy `min_samples_leaf` at
  **every** node `j` (a candidate invalid at any node is disqualified for the
  whole level — its summed gain is −∞). Growth is therefore all-or-none per
  level: the tree is complete with `2**depth` leaves, and each leaf index is the
  depth-bit pattern of the level decisions. This forced uniformity is a strong
  implicit regularizer (it cannot carve deep, sample-specific branches), which
  helps on small/noisy data, and `2**depth` leaves with one comparison per level
  make inference fast. Ties break on the lowest `(feature, bin)` index, matching
  the leaf-wise scan, so growth stays deterministic.
- **`oblivious`** (experimental): the same level-wise rule without the veto. A
  node where `(f, b)` is invalid contributes `gain_j = 0`, keeps its rows, and may
  split at a later level, so the tree has at most `2**depth` leaves.

  All policies except `leafwise` require `max_depth >= 1`.

  With `level_cat_subsets=True` (experimental) a categorical feature offers sets of
  categories instead of thresholds. The categories are ordered by

  ```text
  Σ_j G_{j,c} / ( Σ_j H_{j,c} + cat_smooth )
  ```

  where `G_{j,c}`, `H_{j,c}` are the sums over the rows of category `c` in node `j`,
  and every prefix `S` of that order, from either end, is a candidate with the same
  score as above, `Σ_j gain_j(f, S)`. In `symmetric` the nodes of a level hold all
  rows of the tree, so the order is the same at every level of one tree; only the chosen
  prefix differs. In `oblivious` nodes that are too small to split have left the level.

The shared per-level split scan runs on the host for every compute backend, so
it reuses the bitwise-identical histograms and is automatically parity-stable
across the NumPy and Rust backends. In v0, `symmetric` supports numeric/ordered
splits and scalar targets (regression, binary, and one-tree-per-class
multiclass); categorical features route as ordered thresholds (no gradient-sorted
subset splits) unless `level_cat_subsets` is on, and multi-output targets are
unsupported.

## Constant leaf model

For leaf `l` with row set `I_l`:

```text
b_l = - sum_{i in I_l} g_i / ( sum_{i in I_l} h_i + λ )
```

the classic XGBoost-style Newton step with L2 damping `λ = l2_leaf`.

For censored times (`RepLeafSurvival`), let `O_l` be the observed and `E_l` the expected events of
the leaf, `g_i = e_i - o_i` and `h_i = e_i`. Moving every leaf by `b_l` changes Cox's loss by at most

```text
sum_l ( E_l (exp(b_l) - 1) - O_l b_l )
```

(`log x <= x - 1`, applied to every risk set). The smallest value of this bound, with `λ` events added
to both counts, is

```text
b_l = log( (O_l + λ) / (E_l + λ) ) = log( 1 - G_l / (H_l + λ) )
```

### Two scores for effects that change over time

With `time_varying` the hazard is `h0(t) exp(F(x) + a(t) G(x))`. `a(t)` is constant in 16 blocks `b` of
time that hold equal numbers of training events (by weight), with mean 0 and standard deviation
`s = 0.5` over the events:

```text
a_b = s sqrt(12) ( (b + 0.5) / 16 - 0.5 ),   b = 0..15
```

The loss is a sum of ordinary Cox losses. That of block `b` has the score `F + a_b G`, and in it the
events of all other blocks count as censored. With `g_b` and `h_b` the gradients and Hessians of
block `b`,

```text
g_F = sum_b g_b ,   h_F = sum_b h_b ,   g_G = sum_b a_b g_b ,   h_G = sum_b a_b^2 h_b
```

Each round grows a tree for `F` and one for `G` and keeps the one with the larger
`sum_l G_l^2 / (H_l + λ_k)`, where `λ_F = λ` and `λ_G = s^2 λ` because `G` is measured in units of
`1 / s`. The splits inside both trees are searched with `λ`. Leaves of `F` have the values above, those
of `G` take the plain Newton step, at most 10 up or down.

`predict` is the constant score `c` whose curve has the same mean as that of the row, over the ends
`t_b` of the blocks. With `H_0` the cumulative hazard of a row with both scores 0,

```text
mean_b exp( -H_0(t_b) exp(c) ) = mean_b S(t_b | x)
```

So `predict` is `F` where `G = 0`.
With `n_folds`, each fold model sets its own block boundaries, while the combined model uses
boundaries from all training rows for the mean above, the survival curves and `predict`.

## Embedded linear leaf model

For leaf `l`, an affine model over the representation `z_i = z_theta(x_i)`:

```text
min_{b, w}  sum_{i in I_l} h_i ( b + w^T z_i - t_i )^2  +  λ ||w||^2
```

The intercept `b` is not penalized. Implementation: center `z` and `t` by
their h-weighted means, then solve the ridge normal equations

```text
( Z_c^T H Z_c + λ I ) w = Z_c^T H t_c ,
b = t_mean - w^T z_mean .
```

For censored times (`RepLeafSurvival`) a leaf of many rows can have next to no Hessian, so its
level is penalized as well. With `z_mean` the h-weighted mean of the leaf,

```text
min_{c, w}  sum_{i in I_l} h_i ( c + w^T (z_i - z_mean) - t_i )^2  +  λ ( c^2 + ||w||^2 )
```

gives the same `w` and the level `c = -G / (H + λ)` of a constant leaf.

### Extrapolation guard (prediction time)

Each linear leaf stores ``z_min, z_max`` — the per-dimension range of the
embeddings it was fitted on. Prediction uses ``clip(z, z_min_l, z_max_l)``,
i.e. the leaf's response is the fitted affine function inside its training
support and constant outside it. Training rows are inside by construction,
so the training trajectory is unchanged; only out-of-support queries differ.

### Ridge-regularized fitting and fallback

The system can be ill-conditioned when the leaf is small or `Z` is locally
degenerate (e.g. PLR components constant within the leaf). Guards:

- if `|I_l| < max(2 * min_samples_leaf, d_z + 2)`, fit a constant leaf;
- if the solve fails or returns non-finite weights, fit a constant leaf;
- `λ > 0` is required in practice (default `l2_leaf = 1.0`).

`raw_linear` is the same fit with `z_i` replaced by standardized raw
numerical features.

## Expert selection leaf model (removed in 1.14.0)

`leaf_model="select"` was removed in 1.14.0
([ADR 0012](adr/0012-remove-leaf-select.md)); this section records the math of
the 1.13.0 implementation. With fixed expert blocks, `embedded_linear` solves
the ridge problem above on the concatenated `Z`.

Let a frozen expert bundle produce `Z = [Z_1 | ... | Z_K]`. In leaf `l`, expert
`k` is eligible when `n_l >= max(min_samples_linear, d_k + 2)`. It independently
solves the existing Hessian-weighted ridge problem on `Z_k`, with Newton targets
`t_i = -g_i/h_i` and the same penalty `lambda`.

For the fitted affine smoother, let `r_ki` be its residual and `H_ki` its hat
diagonal, computed by the same centered-ridge leverage formula used by the
adaptive leaf. The weighted LOO errors are

```text
E_k     = sum_i h_i [r_ki / (1 - H_ki)]^2
E_const = sum_i h_i [r_0i / (1 - H_0i)]^2 .
```

Constant is an explicit candidate. Among eligible expert blocks, choose
`k* = argmin_k E_k`, but write that block's coefficients only when

```text
E_k* < (1 - leaf_gate_margin) E_const .
```

The inequality is strict: an exact tie selects constant. All non-selected
blocks are exactly zero in the full-width weight row, so ordinary prediction
and serialization need no expert-specific branch. `z_min`/`z_max` retain their
existing full embedding width. Choosing a minimum over many estimated errors
introduces selection bias (winner's curse); the margin is a conservatism knob,
not a multiple-comparison correction.

## Objectives

**Regression (squared error).** `L = (1/2)(y - F)^2`, `g = F - y`, `h = 1`,
`F_0 = mean(y)`. Output transform: identity.

**Binary classification (logistic).** Labels mapped to {0, 1},
`p = sigmoid(F)`:

```text
L = -[ y log p + (1-y) log(1-p) ],   g = p - y,   h = p (1 - p)
F_0 = log( p_bar / (1 - p_bar) )
```

Output transform: sigmoid. Hessians are floored at 1e-12 for stability.

**Huber (robust regression).** `g = clip(F - y, -delta, delta)`, `h = 1`,
`F_0 = median(y)`. The true Hessian vanishes beyond `delta`; using `h = 1`
(the LightGBM convention) keeps outlier-only leaves bounded and makes the
Newton targets *clipped residuals*, so linear leaf fits see outliers with
bounded influence. Output transform: identity.

**Quantile (pinball).** The model estimates the alpha-quantile:
`g = (1 - alpha)` where `F >= y`, `-alpha` where `F < y`, `h = 1`,
`F_0 = quantile(y, alpha)`. The loss is piecewise linear (no curvature);
unit Hessians give fixed-size steps whose sign balance converges to the
alpha-quantile within each leaf. Output transform: identity.

**Poisson (counts).** `F` is the log-mean, `mu = exp(F)`:

```text
L = exp(F) - y F,   g = mu - y,   h = mu,   F_0 = log(mean(y))
```

Requires `y >= 0` with positive mean; raw scores are clipped to [-30, 30]
inside exp for overflow safety, and `h` is floored at 1e-12. Output
transform: exp (predictions are positive means).

**Multiclass classification (softmax).** Labels mapped to {0, ..., K-1},
`p_k = softmax(F)_k` over per-class raw scores `F in R^K`:

```text
L = -log p_y,   g_k = p_k - 1{y=k},   h_k = p_k (1 - p_k)
F_0,k = log(prior_k)
```

`h_k` is the diagonal of the true softmax Hessian (`diag(p) - p p^T`) — the
standard GBDT approximation (LightGBM/XGBoost). Each round grows one tree
per class on column `k` of (g, h); each class's tree is fitted with exactly
the scalar Newton-target machinery above, so leaves (constant or linear over
`z_theta(x)`) carry over unchanged. Output transform: row-wise softmax.
Hessians are floored at 1e-12.

**Multi-output regression (vector leaves).** Targets and raw scores are
matrices `Y, F in R^{n x K}`, `g = F - Y`, `h = 1`, `F_0,k = mean(Y[:,k])`.
Unlike multiclass, **one shared tree per round** routes all outputs: splits
use the raw features (shared routing), and a leaf emits a vector. The split
gain sums the per-output Newton gains over a shared partition,

```text
gain = sum_k [ G_{k,L}^2/(H_{k,L}+lambda) + G_{k,R}^2/(H_{k,R}+lambda) ]
       - sum_k G_k^2/(H_k+lambda) ,
```

so a split is chosen to reduce all outputs' residuals jointly. A constant
vector leaf is the per-output Newton step `b_k = -G_k/(H_k+lambda)`. A linear
vector leaf solves, per leaf, `K` ridge problems over the shared embedding
`Z`; since `h = 1` the centered Gram `Z_c^T Z_c + lambda I` is identical
across outputs, so it is one factorization with `K` right-hand sides
`Z_c^T t_c` (Newton targets `t = -g/h` centered per output). The
extrapolation guard's `z_min/z_max` are the leaf's `Z` range, shared across
outputs. Output transform: identity.

The same vector-leaf machinery serves the other **constant-Hessian** losses
without change: multi-output Huber (`g = clip(F - Y, -delta, delta)`,
`F_0,k = median(Y[:,k])`) and quantile (`g = (1-alpha)` where `F >= Y` else
`-alpha`, `F_0,k = alpha`-quantile of `Y[:,k]`) keep `h = 1`, so only the
gradient and the per-output init score differ — the shared centered Gram and
the split scan are reused exactly. Losses with a non-constant Hessian (e.g.
multi-output Poisson) would break the shared factorization and are rejected.

**Label smoothing (classification).** Hard targets are softened before the
gradients: binary `y -> y(1-eps) + eps/2`, multiclass one-hot
`-> (1-eps) onehot + eps/K`, applied to both `F_0` and `g` (so
`g_k = p_k - target_k`). With `eps = 0` the objective is exactly the
unsmoothed one; `eps > 0` caps how confident the fitted probabilities can
become, a regularizer against over-confidence.

## Why encoder updates break stage-wise assumptions

The ensemble after `T` rounds is

```text
F_T(x) = F_0 + eta * sum_{t<=T} [ b_{t,l_t(x)} + w_{t,l_t(x)}^T z_theta(x) ] .
```

Every `w_{t,l}` was fitted against the value of `z_theta` **at round t**. If
theta is updated at round `T' > t`:

1. the outputs of all trees `t <= T'` change retroactively;
2. the cached raw scores `F` used to compute `g, h` no longer equal the model
   output, so subsequent gradients are computed at the wrong point;
3. the interpretation of boosting as coordinate descent in function space —
   each stage greedily fitting the current residual — no longer holds.

Handling this correctly requires re-evaluating (or re-fitting) earlier leaf
weights after each encoder update, i.e. alternating optimization with
prediction-cache invalidation. That is a roadmap item, not a v0 feature.

## Supervised encoder pretraining target

A *learned* encoder (the optional torch extras) is fit once, before boosting,
on a supervised target and then frozen — the fit-then-freeze rule above. The
target is the **negative gradient of the loss at the constant initial score
`F_0`**, i.e. the residual the first tree would chase:

```text
regression:   t = -g = y - mean(y)            (h = 1)
binary:       t = -g = y - sigmoid(F_0)
multiclass:   T = -g = onehot - softmax(F_0)  in R^{n x K},  F_0,k = log(prior_k)
multi-output: T = -g = Y - mean(Y)            in R^{n x K},  F_0,k = mean(Y[:,k])
```

A scalar target trains a `Linear(d, 1)` head on the embedding `z_theta(x)`; the
`(n, K)` matrix trains a `Linear(d, K)` head and the MSE is averaged over rows
and outputs, so the representation is pushed to be linearly predictive of every
class/output residual at once (the head is thrown away after fit). Each column
is standardized to unit variance so no class/output dominates the loss.

Two design choices worth recording:

- **Why `-g`, not the Newton target `-g/h`.** Pretraining learns a
  representation aligned with the loss's steepest-descent direction; the
  Hessian reweighting belongs to the leaf solve, not to feature learning. Using
  `-g` keeps scalar and vector targets consistent. At `F_0` the multiclass
  Hessian `h_k = p_k(1 - p_k)` is *column-constant* (because `softmax(F_0)` is
  the row-independent prior), so `-g/h` equals `-g` up to a per-column scale and
  **coincides with it after per-output standardization** — the two formulations
  are identical here.
- **At `F_0` the multiclass target is a centered one-hot.** Since
  `softmax(F_0)` does not depend on the row, `T = onehot - prior`; standardized,
  this is a scaled, centered class-membership indicator. Pretraining therefore
  teaches the encoder a representation from which class membership is linearly
  recoverable — exactly the signal the per-class leaves consume.

## Target-encoding representation (OOF)

The NumPy-only `target_encoding` encoder maps each selected numerical column at
one or more resolutions: the exact value, `round(x, k)` for an integer `k`
(including negative precisions), and empirical quantile bins (`"bin:n"`). For a
key `v`, scalar initial negative-gradient (pretraining) target `t_i = -g_i`
(not `-g_i / h_i`), non-negative sample weight `w_i`, and that table's
weighted prior `mu`, its empirical-Bayes mean is

```text
S_v = sum_{i: key(x_i)=v} w_i t_i
C_v = sum_{i: key(x_i)=v} w_i
TE(v) = (S_v + alpha mu) / (C_v + alpha).
```

An unknown key has `S_v = C_v = 0` and receives `mu` (also by convention when
`alpha=0`); a missing value is instead one learned NaN key. With
`add_count=True`, each mean is immediately followed by `log(1 + C_v)`. Output
order is column, then scale, then mean/count.

Training rows use shuffled, seeded K-fold cross-fitting. If `I_f` is fold `f`,
the representation of every `i in I_f` is computed from the table and prior
fit only on rows outside `I_f`:

```text
Z_i = TE_{-f}(key(x_i)),  i in I_f.
```

After producing all OOF rows, the encoder fits a separate full-training table
used by eval and prediction. Quantile boundaries follow the same rule: fold
tables learn boundaries without their held-out rows, while the retained table
learns them from all training rows.

With `backoff=True`, scales are ordered fine to coarse as supplied. If the
weighted count at one scale is below `min_count`, its mean is replaced by the
first later scale whose count reaches `min_count`; if none does, it receives
the prior. The optional count column continues to report the original scale's
count, so support remains inspectable.

The defaults `alpha=5`, `n_folds=5`, and `min_count=20` are placed operating
points, not established universal thresholds. In particular, `alpha=5` is
motivated by the S6E9 experiment and has not yet been shown to generalize.
Version 1 accepts only scalar targets; multiclass and multi-output target
matrices raise `NotImplementedError`.

## Limitations

- The Newton-target leaf fit is a second-order approximation for non-squared
  losses; no line search or leaf-wise damping beyond `λ` is performed.
- Histogram quantiles are computed once per `fit` on the full data
  (no per-node re-quantization).
- Native training routes missing values left at every split (no learned
  default direction); extracted external routes may carry per-node
  directions.
- The fixed `plr` encoder here is a simplified, unlearned piecewise-linear
  basis — not the full embedding of Gorishniy et al. (2022). The *learned*
  `torch_plr` is that full embedding (a per-feature Linear+ReLU over the basis,
  pretrained then frozen).
- The compatibility random projection to `max_leaf_emb_dim` preserves
  structure only in expectation; informative dimensions may be diluted.
  `leaf_reduction="target_correlation"` or a routed encoder can preserve a
  narrower supervised representation, while `"none"` accepts the full cost.
