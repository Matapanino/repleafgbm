# ADR 0014: Pair columns as split candidates

**Status:** Accepted as an experimental, opt-in feature (2026-12-23). Off by default.

## Context

An axis-aligned tree approximates a boundary such as `x_i > x_j` or a product
effect with a staircase of splits. Linear leaves do not remove that cost: they
act inside a leaf that raw splits have already carved out.

A first screen (37 public tables, one seed)
compared a research trainer with and without such columns, at equal row and
column sampling:

| Arm | Reference | Mean test loss | 90% interval | Tables improved |
|---|---|---|---|---|
| constant leaves, all pair kinds, drawn by gain | the same without pairs | -2.0% | -3.2% to -1.0% | 65% |
| path-linear leaves, same pairs | the same without pairs | -2.3% | -3.6% to -0.9% | 65% |
| constant leaves, pairs drawn uniformly | the same without pairs | -0.3% | -2.5% to +2.7% | 65% |
| constant leaves, 80% of pairs kept | the same without pairs | -1.2% | -3.6% to +2.0% | 57% |

The first two rows are the best of several pair arms, so their size is
optimistic until it is replicated on other seeds. None of these arms was shown
to beat CatBoost. The screen used the research trainer, not this implementation.

This implementation was measured later, together with the other growth options, on 72
tables: see [design.md](../design.md#the-experimental-growth-options-together).

## Decision

- `split_pairs` offers every tree extra columns: difference, product, ratio, or
  a random weighted sum of two raw numerical features. It is a multiple of the
  number of numerical routing features, capped at 400 columns.
- Pairs are redrawn for each tree. Half of the drawing probability is uniform
  and half follows earned split gain. `split_pair_keep` carries the best share
  into the next tree.
- **Routing stays a function of raw features.** A pair column is computed from
  one row of raw values. No split ever reads an encoder output, and the encoder
  stays frozen. This keeps the separation of ADR 0001.
- Each tree stores the definitions it splits on (`Tree.split_pairs`). Training
  bins the columns that `SplitPairs.compute` returns, and `Tree.apply` compares the
  same columns with the thresholds. The split kernels are unchanged.
- Different columns often give the same partition (`a - b` and `b - a`). While pairs
  are on, gradients and Hessians are rounded for split search to a power-of-two grid
  on which sums are exact, so such ties are exact and every backend picks the same
  column. Leaf values use the unrounded gradients.
- An undefined value (missing input, near-zero denominator, overflow) is missing
  and routes left like any other missing value.
- Models that use a pair write format v10. All others keep their earlier format.
- With an integer `random_state`, pair draws use their own stream, so row and column
  sampling are the same with and without pairs. `split_pairs=0` is bit-for-bit the
  previous behaviour.
- `colsample_bytree` samples raw columns only. A pair may use a raw feature that the
  tree did not sample, so `sampled_features_` does not list every feature it reads.

## Consequences

Training is slower. Every tree computes quantiles for each pair column over all rows,
bins it, and copies the binned matrix. In one small case (2,000 rows, 40 features, 50
trees) a fit took about ten times as long. A lower learning rate and `refit_factor`
multiply this further; [design.md](../design.md) has an example with all options on.

Memory peaks while the pair columns of a tree are binned. Per row that is 8 bytes for
every pair value, 2 for every raw bin, 2 for every pair bin, and 2 for every column of the
joined matrix. For 1M rows, 400 numerical features and the 400-pair cap this makes
3.2 + 0.8 + 0.8 + 1.6 = 6.4 GB, on top of the 3.2 GB of the raw features themselves. While
the tree grows, 2.4 GB remain: the raw bins and the joined matrix. From
`repleafgbm-native` 0.5.0 on, the pair bins are written straight into the joined matrix, so
the peak is 5.6 GB plus one column of sort space per thread.

The CUDA backend keeps one resident
matrix per fit, so it rejects `split_pairs`. Importances credit half of a pair
split to each of its two features.

The default stays off until a replicated comparison supports a change.
