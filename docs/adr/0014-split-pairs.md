# ADR 0014: Pair columns as split candidates

**Status:** Accepted as an experimental, opt-in feature (2026-12-23). Off by default.

## Context

An axis-aligned tree approximates a boundary such as `x_i > x_j` or a product
effect with a staircase of splits. Linear leaves do not remove that cost: they
act inside a leaf that raw splits have already carved out.

The first screen of `experiments/strong/LOG.md` (37 public tables, one seed)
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
- Each tree stores the definitions it splits on (`Tree.split_pairs`), and
  `Tree.apply` computes them. Training, evaluation and prediction therefore share
  one code path, and the split kernels are unchanged.
- An undefined value (missing input, near-zero denominator, overflow) is missing
  and routes left like any other missing value.
- Models that use a pair write format v10. All others keep their earlier format.
- Random draws use their own stream, so row and column sampling are the same with
  and without pairs, and `split_pairs=0` is bit-for-bit the previous behaviour.

## Consequences

Training bins the new columns once per tree and copies the binned matrix, which
costs `O(n_rows * n_features)` per tree. The CUDA backend keeps one resident
matrix per fit, so it rejects `split_pairs`. Importances credit half of a pair
split to each of its two features.

The default stays off until a replicated comparison supports a change.
