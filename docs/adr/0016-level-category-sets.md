# ADR 0016: One category set per level in symmetric trees

**Status:** Accepted as an experimental, opt-in feature (2026-12-24). Off by default.
Extends decision 5 of [ADR 0006](0006-tree-growth-policies.md).

## Context

Leaf-wise and depth-wise trees split a categorical feature into two sets of
categories. `grow_policy="symmetric"` could not: it cut the category codes as if
they were ordered numbers. The order of the codes is arbitrary (alphabetical), so
separating an unordered grouping took several levels.

A research trainer outside the library was run with and without one set per level,
all else equal. The number is the change in test loss; negative is better.

| Tables with categorical columns | Mean | 95% interval | Median | Tables improved |
|---|---|---|---|---|
| 21 tables that no design choice had seen | -3.95% | -7.1% to -0.7% | -1.0% | 86% |
| 19 development tables | -0.2% | includes 0 | | |

Three tables carry much of the first row: without them its mean is -1.6%. The
trainer differs from this library in two ways that matter here. It asked for 10 rows
per category, where `min_data_per_group` defaults to 100. And it did not enforce
`min_samples_leaf` in symmetric trees, so no node could veto a set. This
implementation was measured later, on 40 tables with categorical columns: see
[design.md](../design.md#the-experimental-growth-options-together).

## Decision

- `level_cat_subsets=True` lets a level of a tree grown with `"symmetric"` or
  `"oblivious"` ([ADR 0015](0015-oblivious-growth.md)) choose a set of categories. The
  scan has the form of the per-node scan: order the categories by
  gradient over smoothed Hessian, then try every prefix from both ends. The order
  comes from sums over all nodes of the level. A set is scored by the sum of the
  nodes' own gains, as a numeric cut is.
- **The rules are those of the leaf-wise scan.** Missing values join the left set.
  Unseen categories are missing, so they go left too. Categories below
  `min_data_per_group` go right, `max_cat_threshold` caps the set, and at least two
  eligible categories are needed. There is no extra L2. On a level of one node both
  scans choose the same split.
- `min_samples_leaf` must hold at every node, as for numeric cuts. With `"symmetric"` a
  set that is invalid at one node is dropped for the whole level. With `"oblivious"` that
  node adds zero to the score and sits the level out.
- A categorical feature offers sets only, never an ordered cut as well. Features with
  more than `max_bins` categories keep the ordered cut.
- The level search returns `(feature, cut)`, where `cut` is a bin index or an array of
  codes. It stays one host-side NumPy function for all backends, so the Rust and CUDA
  kernels are unchanged.
- The set is written to `Tree.left_categories` of every node of the level that is split.
  Routing and the file format do not change.
- `"leafwise"` and `"depthwise"` choose a set per node with or without the option and
  ignore it, as they ignore other settings that do not concern them.

## Consequences

- With the option off, trees and predictions are bit-for-bit what they were. Saved
  models gain one entry in `model_config.json`, the parameter itself.
- **The default guard is strict for small tables.** A column with fewer than two
  categories of 100 rows is not split at all, while the ordered cut has no such limit.
  Turning the option on without lowering `min_data_per_group` can therefore lose a
  column.
- **The order of the categories is the same at every level of a symmetric tree**, because
  the nodes of a level together hold all rows of the tree. (Oblivious trees come close:
  nodes that are too small to split leave the level, and their rows with them.) An
  effect of the categories that changes sign with another feature cancels in these sums,
  and the scan mostly misses it. Leaf-wise trees sort again in each node and find it.
- Symmetric trees now have many more candidates in a column with many categories. Such
  a column can win a level by chance, which is what the guards are for.

The default stays off until the library itself is compared on real tables.
