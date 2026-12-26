# ADR 0015: Oblivious growth where nodes may skip a level

**Status:** Experimental, opt-in (2026-12-23). To be merged into `symmetric` or
removed once the comparison named below is in.

## Context

`grow_policy="symmetric"` (ADR 0006) picks one split per level and requires it to
be valid at every node of that level. One node that cannot take the split vetoes
it for all. As levels get deeper, fewer candidates survive, and growth often
stops early. CatBoost has no such veto: a node that a split does not divide
passes through unchanged.

## Decision

`grow_policy="oblivious"` keeps one shared split per level but lets a node sit a
level out when either side would have fewer than `min_samples_leaf` rows or no
Hessian mass to divide by. Such a
node adds zero to the level's summed gain and may split at a later level. When a
candidate is valid everywhere, both policies score it the same way.

The result is stored in the existing flat tree, so the file format is unchanged.
Categorical features route as ordered thresholds unless `level_cat_subsets` is on
([ADR 0016](0016-level-category-sets.md)), and multi-output targets are rejected, as
for `symmetric`.

## Evidence

Measured against leaf-wise trees, with the other experimental options on in both, on 72
public tables: see [design.md](../design.md#the-experimental-growth-options-together). A
comparison with `symmetric` alone has not been made with this implementation.
