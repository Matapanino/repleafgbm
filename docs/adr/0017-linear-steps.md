# ADR 0017: Straight-line steps before each tree

**Status:** Accepted as an experimental, opt-in feature (2026-12-25). Off by default.

## Context

A tree follows a straight effect with a staircase. Linear leaves help only inside
regions that raw splits have already carved out. Component-wise linear boosting
(`glmboost`) has the opposite weakness: it sees nothing but straight effects.

A research trainer outside the library took a few linear steps before each tree and
left the rest to the trees. The numbers are the change in test loss; negative is better.

| Tables | Version of the lines | Mean | 95% interval | Median | Tables improved |
|---|---|---|---|---|---|
| 13 development tables, regression | this one | -1.6% | -5.6% to +2.6% | -1.1% | 10 |
| 19 development tables, two classes | this one | -0.1% | -1.0% to +0.9% | 0.0% | 9 |
| 14 new tables, regression | larger | -5.1% | -10.1% to +0.2% | -1.1% | 12 |
| 15 new tables, two classes | larger | -0.1% | -0.7% to +0.6% | 0.0% | 5 |

The larger version also draws lines inside nodes and on pair columns. Over 72 tables it
was 0.6% better than this one, mostly on two tables. So lines help regression and do
little for classification, and one table with almost no noise (visualizing_soil) got
18% worse. This implementation was measured later, on 61 tables:
see [design.md](../design.md#the-experimental-growth-options-together).

## Decision

- `linear_steps=k` takes up to `k` steps before each tree. Each step picks the raw
  numerical column whose straight line lowers the loss most, and adds a tenth of that line
  to the model. Gradients are then recomputed and the tree is grown on what is left.
- The step size does not follow `learning_rate`. A line has one coefficient per step, and
  a tenth is what the trainer used at learning rates 0.05 and 0.025.
- **A line is a table over the histogram bins of one column**: the standardized mean value
  of the bin (cut at 5), or the normal score of its rank. It reads nothing that a split
  could not read. Trees can undo any part of it, values beyond the training range get
  the effect of the last bin, and a missing value counts as an average row.
- Two checks refuse a line. It must carry 85% of what eight groups of about equally many
  rows of the column explain, less what they explain by luck; otherwise the effect is bent
  or stepped and is left to the trees. And the whole line must lower the loss, as the
  round's gradients and Hessians describe it, on the training rows outside the round's
  sample. `linear_steps` therefore requires row sampling. Refused lines do not count
  towards `k`.
- Lines ignore `colsample_bytree`: every numerical column is a candidate in every round.
- The sums per bin come from the histogram kernel of the split backend, which NumPy and
  Rust compute bit for bit alike; everything after them is one NumPy function. Both
  backends therefore give the same lines. The Hessian is held within a round, so each
  further step costs a few vector operations. In three trials the added time per round
  was 7% (5,000 rows, 500 columns), 19% (100,000 rows, 30 columns), and 24% (8,000 rows,
  50 columns).
- Regression with one target and binary classification only. Other fits raise
  `NotImplementedError`, and so does the quantile loss: its Hessian is a convention, so the
  size of a step and the check on the other rows would mean nothing. In a review, lines
  under that loss raised it on those rows in half of the rounds.
- Models with lines write format v11 and `linear_terms.npz`. All others keep their format.
  `linear_steps=0` is bit-for-bit the previous behaviour.

## Consequences

Routing stays a function of raw features, and the encoder stays frozen: this keeps the
separation of ADR 0001. Lines are not part of trees, so feature importances do not show
them; `booster_.linear_terms_` lists every step.
