# ADR 0018: Right-censored times (`RepLeafSurvival`)

**Status:** Proposed (2026-12-25). Experimental: not SemVer-gated until the defaults are
settled by the experiments named under "Open".

## Context

Survival data say for every row when it was last seen and whether the event happened then.
A row that left without the event is *censored*: its time is a lower bound. Leaving such rows
out, or treating their times as event times, biases every model. The regressor could do
neither better, so the library needs a loss, metrics, an estimator, and a rule for the target.

## Decision

- **One signed number per row inside the library**: the time of an event, minus the time of a
  censored row (the form of XGBoost and CatBoost). It fits the one-dimensional target that
  datasets, sampling, `refit_factor`, and saving already handle. Times must be positive,
  because zero has no sign.
- **The estimator is strict at the door.** `RepLeafSurvival.fit` also takes a DataFrame or a
  structured array with one bool and one numeric column. It refuses what could be read in two
  ways: two numeric columns, flags without times, dates and durations, unsigned integers without
  flags, a flag called "censored". Structured arrays may call it "cens" or "censor", because
  scikit-survival does so for the event. `sample_weight` can be given by name only, because
  `fit(X, time, event)` would otherwise drop the censored rows without a word.
- **Loss: Cox's partial likelihood with Efron's correction for ties** (`objective="cox"`).
  Case weights count inside the risk sets, not only as factors of the gradient. That is what
  `BaseObjective.weighted_grad_hess` is for: other losses keep the old rule, factor times
  gradient.
- **The Hessian is the expected number of events of a row, `E_i`**, not the diagonal of the
  true one as in XGBoost. The loss is not a sum over rows; with `E_i` it is bounded by one that
  is. In a constant leaf the bound has its minimum at `log(O / E)`, observed over expected
  events, so a leaf never raises the loss ([math](../math.md)). On 30 public tables the usual
  Newton step was 0.14% worse in the integrated Brier score (95% interval 0.02 to 0.26).
- **Defaults differ from the other estimators**: constant leaves, 8 of them, at least 10 rows each,
  learning rate 0.05, 80% of the rows and columns per tree, `min_data_per_group=20`. These are the
  settings of those runs. Linear leaves were 0.15% worse, 16 leaves 0.43% worse. 4 leaves were
  0.39% better without a linear start, but with one they were as good as 8, not better.
  `RepLeafSurvival` has a constructor of its own for this, without `objective`, `class_weight`, and
  `label_smoothing`.
- **All risk sums are kept in logarithms.** Scores can be any distance apart, and rows that
  remain after a high score has left are still compared with each other.
- **Leaves with next to no Hessian.** Rows that leave early have a Hessian near 0. A linear leaf
  did not shrink its level, so a leaf of such rows moved by hundreds.
  `EmbeddedLinearLeafModel.small_hessians` shrinks the level as in a constant leaf
  ([math](../math.md)). It is on for censored times only; other losses are unchanged bit for bit.
- **Metrics name what they need.** `BaseMetric.censored` and `BaseMetric.weighted` say whether a
  metric reads signed times and row weights. A built-in metric of the wrong kind is refused;
  metrics written by users are trusted. "cox_deviance" is the default for early stopping:
  "concordance" sees only the order and is noisy with few events.
- **Boosting starts from a linear Cox model** (`linear_start`, on by default). On 30 public tables
  (206 repeats of three folds) it lowered the integrated Brier score by 1.33% (95% interval 0.77 to
  2.01, median 0.77) and raised Harrell's C by 0.9 points against the same boosting without it, and
  it beat the linear model alone. With fewer than 500 events in the table, under 250 for training
  (13 tables), the gains were 2.3% and 1.6 points, but there the trees added nothing to the linear
  model. On the other 17 tables the gain was 0.57%, which missed the bar set for that group. This
  was measured with a prototype that has the same loss, leaves and tree settings, always with early
  stopping. Design choices that have not been tested one by one:
  - Training rows start from the score of a model that did not see them (five folds). Scores
    fitted to the rows themselves look too good, and the trees would correct too little.
  - The penalty is chosen by the same folds; no `eval_set` is needed.
  - Early stopping may keep no tree at all (`best_iteration_ == 0`), because the start is a model
    of its own.
  - "No effect" is a candidate for the penalty; copies of a row share a fold; a few values that
    lie absurdly far out are pulled in before a column is standardized; events set the unit of
    the weights; tables of more than a million cells choose the penalty on a sample.
- **Fold models** (`n_folds`, off by default). `fit` without an `eval_set` trains one model per
  part of the rows, stops it by that part, and predicts with the mean. On the same 30 tables, new
  repeats, four of them lowered the integrated Brier score by 0.73% (95% interval 0.49 to 1.00)
  and raised Harrell's C by 0.5 points against one split. One model trained on all rows, for the
  rounds that cross-fitting chose, gained less (0.56%), and `refit_factor=1` least (0.17%). With
  fewer than 500 events none of them was shown to beat the linear model on all rows. Each row
  enters the baseline with the score of the model that did not learn from it. Such a model is a
  directory of model directories (format v12).
  Copies of a row on both sides of a split stop a model far too late, so equal rows share a part.
  In a table with few, coarse columns, equal rows are often different people, and keeping them
  together stopped the models far too early. So equal rows are divided like all others where rows
  with the same columns have different targets. The runs on the 30 tables are older than this rule.
- **Effects that change over time** (`time_varying`, off by default). A second score `G` enters the
  hazard as `exp(F + a(t) G)`, with `a(t)` constant in 16 blocks of time, so that the loss is a sum
  of Cox losses. A round keeps only the better of a tree for `F` and one for `G`; otherwise a `G`
  with nothing to learn stops the training of `F` early. On the 30 tables, four fold models with
  two scores each had a 0.40% lower integrated Brier score (95% interval 0.22 to 0.60) than four
  with one. On ten other tables they were 0.21% better (0.05 to 0.41; better on seven). It stays
  off because it takes two to five times as long. `predict` is the score of the row with a constant
  effect whose curve has the same mean: the mean hazard ratio, tried first, ranked rows worse than
  one score did where hazards cross.
- **Curves** use Breslow's baseline with the same treatment of ties, estimated from the
  training rows with the scores the trees saw, and the rounds that prediction uses. Times after
  the end of the follow-up give NaN, not a flat line.

## Final check

Ten public tables (408 to 26,574 rows) were kept back until all of this was decided. The rules were
written before the run, and it was read once. Four fold models with one score each, everything else
default, against rivals that were tuned on held-out rows; differences of the integrated Brier score
in log percent with 95% intervals over the tables, negative is better for us:

| Rival | Difference | Tables better |
|---|---|---|
| CatBoost Cox, best of 8 | -2.48 (-3.43 to -1.59) | 10 |
| XGBoost Cox, best of 8 | -1.64 (-2.64 to -0.78) | 10 |
| XGBoost AFT, best of 8 | -0.72 (-1.17 to -0.27) | 9 |
| scikit-survival boosting | -1.83 (-2.78 to -1.04) | 10 |
| scikit-survival forest, best of 3 | -4.01 (-5.99 to -2.15) | 10 |
| CatBoost Cox with four fold models | -1.47 (-2.23 to -0.80) | 10 |
| XGBoost Cox with four fold models | -0.80 (-1.51 to -0.24) | 9 |
| the linear model alone, all rows | -1.35 (-3.20 to -0.29), median -0.52 | 9 |
| this estimator with one split | -0.93 (-1.65 to -0.41) | 10 |

A review then found that copies of a row could be on both sides of a split (see fold models above).
The numbers are those of a repeat with the repaired code; none moved by more than 0.02.

The curves of every rival and of the estimator with one split were corrected on held-out rows; with
fold models of our own there are none left for that. This helped AFT (by 1.4%) but not the others
(0.1% to 0.4% worse). With every model's own curves the difference to XGBoost Cox with four fold
models is -0.43 (-1.19 to 0.16; 7 tables), and its concordance is level as well, so there is no
clear difference to it. CatBoost with four fold models: -1.26 (-2.29 to -0.35).

With one split the estimator was level with XGBoost's AFT and with the linear model, and clearly
ahead only of CatBoost and of the forest. A second run
on the same tables gave the rivals wider grids, because the largest AFT scale and forest leaf had
been chosen most often. The differences stayed (AFT -0.76, Cox -1.52, forest -5.16). AFT with four
fold models was level with ours: 0.03 (-0.45 to 0.69), better for us on seven tables. So against
AFT the fold models may be the whole reason. These tables are now used up.

## Consequences

- Times without flags are accepted with a warning, because a table without censoring is rare and a
  forgotten flag is not.
- A `fit` that fails leaves the earlier model as it was. New trees with the baseline of an earlier
  fit would give wrong curves without an error.
- The regressor refuses `objective="cox"`; `RepLeafSurvival` has no other loss.
- XGBoost's Cox gradient depends on the order of tied rows (seen in our cross-check with ties);
  without ties the two agree.
- Not covered: left truncation, intervals, competing risks, rows that change over time.

- Other libraries can be given such a start by hand (`base_margin` in XGBoost). The gain is that
  of the linear part, not of better trees.
- The linear part takes about 1 s for 10,000 rows and 30 columns, and 7 s for 100,000 and 50 (one
  thread of a laptop).

## Open

- Linear leaves are refused. They did not help on the 30 tables, and in a leaf where next to no
  events were expected their slopes have no bound (scores of 170 in a test).
- Without an `eval_set` and without `n_folds` all trees are kept, although small tables would be
  better off without them. `n_folds=4` is better, but as a default it would need early stopping and
  four times the work, so the guide recommends it instead.
- Only 8 leaves and 4 were compared with a linear start; 4 were as good, not better.
