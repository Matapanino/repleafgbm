# Survival analysis with `RepLeafSurvival`

Use it when the question is *how long until something happens*, and for some rows it has not
happened yet (patients who left the study, customers who are still there). Those rows are
*censored*. They belong into the training data: they say that nothing happened up to then.

`RepLeafSurvival` is experimental: its defaults may still change.

## Train and predict

```python
import numpy as np
import pandas as pd
from repleafgbm import RepLeafSurvival
from repleafgbm.survival import encode_survival_target

rng = np.random.default_rng(0)
X = rng.normal(size=(600, 4))
event_time = rng.exponential(np.exp(-X[:, 0]))      # known in this example only
left_at = rng.exponential(2.0, size=600)            # when the row left the study
y = pd.DataFrame({"event": event_time <= left_at, "time": np.minimum(event_time, left_at)})

model = RepLeafSurvival(n_estimators=1000, early_stopping_rounds=50, n_folds=4)
model.fit(X[:500], y[:500])                         # all rows you have for training, no eval_set

risk = model.predict(X[500:])                       # higher = event expected earlier
model.score(X[500:], y[500:])                       # concordance index, 0.5 = chance
curves = model.predict_survival_function(X[500:], times=[0.5, 1.0, 2.0])

signed = encode_survival_target(y["event"], y["time"])   # the same target as one column
```

`n_folds=4` trains four models and predicts with their mean ([why](#fold-models)). This is more
accurate than one split for early stopping. It is not the default, because it takes three to four
times as long and needs `early_stopping_rounds`.

## How accurate it is

We compared the model above (with `n_estimators=2000`) with other libraries on ten public tables
that were not used for development: 408 to 26,574 rows, 262 to 5,616 events. The rules were written
down before the run.

| Compared with | Integrated Brier score | better on | Concordance index | better on |
|---|---|---|---|---|
| CatBoost, Cox, best of 8 settings | 2.4% lower | 10 of 10 | 1.9 points higher | 10 of 10 |
| XGBoost, Cox, best of 8 | 1.6% lower | 10 | 0.8 points higher | 9 |
| XGBoost, AFT, best of 8 | 0.7% lower | 9 | 0.3 points higher | 8 |
| scikit-survival, gradient boosting | 1.8% lower | 10 | 0.8 points higher | 10 |
| scikit-survival, random forest, best of 3 | 3.9% lower | 10 | 1.0 points higher | 9 |

These are means over the tables. How to read them:

- The differences are small. Try the linear model alone too: it was behind by 0.5% in the median
  and 1.3% on average.
- The other libraries learned from three quarters of the training rows. They used the rest to stop,
  to choose their settings and to correct their curves. With `n_folds` our model learned from all
  rows. Without it only CatBoost and the forest were clearly behind.
- When CatBoost and XGBoost got four fold models too, XGBoost's AFT was level with ours. XGBoost
  with Cox's loss was behind by 0.4% to 0.8%, depending on how its curves are made, which is no
  clear difference. CatBoost was behind by 1.2% to 1.5%.
- Part of the lead probably comes from the [linear start](#the-linear-start), which other libraries
  can be given by hand.
- Wider grids for XGBoost and the forest, tried afterwards on the same tables, did not change the
  picture. Still, these are ten tables and one learning rate per library: on your data another
  library can win.

## The target

| Form | Meaning |
|---|---|
| DataFrame or structured array with one bool and one numeric column | bool: True = the event happened; number: the time. Structured arrays from scikit-survival work as they are. |
| one signed number per row | the time if the event happened, minus the time if the row is censored. `encode_survival_target(event, time)` makes it. Use this inside a `RepLeafDataset`. |

- Times must be positive numbers. Convert dates and durations first, for example `(end - start).dt.days`.
  Give events at time 0 a small time below all others; dropping them would hide the earliest events.
- The flag must be True where the event happened. Compare numbers and text with the value that
  means it: `y["status"] == "dead"`. In many tables made with R that value is 2, not 1. Drop rows
  without a status first: a comparison makes them False, which means censored.
- `np.where(event, time, -time)` is a trap: it takes any number but 0 for an event, and minus an
  unsigned time is a huge time.
- Times alone, without flags, mean that every row had the event. You get a warning.
- `fit(X, time, event)` is an error. Time and event go together into `y`.

## What the model assumes

- **Rows leave for reasons that do not depend on their risk**, once the columns are known. If people
  leave because they get worse, the curves are too good.
- **There is one kind of event.** If something else can end the wait (a transplant before death) and
  you code it as censored, one minus the curve is *not* the chance of the event. It overstates it.
- **The ratio of the hazards of two rows stays the same over time.** Where this is wrong, the order
  of the rows can still be good while the curves are off.
  [`time_varying=True`](#effects-that-change-over-time) does without this assumption.

## What the numbers mean

- `predict` gives the logarithm of the hazard relative to a common baseline. A difference of 0.7
  doubles the hazard (not with `time_varying`). The level itself has no meaning.
- `predict_survival_function` gives the chance of no event up to each time. Times after the end of
  the follow-up are NaN. Shortly before it only few rows are left, so do not rely on the curves
  there either.
- The curves of all rows lie too close together after too few rounds, and too far apart after too
  many. Use early stopping, see that `best_iteration_` stays below `n_estimators`, and compare the
  curves with held-out rows.
- Weights change the curves: they describe the weighted rows. Do not give events a higher weight if
  you need probabilities.
- `cox_deviance` grows with the number of rows. Compare its values on the same rows only.
- `repleafgbm.survival.concordance_index(signed, risk)` scores the predictions of any model for
  which higher means earlier. If a model predicts times, pass minus its predictions.
- `Pipeline` and `GridSearchCV` pass on `predict` and `score` only. For curves use
  `search.best_estimator_` or `pipe[-1].predict_survival_function(pipe[:-1].transform(X))`.

## The linear start

Before the first tree the model fits a linear Cox model with a ridge penalty, and the trees learn
what it misses (`linear_start=True`, the default). On 30 public tables this lowered the integrated
Brier score by 1.3% on average (median 0.8%), and by 2.3% on the 13 tables with the fewest events:
under 500 in the table, so fewer than 250 to train on.

On those small tables the trees added nothing to the linear model on average. Without an `eval_set`
nothing checks whether trees help, and all `n_estimators` are kept. With few events, either

- set `n_estimators=0`: the linear model alone, from all rows; or
- set `n_folds=4` and `early_stopping_rounds`. A fold model whose trees do not help keeps none.

What the linear part sees:

- One straight line per number. Take the logarithm of a strongly skewed column first; otherwise most
  rows look alike to it.
- Numbers that stand for groups (tissue type 1, 2, 3) must be a `category` or text, or they get one
  line through all groups.
- Missing values count as the median and get a flag. A code such as -999 is a number like any
  other; replace it by NaN.
- Each training row gives the trees the score of a linear model that did not see it (five folds).
  Identical rows share a fold, but several similar rows of one person do not; keep one row per
  person, or the penalty comes out too weak.

How to read it:

- `model.linear_start_.coef_` are not hazard ratios: columns are standardized, every level has a
  column of its own without a reference level, all are shrunk, and the trees bend the lines.
- Feature importances and the leaves describe the trees only. An importance of 0 does not mean that
  a column has no effect; `model.summary()` names the strongest columns of the linear part.
- `linear_start_.penalty_` is the penalty that cross-fitting chose, or None if no line predicted
  rows it had not seen. `linear_start=False` gives plain boosting.

## Fold models

One split for early stopping costs twice: the held-out rows teach the model nothing, and chance
decides which rows they are:

```python
model = RepLeafSurvival(n_estimators=1000, early_stopping_rounds=50)
model.fit(X[:400], y[:400], eval_set=[(X[400:500], y[400:500])])     # one split
```

With `n_folds`, as in the [first example](#train-and-predict), every row is used for both. This
divides the rows into four parts with about equal numbers of events and trains four models. Each one
leaves out another part and stops by it. `predict` is the mean of the four scores, each centred on
the rows given to `fit`. The curves use one baseline from all rows, where every row has the score
of the model that did not learn from it.

What is known:

- On 30 public tables four fold models predicted better than one split into training and held-out
  rows: the integrated Brier score was lower on 29 of them, by 0.7% on average. On the ten tables
  [above](#how-accurate-it-is) it was lower on all ten, by 0.6% to 0.9%.
- With fewer than about 500 events they were not shown to beat the linear model alone
  (`n_estimators=0`, trained on all rows).
- Training takes three to four times as long as with one split.
- Eight fold models were no better than four on the 30 tables, for twice the time.

How to use it:

- `fold_models_` holds the models, each an ordinary `RepLeafSurvival`. `best_iteration_` (rounded),
  `best_score_` and the importances are means over them, and `evals_result_` has one entry per
  model. `booster_` and `linear_start_` exist only in the single models.
- `best_score_` is a little too good, because the same rows chose the number of trees. Keep a test
  set.
- The parts are drawn from `random_state`. Rows of one person can end up in different parts, and
  early stopping can then come too late; keep one row per person. For a bootstrap sample, keep each
  row once and pass the counts as `sample_weight`.
- Equal rows stay in one part, unless other rows with the same columns have another target. Then they
  may be different people, as in a table with few, coarse columns, and are divided like all others.
- `n_folds` excludes `eval_set` and `refit_factor`, and needs at least as many events as folds,
  where copies count once.

## Effects that change over time

A treatment may help at first and harm later; a risk factor may lose its force. With one score per
row the model can only learn an average. With `time_varying` it learns two:

```python
model = RepLeafSurvival(n_estimators=1000, early_stopping_rounds=50, n_folds=4, time_varying=True)
model.fit(X[:500], y[:500])
curves = model.predict_survival_function(X[500:], times=[0.5, 1.0, 2.0])   # these may cross
```

The hazard is `h0(t) * exp(F(x) + a(t) * G(x))`. `a(t)` rises from the early to the late events, so a
row with a positive `G` has more of its risk late. Each round adds one tree, to the score that gains
more. The linear start belongs to `F`.

What is known:

- Together with `n_folds=4` the integrated Brier score was 0.4% lower than with one score on the 30
  public tables of the development (lower on 26), and 0.2% lower on
  [ten others](#how-accurate-it-is) (lower on seven).
- With fewer than about 500 events it was not shown to beat the linear model alone
  (`n_estimators=0`).
- Training takes about two to five times as long. The factor is largest on small tables.

How to use it:

- `predict` sums up a row's curve in one number: the log relative hazard of the row with a constant
  effect whose curve has the same mean. It orders rows by their mean chance of no event at up
  to 16 times, between which equal numbers of training events lie. So early times count more where
  events are frequent. Where hazards cross, the order at one time can be another; for a question about
  one time use `predict_survival_function`.
- The size of a difference between two values of `predict` means the ratio of two hazards only where
  effects do not change.
- `eval_metric` must be `"cox_deviance"`, the default.
- There is no `log_baseline_cumulative_hazard_`, because no baseline could be added to `predict`.
- Keep `learning_rate` at 0.3 or less. At higher rates small leaves can drive the second score to
  huge values.

## Settings

- What counts is the number of **events**, not of rows. With fewer than a few hundred events use
  small trees and a low learning rate, and raise `min_samples_leaf` when events are rare: it counts
  rows.
- Categories with fewer than `min_data_per_group` rows (20 here, 100 in the other estimators) are
  not split off by the trees, and with two categories the whole column is ignored if one of them is
  that small. The linear start still sees them.
- The defaults are not those of the other estimators: 8 constant leaves, at least 10 rows
  per leaf, learning rate 0.05, and 80% of the rows and columns per tree.
- `eval_metric`: `"cox_deviance"` (default) or `"concordance"`. Prefer the default for early
  stopping; concordance is noisy when there are few events. A function of your own is minimized;
  write `make_metric(f, minimize=False)` if higher is better.
- `sample_weight` counts inside the risk sets as well. `eval_set` items may be datasets with
  weights; both built-in metrics use them.

Not covered: rows that enter late, events known only to lie in an interval, competing events, and
columns that change over time. Reasons for the design: [ADR 0018](adr/0018-censored-times.md).
