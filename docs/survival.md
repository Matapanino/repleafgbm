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

model = RepLeafSurvival(n_estimators=1000, early_stopping_rounds=50)
model.fit(X[:400], y[:400], eval_set=[(X[400:500], y[400:500])])

risk = model.predict(X[500:])                       # higher = event expected earlier
model.score(X[500:], y[500:])                       # concordance index, 0.5 = chance
curves = model.predict_survival_function(X[500:], times=[0.5, 1.0, 2.0])

signed = encode_survival_target(y["event"], y["time"])   # the same target as one column
```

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

## What the numbers mean

- `predict` gives the logarithm of the hazard relative to a common baseline. A difference of 0.7
  doubles the hazard. The level itself has no meaning.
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
Brier score by 1.3% on average, and by 2.3% on the 13 tables with fewer than 500 events. On those
small tables the trees added nothing to the linear model on average; so with few events, pass an
`eval_set` with `early_stopping_rounds`. If no tree helps, `best_iteration_` is 0 and the
prediction is the linear model alone.

- `model.linear_start_.penalty_` is the penalty that five-fold cross-fitting chose. Each training row
  gives the trees the score of a linear model that did not see it.
- Feature importances and the leaves describe the trees only, not the linear part.
- `linear_start=False` gives plain boosting.

## Settings

- What counts is the number of **events**, not of rows. With fewer than a few hundred events use
  small trees and a low learning rate, and raise `min_samples_leaf` when events are rare: it counts
  rows.
- Categories with fewer than `min_data_per_group` rows (20 here, 100 in the other estimators) are
  not split off by the trees, and with two categories the whole column is ignored if one of them is
  that small. The linear start still sees them.
- The defaults are not those of the other estimators: 8 constant leaves, learning rate 0.05, and
  80% of the rows and columns per tree.
- `eval_metric`: `"cox_deviance"` (default) or `"concordance"`. Prefer the default for early
  stopping; concordance is noisy when there are few events. A function of your own is minimized;
  write `make_metric(f, minimize=False)` if higher is better.
- `sample_weight` counts inside the risk sets as well. `eval_set` items may be datasets with
  weights; both built-in metrics use them.

Not covered: rows that enter late, events known only to lie in an interval, competing events, and
columns that change over time. Reasons for the design: [ADR 0018](adr/0018-censored-times.md).
