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

rng = np.random.default_rng(0)
X = rng.normal(size=(600, 4))
event_time = rng.exponential(np.exp(-X[:, 0]))      # known in this example only
left_at = rng.exponential(2.0, size=600)            # when the row left the study
y = pd.DataFrame({"event": event_time <= left_at, "time": np.minimum(event_time, left_at)})

model = RepLeafSurvival(n_estimators=300, learning_rate=0.05, num_leaves=8,
                        leaf_model="constant", early_stopping_rounds=30)
model.fit(X[:400], y[:400], eval_set=[(X[400:500], y[400:500])])

risk = model.predict(X[500:])                       # higher = event expected earlier
model.score(X[500:], y[500:])                       # concordance index, 0.5 = chance
curves = model.predict_survival_function(X[500:], times=[0.5, 1.0, 2.0])
```

## The target

| Form | Meaning |
|---|---|
| DataFrame or structured array with one bool and one numeric column | bool: True = the event happened; number: the time. Structured arrays from scikit-survival work as they are. |
| one number per row | the time if the event happened, minus the time if the row is censored: `np.where(event, time, -time)`. Use this inside a `RepLeafDataset`. |

- Times must be positive numbers. Convert dates and durations first, for example `(end - start).dt.days`.
- Flags stored as 0 and 1 become bool by comparison: `y["event"] == 1`.
- `fit(X, time, event)` is an error. Time and event go together into `y`.

## What the numbers mean

- `predict` gives the logarithm of the hazard relative to a common baseline. A difference of 0.7
  doubles the hazard. The level itself has no meaning.
- `predict_survival_function` gives the chance of no event up to each time. The model assumes
  that the ratio of the hazards of two rows stays the same over time. Where this is wrong, the
  order of the rows can still be good while the curves are off.
- Columns for times after the end of the follow-up of the training rows are NaN.

## Settings

- `eval_metric`: `"cox_deviance"` (default) or `"concordance"`. Prefer the default for early
  stopping; concordance is noisy when there are few events.
- What counts is the number of **events**, not of rows. With fewer than a few hundred events use
  small trees and a low learning rate.
- `sample_weight` counts inside the risk sets as well. `eval_set` items may be datasets with
  weights; both built-in metrics use them.

Not covered: rows that enter late, events known only to lie in an interval, competing events, and
columns that change over time. Reasons for the design: [ADR 0018](adr/0018-censored-times.md).
