# Survival analysis: experiment log

Tables: 40 public ones (notes/survival-research/04-benchmark.md, prepared by `tables.py`): 30 for development, 10 kept back.
The kept-back tables are opened once, at the end, with one frozen model. No model is fitted on the laptop.

## sv1: every idea alone (rules written 2026-12-25 09:15, before any result)

**Question.** Which of 25 ideas (and three controls) improves the base `log` (Cox, Hessian E, exact leaf values, one fixed setting)? And how far is
the base from the rivals at sensible settings? `arms_sv1.py`.

**Design.** 30 development tables. Outer 3 folds, events spread evenly; 10 repeats under 500 events, 5 up to 2,500, 2 above.
A quarter of the other rows chooses the number of rounds and repairs the curves, in the same way for every model
(`scoring.recalibrate`). Same rows for every arm. A fit that fails is scored as Kaplan-Meier's curve and counted.

**Scores.** Per table, the mean over all folds and repeats; every table has one vote.
- `dI` = 100 log(IBS of the arm / IBS of the base). Lower is better. Curves.
- `dC` = 100 (Harrell's C of the arm - of the base). Higher is better. Order.
- `dN` = 100 (grouped negative log likelihood per row, lower is better), reported only. Uno's C is reported only.

**Rule.** An idea goes on to the next run if one of the two scores is better and the other is not worse. Better: one-sided
signed-rank test over the tables, p < 0.025. Worse: the same test the other way, p < 0.025. The means are reported, not used: one
table can carry a mean. This is a filter, not evidence: of 25 useless ideas about one gets through. The next run uses new repeats
and combinations. On the 13 tables under 500 events alone an idea can go on, for small tables only, with p < 0.005 for better.

An arm that adds something to another arm must also beat that arm by the same rule: `start_seen`, `start_frailty` against `start`;
`hazard_start` against `start` and `hazard`; `linear_leaf` against `mm` (it has no exact leaf values); `events5` against `rows5`;
`hazard` against `hazard1`, or its gain is not due to effects that change with time. `placebo` is the base with other random
numbers: its row shows how large a difference means nothing. If `placebo` itself passes, every idea must also beat `placebo` by the same rule.

*Changed at 2026-12-25 10:00, before the run was sent, after three independent reviews:* the first version asked for both means to have the
right sign, which stops ideas that improve only the curves and lets one table decide; the three controls and the second
comparisons were missing; the hazard arms counted slices instead of people in the leaf limits.

**What will not be claimed from sv1.** That we beat a rival: the best of 25 own arms is lucky, the rivals are not tuned, and
the tables are used for choices. The comparison with tuned rivals comes later, with one frozen model, on the kept-back tables too.

**What would change my mind about the base.** If `newton` or `mm` beats `log` by the same rule, the exact leaf value goes.

## sv2: laws from theory, and formulas that exist already (rules written 2026-12-25 10:08, before any result of sv1 or sv2)

**Question.** Does a law of hazards or an existing formula add something to boosted Cox, beyond serving as a starting point?
Same tables, splits, scores and rule as sv1, so the two runs can be read side by side. `arms_sv2.py`, losses in `theories.py`.

- `own_shape`, `own_ageing`: every row bends the common hazard by a Weibull or a Gompertz factor of its own. This is the limit of
  a physics-style penalty on whatever breaks the law, at no cost for the penalty weight.
- `hitting`: health drifts and trembles, and the event is the first time it reaches zero. On the clock of the whole table.
- `timed`: "has it happened by time z" learned directly under the weights of the Brier score; `start_timed` corrects Cox's curves.
- `pull30/100/300`: imaginary events that follow the linear Cox model; `start_slope`: leaves change how much the formula counts.
- `theories`: curves of five theories mixed by their likelihood on the validation rows. `same_five`: five copies of one model.

**Which comparison counts.** `log` for `own_*`, `hitting`, `timed`, `pull*`. Everything that begins with the linear model must beat
`start`: `start_seen`, `start_own_shape`, `start_two_heads`, `start_timed`, `start_pull100`, `start_slope` and also `pull*`.
`theories` must beat `same_five`; otherwise only averaging helped, which any model can have. `start_placebo` is read against `start`.

**Changed after a third review (2026-12-25 10:29, still before any result; two reviewers, neither saw the other's notes).**

- `hitting`: its clock ran to zero before the first training event, so one early validation row could decide when to stop. The clock
  now stands still there. It is also set again every ten rounds so that the mean curve stays Kaplan-Meier's, as Cox's baseline is, and
  the training stops on the likelihood of its curves.
- Models with two scores keep only the more useful tree of a round (non-cyclic boosting). Before, a second score with nothing to learn
  still took a tree in every round and could stop the training early. `own_shape_both` keeps both, as the control.
- `start_slope`: exact levels as in `start`, so the slope is the only difference to `start_seen`; `l2_slope` 2 instead of 10, which was
  so strong that slopes hardly moved in small tables.
- `timed`: times at which fewer than a fifth of the rows are still seen are left out, as in the score, and every time counts by its share
  of the integral.
- AFT curves take sigma from the validation rows (the one of the training rows is too small). This also changes `aft_*` in sv1.
- `bench.py`: a job repeated after a crash really runs alone. sv1 was built again with this before it was sent.
- `verdict_sv1.py` now joins all comparisons into "goes on after all", and applies the rule about `placebo` by itself.

**Library changes taken in before sv1 was sent (2026-12-25 10:51, no result seen).** Reviews of the estimator on `feat/survival` found two
faults that also touched arms here, so both runs were built again.

- The Cox loss is computed in logarithms. Scores more than 300 apart used to be clamped, which froze the gradients of all other rows.
- `linear_leaf`: the level of a linear leaf was not shrunken. A leaf of rows that leave early has next to no Hessian and moved by
  hundreds. It is now shrunken like a constant leaf, and such rows no longer set the margin of the gate that chooses linear leaves.
About one of 15 useless ideas gets through; a next run on new repeats has to confirm it.

## What two readers found while the runs waited, and what follows from which result (written 2026-12-25 13:50; neither run was sent, no result exists)

Two independent readers (they did not see each other) went through both runs. Checked in the code before anything was changed:

| point | true? | done |
|---|---|---|
| `start` can pass although its trees add nothing to the linear model it starts from | yes | `start` and `blend` must also beat `ridge` |
| nothing that helps only tables with many events can pass | yes | the 17 tables with 500 events or more have a gate of their own, p < 0.005 like the small ones |
| the baseline of `hazard` was fixed before the first tree, that of `log` is renewed in every round | yes | new loss `SlicedCox`: Cox's loss of rows cut at times. With one slice it is `log`, so `hazard` against `log` now asks one question only |
| `two_heads` and `cure` still grew both trees in every round, against what this file says | yes | both keep the more useful tree |
| `xgb_aft` took sigma from its training rows, our AFT from the validation rows | yes | the rival gets the same |
| a mixture of theories has no control that is as mixed but without a theory | yes | `other_five` in sv2: start, log, ridge, CatBoost, forest |
| with 100 events about 17 choose the number of rounds, and no arm asks what that costs | yes | `start_rotate` and `ridge_rotate` in sv2: four models, each with another quarter held out |
| the repair of the curves gives every model what `prior*` and `pull*` are for | yes, by design | read their column `own` (curves before the repair) as well; a miss there does not mean that shrinkage is useless |
| `pull*` and `start_slope` say something about published formulas | no | their formula is a ridge fit on the same table, so nothing from outside enters |
| `hazard` cannot show an effect in one slice of a small table: a leaf needs 10 persons, about 45 to 80 rows of slices | yes | stays; a failure of `hazard` under 500 events is not evidence against effects that change with time |

About 6% of useless ideas pass one of the three gates, one or two in each run. A run on new repeats has to confirm whatever passes.
**Size**: an arm is called *noticeable* only if it adds 1 point of C or 2 points of skill (share of the Brier score of the featureless curve that is saved). These two numbers are set by hand.

**What is built next, decided now.** "Beats" is the rule above, on the group of tables that is named.

1. *`start` does not beat `ridge` under 500 events.* Boosting adds nothing there. The estimator gets a linear start and a gate that adds trees only if cross-fitted likelihood improves; losses and leaves for small tables are given up
   (`power`, `prior*`, `events5`, `aft_*`, `odds`, `cure`). Next: published formulas as a centre of the shrinkage.
2. *`start` beats both `log` and `ridge`.* Starting scores go into the library. If `start_pull100` beats `start`, its strength is learned as a law in the number of events, one table left out at a time; otherwise `pull*` is given up.
3. *`start_rotate` beats `start`, `same_five` and `ridge_rotate`.* Rows spent on choosing the rounds are the limit of small tables: the estimator learns the number of rounds by cross-fitting and then uses all rows.
   If it is only as good as `same_five`, averaging did it. If `ridge_rotate` gains as much, it is no edge of boosting and is reported so.
4. *With 500 events or more, `own_shape` or `start_two_heads` beats its references.* One of the two goes into the library, the simpler one if they are close; `hazard`, `timed`, `hitting` are given up unless they beat it.
   If only `odds` or `frailty` passes, one number (theta) does the job and no second score is built. If `hazard` alone passes, `hazard1` must first be shown to end where `log` does.
5. *`theories` beats `same_five` but not `other_five`.* Then variety helps, not theory, and the laws are given up.
6. *Nothing passes, or `placebo` does.* No more losses are invented. What remains is information from outside the table: life tables as a background hazard, published formulas.

