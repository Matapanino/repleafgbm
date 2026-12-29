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

## sv1 read once by its rules, 2026-12-25 19:59: start from a linear Cox model, let the trees learn the rest (written 2026-12-25 20:04)

30 development tables, 206 cells, 21,630 fits, none failed. `verdict_sv1.py` unchanged since 13:50, before the run was sent. Full table: `verdict_sv1.txt`; records: `results_sv1.jsonl`.
dI = change of the integrated Brier score in %, dC = change of Harrell's C in points, both against `log` (boosted Cox without a start).

| arm | all 30 | under 500 events (13) | 500 or more (17) |
|---|---|---|---|
| `start`: ridge Cox first, trees on top | dI -1.33, dC +0.93 | -2.32, +1.57 | -0.57, +0.44 |
| `ridge`: the linear model alone | -0.85, +0.77 | -2.30, +1.60 | +0.27, +0.14 |
| `blend`: a mix of both, share chosen on validation rows | -1.28, +0.93 | -2.04, +1.50 | -0.69, +0.50 |
| `placebo` | -0.03, +0.04 | -0.01, +0.02 | -0.05, +0.06 |

**What the rules say.**

- `start` beats `log` and `ridge` on all tables: branch 2 of the decision tree. **The linear start goes into the library.** `placebo` does not pass.
- `start` does not beat `ridge` under 500 events (dI -0.02, dC -0.03): branch 1 too. **There the trees add nothing to a linear model.** Losses and leaves for small tables are given up (`power`, `prior*`, `events5`, `aft_*`, `odds`, `cure`), although several passed against `log`: they repair a part of what the linear model does better.
- With 500 events or more `start` alone misses the gate for that group (p 0.013, asked 0.005) and `blend` passes. The two differ by 0.1.
- Nothing added to `start` beats it: `hazard_start`, `start_frailty`, `start_seen`.
- `two_heads` and `hazard` (effects that change with time) pass against `log`, dI -0.4 and -0.3. sv2 asks whether anything is left of that after a start.
- The base stays: `newton` and `mm` are worse than `log`; so are `linear_leaf` and `leaves16`. Smaller trees are better (`leaves4`, and `stumps` under 500 events).
- **Size**: under 500 events the gain is noticeable (1.6 points of C, 2.0 points of skill); over all tables it falls just short of the line drawn beforehand (0.93 and 1.18).

**Against the rivals** (described, not claimed: they ran at one sensible setting, and the tables are used for choices). `start` against XGBoost Cox: dI -1.24, better on 26 of 30; XGBoost AFT -0.95, 22; CatBoost Cox -3.09, 28; boosted Cox of scikit-survival -1.63, 27; survival forest -3.34, 29. Without the start we are level with XGBoost Cox (+0.09).
**So the whole lead is the linear part, and any booster can be given it** (`base_margin` in XGBoost). It is worth having because no library does it by itself, not because our trees are better.
CatBoost's Cox loses mainly on large tables (dI +4 against `log`): one setting, a depth of 4; not looked into.


## sv2 read once by its rules, 2026-12-26 17:34: use every event for learning; laws from theory are given up (written 2026-12-26 17:36)

30 development tables, 206 cells, 14,214 fits, none failed. `verdict_sv1.py` unchanged since before sv1 was sent. Full table: `verdict_sv2.txt`; records: `results_sv2.jsonl`.
`start_rotate` = four `start` models, each with another quarter of the training rows held out for the rounds, averaged. `ridge_rotate` = the same with the linear model.

| arm against | all 30: dI, dC | under 500 events (13) | 500 or more (17) |
|---|---|---|---|
| `start_rotate` against `start` | -0.68, +0.43, better on 30 of 30 | -1.04, +0.62 | -0.40, +0.29 |
| `start_rotate` against `same_five` | -0.57, +0.37 | -0.88, +0.52 | -0.34, +0.26 |
| `start_rotate` against `ridge_rotate` | -0.73, +0.34 | -0.35, +0.30, does not pass | -1.03, +0.37 |
| `start_two_heads` against `start` | -0.36, +0.10 | -0.43, +0.14 | -0.30, +0.07, does not pass |
| `start_pull100` against `start` | -0.07, +0.05, does not pass | does not pass | does not pass |
| `theories` against `other_five` | +0.08, -0.04, does not pass | does not pass | does not pass |

**What the decision tree says.**

- Branch 1 again: `start` does not beat `ridge` under 500 events.
- Branch 2: `start_pull100` does not beat `start`. **`pull*` is given up**: the formula works as a starting point, not as a pull.
- Branch 3: `start_rotate` beats `start`, `same_five` and `ridge_rotate` on all tables. **Rows spent on choosing the rounds are the limit, and averaging alone does not explain the gain.** Under 500 events it does not beat `ridge_rotate`:
  there the gain is no edge of boosting, the linear model has it too.
- Branch 4 is met by the letter only: `own_shape` beats `log` with 500 events or more (dI -0.36). After a linear start, which the library has now, neither `start_own_shape` nor `start_two_heads` passes in that group.
  Over all tables `start_two_heads` beats `start` (-0.36). So nothing is built yet: the next run asks for it again, on new repeats and on top of the rotation. This departs from "goes into the library" and is the stricter reading.
  `hazard`, `timed`, `hitting` are given up.
- Branch 5: `theories` beats `same_five` but not `other_five`. **Variety helps, theory does not; the laws are given up.**
- **Size**: `start_rotate` is noticeable against `log` (+1.36 C), but its step beyond `start` (+0.43 C, 0.58 points of skill) is below the line of 1 and 2 drawn beforehand.

**Not claimed**: nothing here was compared with tuned rivals. `other_five`, a mix of five different models, is as good as `start_rotate` (dI +0.09, p 0.19).
**Next (sv3)**: new repeats. Is one model trained on all rows, with the rounds learned by cross-fitting, as good as four models? Does the second score still add something?

## sv3: one model on every row (rules written 2026-12-26 17:37, before any result and before the code)

**Question.** sv2 gained by letting every event learn and every event choose the rounds, at the price of four models. Is one model as good: learn the rounds by cross-fitting, then train once on all rows?
Same 30 development tables and scores; **new repeats** (numbers 10 and up), so nothing here was seen by sv1 or sv2. The base of the comparison is `start`. `arms_sv3.py`, `verdict_sv3.py`.

| arm | what it is |
|---|---|
| `start`, `start_placebo` | as before: three quarters of the known rows learn, one quarter chooses the rounds; the same with other random numbers |
| `start_rotate` | as before: the mean of four such models, each with another quarter held out |
| `refit` | rounds from the one split of `start`, zero trees allowed; then one model on all known rows (what `refit_factor=1` does in the library) |
| `cv_refit` | rounds where the mean held-out loss of the four models is lowest, zero trees allowed; then one model on all known rows |
| `cv_refit_mean` | the same with the mean of the four best rounds |
| `cv_refit_placebo` | `cv_refit` with other random numbers |
| `cv_refit_four` | `cv_refit`, the last model trained four times with other random numbers and averaged |
| `cv_leaves4` | `cv_refit` with 4 leaves per tree instead of 8 (went on from sv1) |
| `start_two_heads`, `cv_two_heads` | a second score per row for effects that change with time, on one split and on top of `cv_refit` |
| `ridge`, `ridge_rotate`, `ridge_all` | the linear model on one split, rotated, and trained on all known rows with its penalty from cross-fitting (= `cv_refit` with zero trees) |

The repair of the curves needs rows that the model did not learn from. After a refit there are none, so the known rows count with the score of the model that did not see them, under one common baseline.

**Beats**: the rule of sv1 (one score better with p < 0.025, the other not worse; p < 0.005 inside one of the two groups of tables).
**As good as**: the 95% bootstrap interval of the mean over the tables ends below +0.2 for dI and begins above -0.15 for dC. Both numbers are set by hand: about a third of what `start_rotate` gained in sv2.

**What is done then, decided now.**

An arm is *good* if it beats both `start` and `ridge_all`: better than today, and better than a linear model that uses every row. Nothing that is not good is built.

1. *`cv_refit` is good and as good as `start_rotate`.* **One model**: the library learns the rounds by cross-fitting when no validation rows are given, and trains one model on all rows.
2. *Both are good, but `cv_refit` is not shown to be as good.*
   a. `cv_refit_four` beats `cv_refit` and `start_rotate`: **four models on all rows**.
   b. Otherwise, `start_rotate` beats `cv_refit`: **the mean of the fold models**.
   c. Neither: undecided, and reported so. **One model**, because it is simpler and predicts four times faster.
3. *Only one of the two is good.* That one: **one model**, or **the mean of the fold models**.
4. *Neither is good.* Nothing is built. If `start_rotate` does not even beat `start`, sv2 is not confirmed; otherwise the trees add nothing to a linear model on every row, and the documentation says so.
5. *Where the answer is one model*: nothing new is built if the simpler `refit` is good and as good as both `cv_refit` and `start_rotate`. Then `refit_factor=1` becomes the advice for survival.
   If `cv_refit_mean` beats `cv_refit`, the rule for the rounds is looked at again before anything is built; if it is only as good, the pooled rule stays, because it can say "no trees".
6. *The second score*: `cv_two_heads` is good, beats `cv_refit` over all tables and is not worse with 500 events or more. It goes on to the library. Otherwise it is given up, also if `start_two_heads` beats `start`.
7. *Smaller trees*: `cv_leaves4` is good and beats `cv_refit`. The default of the survival estimator becomes 4 leaves. 6 and 7 hold whatever 1 to 4 say, because they ask for a good arm themselves.
8. *Chance*: `cv_refit` and `cv_refit_placebo` are two draws of one method. If either beats the other, chance is as large as what is looked for. Then everything above that is asked of `cv_refit`, or against it, is asked of both draws.

**Not claimed from sv3**: anything about rivals. **What would change my mind**: a `cv_refit` that is as good as `start_rotate` on average but worse than `start` by more than 2 in dI on some table; then the way the curves are repaired after a refit is looked at first.

*Changed 2026-12-26 18:00, before the run was sent and before any result, after an independent review:*

- `cv_two_heads` took the curve of a known row from the model of its own quarter, so the repair met four baselines. On made-up tables that cost up to 3.8 points of dI and would have decided branch 4. Now there is one baseline.
- Branch 2 took "not shown to be as good" for "averaging is part of the gain". With two arms that are truly equal that happened in 21 of 60 simulated runs. It now needs a comparison that says so, and 2b names what is done otherwise.
- `refit` had to be as good as `cv_refit` only; two small steps could add up to a real loss against `start_rotate`. Branch 7 had no rule. Rule 6 was not applied to branches 1 and 2.
- *Known limits*: the repeats are new, the 30 tables are not, and 4 leaves were chosen on them; only the ten tables kept back can confirm anything. About 4% of useless arms "beat" their reference, because two scores are looked at.
  After a refit the repair is a little less exact: it costs `cv_refit` about 0.07 dI against `start_rotate`, 0.19 against `ridge_all`, and `refit` 0.15 to 0.5 (made-up tables). The bias is against the refits; dC is free of it and is read beside dI.
  The placebos keep the folds of the linear model, so they show a little less than the full noise.

*Changed again 2026-12-26 18:13, after a second independent review, before the run was sent; the code that runs did not change.* The numbers of the branches above are new.

- "The trees add nothing" looked at `cv_refit` alone, although `start_rotate` could beat the linear model. "Averaging is part of the gain" could follow from `cv_refit_four` beating `cv_refit`, which sv2 makes almost certain beforehand (five copies beat one).
  The mean of the fold models could be recommended although a linear model on every row was as good. All three came from asking different things of the two candidates; now both must be *good*.
- The rule about chance looked in one direction only: a lucky `cv_refit` went unnoticed.

### sv3: result, read once, 2026-12-26 22:45

206 of 206 units, 8652 fits, none failed. `results_sv3.jsonl`, all pairs in `verdict_sv3.txt`. dI: change of the integrated Brier score in % (lower is better). dC: change of Harrell's C in points (higher is better). 30 tables, 10 new repeats.

| against `start` | dI | dC | tables better (dI) |
|---|---|---|---|
| `start_rotate`, mean of the four fold models | -0.73 [-1.00, -0.49] | +0.46 | 29 of 30 |
| `cv_refit`, one model on every row | -0.56 [-0.78, -0.36] | +0.37 | 28 |
| `refit`, rounds of one split | -0.17 [-0.30, -0.04] | +0.23 | 20 |
| `cv_two_heads`, `cv_refit` with a second score | -0.97 [-1.25, -0.70] | +0.48 | 29 |
| `start_placebo` | -0.03 [-0.10, +0.03] | +0.01 | 17 |

**The branches**

- **2b: the library gets the mean of the fold models.** One model on every row is good, but behind it: dI +0.17 [+0.06, +0.29], dC -0.09; worse in both draws of the method. sv2 is confirmed on new repeats (-0.68 there, -0.73 here).
  Averaging is only a part of the reason: four copies of the model on every row gain 0.04 over one copy and stay behind the fold models (+0.13).
- **5 does not apply.** `refit` is behind both, most with under 500 events (+0.98 against the fold models), so `refit_factor=1` is not the advice for survival.
- **6: the second score goes on to the library.** It is good, beats `cv_refit` (dI -0.40, dC +0.11), and also with 500 events or more (-0.40, +0.14).
- **7: 8 leaves stay.** Four leaves are as good, not better.
- **8: chance is small.** The two draws of `cv_refit` do not beat each other.

**Limits**

- With under 500 events (13 tables) neither the fold models nor the second score is shown to beat a *linear* model on every row (dI -0.33 and -0.47, both intervals touch or nearly touch zero). The gain over the linear model comes from the larger tables (-0.95 and -1.26).
- *Looked at after the verdict, not judged*: `cv_two_heads` against `start_rotate` is dI -0.24 [-0.41, -0.08], median -0.12, better on 18 of 30; dC the same. The two ideas were never tested **together**: the fold models carried one score, the second score sat on one model.
- *Time per fit*: `start` 4.5 s, `start_rotate` 13.7 s, `cv_refit` 16.6 s, `cv_two_heads` 22.0 s.
- These are the development tables, used three times now. The numbers choose between our own arms; they are no claim against other libraries.

**Next**: build the mean of the fold models. Before the second score becomes part of it, sv4 asks whether both together beat each alone, on repeats 20 and up.

## sv4: do the fold models and the second score add up? (rules written 2026-12-26 22:47, before any result)

**Question.** sv3 chose both, but never fitted them together. The mean of the fold models is built in any case; sv4 decides about the second score, and how many fold models are the default.
Same 30 development tables and scores; **new repeats 20 to 29**. `arms_sv4.py`, `verdict_sv4.py`, `test_sv4.py`.

| arm | what it is |
|---|---|
| `start`, `start_rotate`, `cv_two_heads`, `ridge_all` | as in sv3 |
| `rotate_placebo` | `start_rotate` with other random numbers and other quarters |
| `rotate_eight` | eight fold models: each learns from 7/8 of the known rows instead of 3/4, for twice the time |
| `rotate_two_heads` | the four fold models with both scores each; both are averaged. The curves take one clock and one baseline from all known rows |

*Beats* and *worse* as in sv3 (one-sided signed rank over the tables, 0.025; 0.005 within a group). *Good*: beats `start` and `ridge_all`. *Harm*: worse than `start_rotate` in either group of tables.

1. `rotate_two_heads` is good, beats `start_rotate`, and does no harm: **the second score becomes an option of the library**, on the mean of the fold models; on one model of all rows if `cv_two_heads` beats `rotate_two_heads`.
2. Otherwise, the same three hold for `cv_two_heads`: an option of one model on all rows.
3. Otherwise: no second score in the library.
4. *Eight fold models become the default* if `rotate_eight` is good, beats `start_rotate` by at least 0.1 in dI (set by hand: twice the time has to be worth it), and does no harm. Otherwise four.
5. If `start_rotate` or its placebo is not good, sv3 is not confirmed. That is reported before anything in the library changes.
6. *Chance*: if one of the two draws of `start_rotate` beats the other, 1, 2 and 4 are asked against both.

The second score stays an **option** even if it wins: with it, two rows can change places over time, so there is no single hazard ratio, and `predict` has to return a summary. Users expect one number by default.
sv3's extra look (`cv_two_heads` a little ahead of `start_rotate`, median -0.12) makes 1 or 2 likely beforehand. Which of the two, and 4, are open.
Time: about 1.5 hours.

### sv4: result, read once, 2026-12-27 06:03

206 of 206 units, 4326 fits, none failed. `results_sv4.jsonl`, all pairs in `verdict_sv4.txt`. 30 tables, repeats 20 to 29.

| against `start` | dI | dC | tables better (dI) |
|---|---|---|---|
| `start_rotate`, mean of four fold models | -0.85 [-1.12, -0.61] | +0.52 | 30 of 30 |
| `rotate_placebo`, the same with other random numbers | -0.84 [-1.18, -0.57] | +0.52 | 29 |
| `rotate_eight`, eight fold models | -0.81 [-1.08, -0.58] | +0.44 | 30 |
| `cv_two_heads`, one model on all rows, two scores | -1.08 [-1.42, -0.79] | +0.53 | 29 |
| `rotate_two_heads`, four fold models, two scores each | **-1.25 [-1.65, -0.90]** | +0.60 | 29 |

**The branches**

- **1: the second score becomes an option of the mean of the fold models.** `rotate_two_heads` beats `start_rotate` (dI -0.40 [-0.60, -0.22], dC +0.09, 26 of 30 tables; also in both groups of tables, and against the placebo).
  It also beats `cv_two_heads` (-0.16), which does not beat it.
- **4: four fold models are the default.** Eight are no better over all tables (dI +0.04); a little better with 500 events or more (-0.06), a little worse below (+0.16).
- **5: the fold models are confirmed**, by both draws and for the third time (-0.68, -0.73, -0.85).
- **6: chance is small** (0.00 between the draws).

**Limits**

- With under 500 events the linear model on every row is still not beaten: -0.61 [-1.43, -0.03] for `rotate_two_heads`, p 0.055 where 0.005 was asked. Over all tables it is (-1.02 [-1.58, -0.54]).
- The same 30 development tables for the fourth time. The ten tables that were kept back have not been touched; they are for one final check against other libraries.

## Final check: the library against tuned rivals on the ten kept-back tables (rules written 2026-12-29 10:36, before the code and before any result)

**Question.** What may `docs/survival.md` say about accuracy? One frozen model, opened tables, read once.
Tables: CarpenterFdaData, cost, tumor, std, TRACE, peakVO2, cat_adoption, flchain, nafld1, child (408 to 26,574 rows; prepared again on 2026-12-29, all
numbers of rows and events as listed). Folds, repeats and scores as in sv1, repeats 0 and up. `arms_final.py`, `verdict_final.py`. The library is the code of `feat/survival`, used through its public interface.

| arm | what it is |
|---|---|
| `lib_folds` | **the frozen model**: `RepLeafSurvival(n_estimators=2000, early_stopping_rounds=50, n_folds=4)`, everything else default, fitted to all known rows |
| `lib_time` | the same with `time_varying=True` |
| `lib_one` | the same defaults without `n_folds`; the validation rows are the `eval_set` |
| `cat_tuned` | CatBoost Cox, the best of 8 settings on the validation rows: depth 2, 3, 4, 6; l2_leaf_reg 3, 30 |
| `xgb_tuned` | XGBoost Cox, the best of 8: max_depth 2, 3, 4, 6; min_child_weight 0.1, 1 |
| `aft_tuned` | XGBoost AFT (normal), the best of 8: max_depth 2, 3; scale 0.3, 0.5, 1, 2 |
| `sk_boost`, `sk_forest` | scikit-survival as in sv1; the forest is the best of 3 leaf sizes |
| `cat_folds`, `xgb_folds` | control: `cat_tuned` and `xgb_tuned` with our fold models around them (`rotate`). Is it our model or the averaging? |
| `ridge_all` | control: the linear Cox model on every known row |

*Curves.* Every rival gets the common repair on the validation rows, which has helped them so far. The library's arms with `n_folds` have no row left for
it and are scored with their own curves. That is a disadvantage for us, and it is what a user gets.

**Rules.** dI and dC as before, `lib_folds` against each other arm, one-sided signed rank over the ten tables.
*Better*: p < 0.025 for one score and p >= 0.025 for being worse in the other. *Worse*: the same the other way round. Against the five rivals the p for *better* is
corrected by Holm; the p for *worse* is not, so that bad news is found easily. Ten tables can show only a clear and steady difference.

1. *Better than all five rivals*: the guide says "lower error than tuned CatBoost, XGBoost and scikit-survival on ten tables that were not used for development", with the numbers.
2. *Worse than any rival*: the guide names it, with the numbers. The estimator stays experimental, and the reason is looked for on the development tables.
3. Otherwise the guide says "about as accurate as", and names the rivals it is better than, if any.
4. `cat_folds` or `xgb_folds` is not behind `lib_folds` while its version without folds is: the gain is that of the averaging. The guide says so.
5. *`lib_folds` better than `lib_one`*: the guide's first example uses `n_folds=4`. It does not become the default of the argument: it needs early stopping and four times the work.
6. *`lib_folds` not better than `ridge_all`*: the guide's first advice is to compare with the linear model (`n_estimators=0`).
7. `lib_time` is reported, not judged.

A failed fit is scored as the curve without features and counted. If more than 1% of the fits of the library fail, nothing else is read before the reason is known.
The numbers of all 40 tables together may be shown, marked as including the tables of the development.
**Expected**: 3, with *better* against `sk_forest`; 4 is open; 6 is likely for the small tables. Time: about 3 hours.

*Changed at 2026-12-29 10:44, before the run was sent, after the review of the code:* rule 3 says "no clear difference on ten tables" with the
intervals, not "about as accurate as", and rule 4 says that the averaging *may be* the reason: ten tables that show no difference do not show that there is none.
CatBoost reports the Cox log likelihood, where higher is better; the choice among its settings goes by the highest. No earlier run chose among CatBoost settings.

### Final check: result, read once, 2026-12-29 12:50

67 of 67 units, 737 records, 2211 fits, none failed. `results_svf.jsonl`, all numbers in `verdict_svf.txt`. A second computation without the
project's code gave the same differences, wins and p values.

`lib_folds` against each arm (negative dI and positive dC favor `lib_folds`):

| arm | dI | tables better | dC | tables better | p (dI, Holm for rivals) |
|---|---|---|---|---|---|
| `cat_tuned` | -2.48 [-3.43, -1.58] | 10 | +1.87 | 10 | 0.005 |
| `xgb_tuned` | -1.64 [-2.64, -0.77] | 10 | +0.76 | 9 | 0.005 |
| `aft_tuned` | -0.72 [-1.17, -0.27] | 9 | +0.28 | 8 | 0.007 |
| `sk_boost` | -1.83 [-2.77, -1.04] | 10 | +0.85 | 10 | 0.005 |
| `sk_forest` | -4.01 [-5.99, -2.15] | 10 | +1.05 | 9 | 0.005 |
| `cat_folds` | -1.47 [-2.23, -0.81] | 10 | +0.58 | 9 | 0.001 |
| `xgb_folds` | -0.80 [-1.51, -0.24] | 9 | +0.28 | 5 | 0.010 |
| `ridge_all` | -1.35 [-3.21, -0.29] | 9 | +0.19 | 7 | 0.003 |
| `lib_one` | -0.93 [-1.66, -0.41] | 10 | +0.31 | 10 | 0.001 |
| `lib_time` | +0.22 [+0.05, +0.43] | 3 | -0.13 | 3 | not judged |

**The rules**

- **1: better than all five rivals.** The expectation was 3, so this is more than was expected.
- 4 does not apply: `lib_folds` is also ahead of `cat_folds` and `xgb_folds`. Against `xgb_folds` in dI only; the concordance is level (5 of 10).
- **5: the guide's first example uses `n_folds=4`.**
- 6 does not apply: `lib_folds` is ahead of `ridge_all`, by 0.5% in the median. The mean of 1.35 is mostly CarpenterFdaData.

**Limits (looked at after the rules, so descriptions only)**

- The lead needs the fold models. `lib_one` is level with `aft_tuned` (dI +0.2, 5 of 10) and with `ridge_all` (-0.4, 4 of 10). There was no AFT arm with
  fold models, so against AFT the averaging may be the whole reason.
- ~~The second score did not help here.~~ **Wrong, the sign was misread; see the correction below.** `lib_time` is ahead of `lib_folds` on 7 of 10 tables.
- The differences are small: 0.7% to 4% of the Brier score, 0.3 to 1.9 points of concordance. On `child` no model finds much (0.997 of the curve without features).
- Ten tables, one learning rate for each library, rivals tuned over 8 settings (the forest 3) on one split.
- The ten tables are used up. They cannot confirm anything again.

## svw: do the rivals catch up with wider grids? (rules written 2026-12-29 12:53, after svf was read and before any result of this run)

**Why.** In svf the best AFT had the largest scale on offer (2) in 153 of 201 fits, and the best forest the largest leaf (50) in 164. The grids may have been too
small. AFT is also the closest rival and had no fold models. The same ten tables, splits and repeats, so this is no new confirmation: **it can only weaken what
the guide says, never strengthen it.** `arms_wide.py`, `verdict_wide.py`.

| arm | what it is |
|---|---|
| `aft_wide` | XGBoost AFT, the best of 18: depth 1, 2, 3; normal or logistic noise; scale 1, 2, 4 |
| `xgb_wide` | XGBoost Cox, the best of 12: depth 1, 2, 3; min_child_weight 0.1, 1, 5, 20 |
| `forest_wide` | scikit-survival's forest, the best of 3: leaves of 50, 100, 200 |
| `aft_folds` | four fold models of `aft_wide`; log times and curves averaged, known rows with the model that did not learn from them |
| `lib_folds` | again, and must repeat svf exactly; otherwise nothing is read |

CatBoost gets no wider grid: its choices are spread over all 8 settings, and it is 2.5% behind.

**Rules.** *Better* and *worse* as in svf; Holm over the three wide arms for *better*, no correction for *worse* and for `aft_folds`.

1. `lib_folds` better than all three wide arms: the sentence of svf stays.
2. Not better than one of them: its name leaves the sentence, and the guide says "no clear difference" with the interval.
3. Worse than one: the guide names it first.
4. Not better than `aft_folds`: the guide says that against AFT the averaging may be the whole reason. Worse than it: the guide says so.

**Expected**: 1 for the Cox model and the forest, open for `aft_wide`; 4 applies. Time: about 1 hour.

### svw: result, read once, 2026-12-29 13:48

67 of 67 units, 335 records, none failed; `lib_folds` repeated svf exactly. `results_svw.jsonl`, `verdict_svw.txt`. A second computation without the project's
code gave the same differences, wins and p values.

| `lib_folds` against | dI | tables better | dC | tables better |
|---|---|---|---|---|
| `aft_wide` | -0.76 [-1.09, -0.40] | 9 | +0.34 | 8 |
| `xgb_wide` | -1.52 [-2.32, -0.83] | 10 | +0.60 | 9 |
| `forest_wide` | -5.16 [-8.39, -2.47] | 10 | +2.16 | 10 |
| `aft_folds` | +0.03 [-0.45, +0.69], median -0.31 | 7 | -0.06 | 4 |

- **1: the sentence of svf stays.** The wider grids changed next to nothing (AFT -0.72 before, Cox -1.64; the forest got worse with larger leaves).
- **4: AFT with four fold models is level with ours**, so against AFT the averaging may be the whole reason. The guide says so. It takes eight times as long
  as ours here (27 s against 3 s per fit, with 18 settings tried in each fold).
- What is left of the lead: ahead of Cox models in CatBoost and XGBoost, also with fold models around them. Not ahead of a well-tuned AFT with fold models.

### Corrections, 2026-12-29 13:55, after an independent review of the guide against the raw records

Each point was checked again with separate code.

1. **`time_varying` was better here, not worse.** The table gives `lib_folds` minus `lib_time`: +0.22 means that `lib_folds` has the higher error. So the second
   score is ahead by 0.22% [0.05, 0.43], on 7 of 10 tables (p 0.04, not judged), dC +0.13. Together with the development tables: 33 of 40. For about an hour the
   guide on the branch said the opposite; it was never released.
2. **The common repair of the curves did not favour the rivals, as was assumed before the run.** It helped AFT (-1.4%) and the forest with large leaves (-1.1%), and made
   all others 0.1% to 0.4% worse. `lib_folds` and `lib_time` have none. With every model's own curves `lib_folds` against `xgb_folds` is -0.43 [-1.19, +0.16], 7 of 10, p 0.19,
   and the concordance is level. By the rules as written rule 4 does not apply to XGBoost, but the guide now says that there is no clear difference. The five rivals of
   rule 1 stay behind either way (own curves: -2.40, -1.49, -2.10, -1.77, -3.66).
3. Without fold models (`lib_one`) only CatBoost (p 0.014) and the forest (0.003) are clearly behind; XGBoost Cox (0.065) and scikit-survival's boosting (0.053) are not.
4. The rivals of rule 1 learned from three quarters of the known rows, `lib_folds` from all of them. The guide says so now.

## svr: does the repaired library still give the numbers of svf? (rules written 2026-12-29 14:09, before the run was sent)

A second independent review, this time of the code, found two defects. With `n_folds`, copies of a row could be on both sides of a split (on 8 of 8 made-up bootstrap samples
the test deviance rose from 6.41 to 6.56, because early stopping came after 70 rounds and not 12). With `time_varying`, leaves of one to three rows and little shrinkage could
drive the second score to thousands. Commit 2fc0657 repairs both: copies share a part, and a step of the second score is at most 10. On 60 made-up fits without copies the
predictions are the same bit for bit. The tables of the final check may hold copies, so `lib_folds` and `lib_time` are run once more on them, with everything else as in svf.

This is a check of a repair, not a new comparison: the ten tables were used up by svf, and nothing is chosen by this run.

1. If every fold of both arms has the scores of svf within 1e-6, the guide stays as it is.
2. If some differ, the guide gets the numbers of the repaired library, whichever way they moved, and the comparisons of svf are computed again with the rivals' stored results.
3. If one of the five rivals of svf's rule 1 is then no longer clearly behind, the guide says so.

### svr was not read; svt takes its place (written 2026-12-29 14:28, before svt was sent and with svr unopened)

A review of the repair found that it was too broad. In tables with few, coarse columns different people have equal rows, and keeping them in one part stopped the fold models far
too early (38 trees before, 7 after, on made-up tables of 2000 rows). Commit 5005761 takes equal rows for copies only if no other row with the same columns has another target.
On twelve kinds of made-up tables (fine or coarse columns, 400 or 2000 rows, plain, bootstrapped, or with repeated events) it was never worse than splitting by row; the rule was
chosen on those alone. svr had finished by then. Its results describe code that will not be released, so they stay unopened, and svt repeats the run with 5005761.

The three rules above hold for svt as they were written for svr.

2026-12-29 14:48, svt still waiting to be sent: a third review found that rows of weight 0 took part in the rule. Commit 5fe82d9 repairs this. The final check has no weights, and on 24 made-up
fits with equal rows and without weights the predictions of 5fe82d9 and 5005761 are the same bit for bit, so svt stays as packed.

### svt: result, read once, 2026-12-29 15:42

67 of 67 units, 134 records, none failed. `results_svt.jsonl`, `verdict_svt.txt`. 106 of 134 records are those of svf within 1e-6. The other 28 are from cat_adoption, child, tumor and
carpenterfdadata, where both arms moved, so other parts were drawn; and from peakvo2, where only two records with two scores moved, so probably the bound on the second score acted.

- **2: the guide gets the numbers of the repaired library.** Rounded as the guide prints them, they are the same. In the design record the intervals of six rows and the line of
  the second score moved by 0.02 or less.
- **3: all five rivals of rule 1 are still clearly behind** (dI -2.48, -1.64, -0.72, -1.83, -4.01; largest Holm p 0.007).
- `lib_time` against `lib_folds`: 0.21 lower [0.05, 0.41], 7 of 10.
- `guide_numbers.py` computes every number of the guide without the project's scoring code. It showed that the lead over CatBoost with four fold models, each with its own curves, is
  1.24% as a ratio (1.26 in log percent). The guide said 1.3% and now says 1.2%.
