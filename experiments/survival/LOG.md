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
