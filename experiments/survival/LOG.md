# Survival analysis: experiment log

Tables: 40 public ones (notes/survival-research/04-benchmark.md, prepared by `tables.py`): 30 for development, 10 kept back.
The kept-back tables are opened once, at the end, with one frozen model. No model is fitted on the laptop.

## sv1: every idea alone (rules written 2026-12-25 09:15, before any result)

**Question.** Which of 25 ideas improves the base `log` (Cox, Hessian E, exact leaf values, one fixed setting)? And how far is
the base from the rivals at sensible settings? `arms_sv1.py`.

**Design.** 30 development tables. Outer 3 folds, events spread evenly; 10 repeats under 500 events, 5 up to 2,500, 2 above.
A quarter of the other rows chooses the number of rounds and repairs the curves, in the same way for every model
(`scoring.recalibrate`). Same rows for every arm. A fit that fails is scored as Kaplan-Meier's curve and counted.

**Scores.** Per table, the mean over all folds and repeats; every table has one vote.
- `dI` = 100 log(IBS of the arm / IBS of the base). Lower is better. Curves.
- `dC` = 100 (Harrell's C of the arm - of the base). Higher is better. Order.
- `dN` = 100 (grouped log likelihood per row), reported only. Uno's C is reported only.

**Rule.** An idea goes on to the next run if mean dI < 0, mean dC > 0, and the two-sided signed-rank test over the tables gives
p < 0.05 for dI or for dC. This is a filter, not evidence: among 25 useless ideas about one gets through. The next run uses new
repeats and combinations. An idea that fails can go on for small tables only (under 500 events) if both means have the right
sign there and one p < 0.01 there.

**What will not be claimed from sv1.** That we beat a rival: the best of 25 own arms is lucky, the rivals are not tuned, and
the tables are used for choices. The comparison with tuned rivals comes later, with one frozen model, on the kept-back tables too.

**What would change my mind about the base.** If `newton` or `mm` beats `log` by the same rule, the exact leaf value goes.
