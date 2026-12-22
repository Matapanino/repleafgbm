# Strong-GBDT research log

Goal: make RepLeafGBM more accurate than CatBoost, LightGBM and XGBoost on
1k-20k row tables. Starting point (10 seeds x 50 Optuna trials, July 2026):
mean ranks 3.00 / 3.81 / 3.00 / 3.71 on the four Grinsztajn suites, first on none.

## Protocol

- 91 public OpenML tables frozen in the private kernel `repleaf-strong-data-1222`
  (max 20,000 rows). Near-duplicates dropped; the rest split into 38 dev and 50
  holdout tables by a hash of the source name, before any result existed.
- 60/20/20 split, train capped at 10,000 rows; early stopping on valid
  (patience 100, max 3000 rounds) for every library; test read once per fit.
- One table is one vote: log loss-ratio averaged over seeds, then over tables.
- Levers live in `lab.cpp`, a research trainer behind flags. Its constant and
  full-linear arms reproduce the shipped library (`test_lab.py`).
- Winners on dev are re-judged once on holdout with an equal random-search budget.
- Model fitting runs in private Kaggle CPU kernels registered in the shared ledger.

## Waves

- **w1** (24 arms, 3 seeds): six rivals, the current recipe, one lever at a time.
- **w2** (25 arms, 2 seeds): one-factor sensitivity around random pair columns.
- **w3** (16 arms, 2 seeds): evolving pair pools and fixed pair columns.

Results are appended below as they land.

## Schedule change, 2026-12-22 23:53, before any result

The Kaggle account is shared, so this lane runs at most two CPU kernels at a time
and about one push per hour. The draft waves w1-w3 were never launched. They are
merged by priority into larger screens:

- **a1** (30 arms, 37 dev tables, 1 seed): all of wave 1 plus the most promising
  arms drafted for waves 3 and 4. `helena` (100 classes) is skipped for cost.

Budget change, 2026-12-22 23:58, still before any launch: a kernel shows no output
until it ends, so a1 stops starting new tables after 3 hours (h1, the rivals'
holdout search, after 5) and runs the smallest tables first. A resumed kernel
finishes the rest.

## How a1 will be read, written 2026-12-22 23:59, before any launch

- One seed per table is noisy, so a1 only ranks levers; it adopts none.
- A lever advances to the next screen when its geometric-mean test loss beats its
  own reference (`cur_const` for constant-leaf arms, `cur_linear` for linear-leaf
  arms) and it wins on more than half of the tables. Regression and
  classification are read separately as well.
- The target is the best rival, not the current recipe. An arm that beats the
  current recipe but trails `cat_td` is reported as a defence.
- Pair columns would also help the rivals. The final report therefore shows both
  "built-in lever vs stock rivals" and "every library given the same columns".
- An arm with any failed table is compared on the tables that all arms finished.

## a1 result, 2026-12-23 01:14 (37 tables, 1 seed, 1110 fits, 0 errors)

Percent change of test loss, negative is better. "w/o soil" drops `visualizing_soil`.

| arm | vs cat_td: mean | median | win | mean w/o soil | vs cat_default: mean | median | win |
|---|---|---|---|---|---|---|---|
| const_sym | -0.39 | -1.04 | 0.73 | -1.19 | -0.68 | -0.12 | 0.59 |
| ob_mix_path | +0.24 | -1.20 | 0.76 | -3.03 | -0.05 | -0.25 | 0.54 |
| keep8_path | +1.65 | -1.93 | 0.68 | -3.41 | +1.36 | -0.64 | 0.62 |
| keep8 | +2.18 | -1.19 | 0.70 | -2.94 | +1.89 | -0.09 | 0.51 |
| ob_mix_imp | +1.28 | -1.01 | 0.65 | -2.50 | +0.99 | -0.19 | 0.51 |
| path_l8 | +1.24 | -0.49 | 0.68 | -1.25 | +0.95 | +0.08 | 0.43 |
| cat_default | +0.29 | -1.24 | 0.73 | -1.08 | +0.00 | +0.00 | 0.00 |
| cur_linear | +1.57 | +0.23 | 0.43 | +0.46 | +1.28 | +0.63 | 0.32 |
| cur_const | +2.51 | +0.26 | 0.46 | +0.87 | +2.22 | +1.09 | 0.27 |
| lgb_td | +1.19 | +0.05 | 0.46 | +0.57 | +0.90 | +1.31 | 0.27 |
| xgb_default | +5.17 | +0.82 | 0.30 | +3.39 | +4.88 | +1.48 | 0.16 |

- **No arm is clearly ahead of CatBoost yet.** No own arm's 90% interval
  (table bootstrap, `analyze.py`) for the mean lies below 0 against `cat_td` or
  `cat_default` (all arms checked).
- By the rule written before launch, these advance: `const_sym`, `ob_mix_imp`,
  `keep8`, `keep8_n2`, `const_small` (against `cur_const`) and `ob_mix_path`,
  `path_l8` (against `cur_linear`).
- `keep8_path` misses that rule (mean +0.09 against `cur_linear`) because of one table.
  It is carried into a2 anyway since it has the best median; this is a deviation.
- `visualizing_soil` (4 columns, almost noise-free) decides the regression mean.
  Against `cur_const`, sampling rows and 80% of the columns per tree (`const_samp`)
  multiplies its loss by 2.1 and most pair arms by 3.4 to 6.0, while `const_sym`,
  which samples columns per node instead, lowers it to 0.72.
  The view without it was chosen after seeing the result, so it explains the
  mean and does not replace it. The table stays in every later screen.
- Dropping whole columns per tree is therefore the main suspect. **a2** tests it, combines
  symmetric trees with pairs and path-linear leaves, and repeats the leading arms on
  seeds 1 and 2, which a1 never used.

## a2 is held, 2026-12-23 01:50

Kaggle answered the a2 push (01:26) with a rate limit, so whether the kernel exists is
unknown. The ledger never repeats such a push on its own: if the kernel exists it
resumes by itself, otherwise declaring it unsent needs the owner's explicit request.
a2 is unchanged and waits for that. h1 (rivals only, holdout) is next in the queue.

## h1 result, 2026-12-23 04:56 (rivals only, 50 holdout tables, 1 seed, 3000 fits, 0 errors)

Each rival gets 20 configurations and keeps the one with the lowest validation loss.
Test loss against the tuned CatBoost, one vote per table, 90% intervals:

| Arm | Mean % | Median % | Interval | Tables better | Mean rank (of 9) |
|---|---|---|---|---|---|
| CatBoost, 20 trials | 0 | 0 | - | - | 2.51 |
| LightGBM, 20 trials | +7.7 | +0.3 | +0.8 to +20.7 | 34% | 3.47 |
| CatBoost, default | +9.0 | +0.3 | +0.3 to +27.7 | 28% | 3.84 |
| XGBoost, 20 trials | +9.5 | +0.9 | +1.7 to +24.6 | 20% | 4.60 |
| LightGBM, default | +10.3 | +2.3 | +3.0 to +23.5 | 10% | 5.99 |

The means are driven by a few multiclass tables, so the medians and ranks matter more.
**The bar for the final comparison is CatBoost with 20 trials.** No arm of ours has been
run on these tables.

## b1: the library's own code, written 2026-12-23 before launch

b1 runs 12 arms on the 37 dev tables with seeds 1 and 2. It does not replace a2,
which stays held: a2 varies the research trainer, b1 tests what a user would install.

- **Pairs** (`split_pairs=1`) count as confirmed if, in at least two of the three shapes
  (`const`, `linear`, `obl`), the arm with pairs has a mean log-loss ratio whose 90%
  interval lies below 0 against the same arm without pairs, and more than half of the
  tables improve. Otherwise the option stays undocumented as a recommendation.
- **Level skipping** (`oblivious`) counts as better than `symmetric` if `rl_obl` passes
  the same test against `rl_sym`. The library's `symmetric` rule drops a split that is
  invalid at any node of the level; the research trainer's symmetric arm, the best
  constant-leaf arm of the first screen, never had that restriction.
- Comparisons with CatBoost are reported for all arms and decide nothing here.
