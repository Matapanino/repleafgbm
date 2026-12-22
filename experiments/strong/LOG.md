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
