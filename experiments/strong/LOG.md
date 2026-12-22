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

The Kaggle account is shared with two other projects whose ledger lives
elsewhere, so this lane plans for two CPU kernels at a time instead of four.
Wave 1 is rebuilt as `w1b`: the same 24 arms with two seeds instead of three, and
without `helena` (100 classes, cost only). The plans w1, w2, w3 and rh in the
default ledger were never launched and are superseded.
