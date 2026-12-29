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

## b1, first part (34 of 37 tables), read 2026-12-23 08:38

The kernel stopped early: `KDDCup09_appetency` has columns without a single value, the
linear leaves turned them into NaN, and the Rust backend aborted (fixed in aab0a7a).
`connect_4` has no numeric column, so the linear-leaf arms cannot run on it as declared.
The verdict waits for the rest of seed 2. So far there are 36 cells: 34 tables on seed 1 and
two of them also on seed 2. The last row uses seed 1 only. In % test loss:

| comparison | mean | 90% interval | tables better |
|---|---|---|---|
| pairs, `const` | -3.40 | -5.31 to -1.64 | 62% |
| pairs, `linear` | -2.49 | -4.08 to -1.07 | 74% |
| pairs, `obl` | -2.28 | -3.55 to -1.10 | 76% |
| `rl_obl` against `rl_sym` | -5.15 | -10.70 to -0.85 | 76% |
| `rl_obl_pairs` against `cat_default` | -2.19 | -3.35 to -1.15 | 62% |
| `rl_obl_pairs` against the CatBoost chosen on validation | -1.38 | -2.39 to -0.43 | 56% |

`rl_obl_pairs` was read out of twelve arms, on one seed, and the CatBoosts are two fixed
settings, not a 20-trial search.

## c1: new mechanisms, written 2026-12-23 before launch

54 arms on the 37 dev tables with seeds 1 and 2 (`arms_c1.py`). The ideas come from five
independent notes written the same morning. Two base shapes, `S` (symmetric trees with pair
columns, constant leaves) and `L` (leaf-wise trees with pairs and path-linear leaves);
every other arm changes one thing.

- **A mechanism passes** if, with both seeds averaged per table, its mean log-loss ratio
  against its own base has a 90% interval below 0, more than half of the tables improve,
  and the mean is below 0 on each seed. About 35 such comparisons are made, so about two
  passes by luck are expected: a pass earns a place in the next combined run on new
  seeds, not in the library.
- **Exact cuts** (`_mid`, `_rand`) also need `visualizing_soil` at least 10% better on both
  seeds, because that table is where the idea came from. `_left` is the control: if it does
  as well, the placement inside the gap is not the reason.
- **`_evid`** must beat `L_deep`, not only `L`; otherwise it is only a tree-size effect.
- **Linear rounds** (`_back`: one before the first tree; `_every`: one every five rounds) read
  each column as the rank score of its bin and take the step that is best on rows outside
  the sample. The unbounded version won 26% on `vehicle` and 10% on `Moneyball` and lost 105%
  on `SGEMM_GPU` and 39% on `cpu_act`. Because the first two tables suggested the idea, a pass
  must also hold without them, and no table may be more than 5% worse on average.
- **Pruning** (`_prune`: grow in full, then cut each branch whose splits together do not lower
  the loss on rows outside the sample) must beat the same tree without pruning, and the deep
  versions must also beat the plain base. Accepting or refusing each split as it is found was
  dropped before launch: on toy data it stopped at a few leaves even with a clear signal.
- **`_nan`** (a pair is missing where a parent is) can only matter on tables with missing
  values, so it is read on those tables alone.
- **Teams** (three shapes fitted separately) must beat both `S` and `S_bag3`, the bag of
  three equal shapes, and are compared with `cats_mean` and `cats_race`.
- **Mixing shapes in one run** ends if neither `mix_` arm beats the better of `S` and `L`.
- The distance to the target is read as the best single arm against `cats_race` on all 37
  tables, `visualizing_soil` included.

## c2: optimiser ideas, written 2026-12-23 before launch, runs before c1

One tree is one gradient step in function space, and the trainer takes that step in the
plainest way: fixed rate, no memory. c2 (`arms_c2.py`, 24 arms, 37 dev tables, seeds 1 and 2)
borrows from neural-network optimisers:

| arm | counterpart | what changes |
|---|---|---|
| `_mom` | Nesterov momentum | gradients at a look-ahead point; same effective rate |
| `_decay` | decoupled weight decay | the score is pulled towards its start each round |
| `_avg` | iterate averaging | predict with an average weighted to the last rounds |
| `_anneal` | rate decay | return to the best round and go on at 0.3 of the rate, twice |
| `_rec1`, `_rec3` | several steps per batch | old trees get new steps without a new split search |
| `_clip` | gradient clipping | outliers are limited in the split search, not in leaf values |
| `S_snr`, `S_norm` | Adam's division by the noise | leaves, or nodes of a level, are weighed by their noise |
| `_opt` | - | clip, averaging and one old tree together |

A pass needs what c1 needs: against the base, a 90% interval below 0, more than half of the
tables better, and a mean below 0 on each seed. In addition:

- **Step rules** (`_mom` to `_rec3`, and `_opt`) must beat the plain rates 0.025 and 0.10 in
  the same way. A rule that only matches another rate is worth nothing once both sides tune.
- **`_clip`** acts on regression only and is read on those 13 tables.
- About 18 rules are read, so one pass by luck is expected; a pass is repeated on new seeds
  before it reaches the library.
- `_lr025` stops at the same 3000 rounds, so its result on the four capped tables is no
  evidence about small rates.

## b1, second attempt, read 2026-12-23 09:22, and b2

The second attempt of b1 began again from the first cell, because Kaggle does not mount the
output of a kernel that ended in an error, and it aborted at the same table. All 432 results
that both attempts share are equal in every field except the run time. Three changes:

- a resumed kernel now carries the finished records inside its own script;
- a worker process that dies costs one cell instead of the whole run;
- on `connect_4`, where every column is categorical, the linear-leaf arms use constant leaves.

b2 is b1 with these changes and with the library fix of aab0a7a. It keeps the 37 finished
cells of b1 and fits the other 37. The rules written for b1 decide on b2's results.

## c2 result, read 2026-12-23 11:10

74 of 74 cells, no errors. **No optimiser rule passes.** Mean change of the test loss in percent
(37 tables, 90% interval) against the same tree at rate 0.05:

| rule | on `S` | on `L` |
|---|---|---|
| rate 0.025 (plain) | -0.55 [-0.91, -0.19] | -1.05 [-1.73, -0.42] |
| rate 0.10 (plain) | +0.94 | +1.18 |
| momentum | +0.18 | -0.17 |
| decay | +6.07 | +1.87 |
| average of iterates | -0.09 | -0.08 |
| anneal | -0.20 [-0.29, -0.12] | -0.41 [-0.66, -0.19] |
| one / three old trees again | +0.75 / +1.98 | +1.41 / +2.69 |
| clip, 13 regression tables | -0.72 [-1.83, +0.16] | +0.76 |
| leaf by signal to noise / level by noise | +0.06 / -0.23 | - |
| clip + average + one old tree | +0.50 | +1.25 |

- Halving the rate beats every rule and costs 1.9 times the trees. It is what rivals gain from
  as well, so it is a setting for the final comparison and not an advantage.
- Annealing helps on three tables in four, on both trees, but uses 2.1 times the trees and is
  behind the plain small rate. Not adopted.
- Momentum needed as many trees as the plain rule at the same effective rate, so the saving
  reported for accelerated boosting did not appear here. Not adopted.
- Fitting old trees again is worse the more it is done: new splits are worth more than better
  values on old ones. Not adopted; a fully corrective refit is less promising for it.
- Decay is ruined by tables whose target is nearly noise-free (`visualizing_soil`, `SGEMM_GPU`).
  On `L` it is better on 68% of tables with a median of -0.8. That was seen after the fact and is
  no result.

## d1: trees that bend, written 2026-12-23 before launch

A boosted tree is a staircase, and it never changes after it is grown. In d1 (`arms_d1.py`,
13 arms, 37 dev tables, seeds 1 and 2) the greedy tree is only the starting point: every
numeric node routes a row to both sides with share sigmoid((cut - bin) / width), a few damped
Gauss-Newton steps move the cut and the width of each node, and the overlapping leaves are
solved together. A narrow width is today's split and a very wide one removes the node. With
`_auto`, rows outside the sample keep a running score and choose between the hard and the bent
version of each tree.

- **A variant passes** by the rule of c1 against the same tree without bending.
- Smooth targets are where it should help, so regression and classification are also read
  apart; classification must not be more than 0.3% worse on average for the option to be
  recommended without a condition.
- If `_soft1` or `_soft3` (one fixed width) does as well as `_tune` and `_auto`, the learning is
  not the reason and the simple version is kept.
- Nine comparisons are read, so a pass is repeated on new seeds before it counts.
- On toy data the first version did not gain from learning: leaf values were computed leaf by
  leaf although rows belong to several leaves. Solving them together fixed it.

## d1 result, read 2026-12-23 13:44

74 of 74 cells, no errors; `S` equals its c2 results in every cell. Percent change of the test loss,
37 tables, 90% interval:

| arm | against | change | better on |
|---|---|---|---|
| `S_soft1` / `S_soft3` | `S` | -0.19 / +2.48 | 54% / 35% |
| `S_tune3` / `S_tune8` | `S` | -0.12 / +2.67 | 51% / 46% |
| `S_auto` | `S` | +0.14 [-1.18, +1.55] | 49% |
| `C_soft3` | `C` | -1.55 [-4.55, +0.79] | 57% |
| `C_auto` | `C` | -1.65 [-3.01, -0.39] | 65% |
| `sym_auto` | `sym` | +0.42 | 38% |
| `D4_auto` | `D4` | +0.93 | 49% |

By the rules: **only `C_auto` passes**, and on the weaker of the two bases. On `S`, the shape that
leads, bending is not better, and it is 0.46% worse on classification. `C_soft3`, one fixed width
without learning, has nearly the mean of `C_auto`, so learning the cuts is not shown to be the
reason. Fits take 5 to 6 times as long. Not recommended as a default.

Seen after the fact, so a hypothesis and not a result: the zero mean hides large effects that
belong to the table. The same tables gain in all four shapes (rank correlation 0.62 to 0.84; 0.75
between the two seeds): kin8nm -14%, wilt -12%, segment -7%, Moneyball -5%, ozone -5% (mean of the four shapes). The same ones
lose: electricity, houses, phoneme, california_cls, covertype, mostly tables with coordinates or
time, where the target jumps. The choice per tree inside `_auto` does not prevent those losses. The
choice per table on the validation rows does:

| picked on validation | against `S` |
|---|---|
| `S` or `S_auto` | -1.35 [-2.20, -0.59] |
| `S` or `C_auto` | -1.83 [-2.90, -0.86] |
| controls with as many choices: `S` or `C` / `D4` / `S_norm` / `sym` | -0.60 / -0.44 / -0.37 / +0.54 |
| `S`, `L`, `D4`, `S_auto`, `C_auto` against `S`, `L`, `D4` | -0.91 [-1.68, -0.25] |

To be tested on seeds 3 and 4, written now: picking between `S` and `S_auto` on validation beats `S`
and beats picking between `S` and `D4`, by the rule of c1 (changed to the rule of e2 before launch, see f2 under f1). If it holds, bending enters the search
space of the final comparison as an option, not the default.

## e1: straight lines and a generative start, written 2026-12-23 before launch

`arms_e1.py`, 20 arms, 37 dev tables, seeds 1 and 2. Two weaknesses of boosted trees are
addressed one at a time.

**Lines.** Trees draw a straight effect as a staircase. Before every tree, up to 20 component-wise
linear steps are taken as in glmboost: the one column whose line lowers the loss most, at a small
rate, kept only if the line also helps on training rows outside the sample. New here: a line is
used only if it carries at least 85% of everything the column explains on its own, so bent and
stepped effects stay with the trees. c1 tests a different version (one ridge over all columns).

**Trees only for what is not straight.** `S_full` grows each tree on what is left after the whole
line, although only a tenth of the line is added to the model, so no split is spent on a straight
effect. `S_node` does the same inside the tree: a node whose best column is straight (BIC and the
same 85% test, both read from its histogram) takes that line out before it looks for a split, so a
slope may differ by region. `_full_node` combines both and lets pair columns compete as lines.

**Generative start.** From the generative trees of the s6e12 work: a tree per column predicts it
from the columns before it, and a row is scored by how much better each class explains it. There,
on some 700,000 rows, they lost to direct trees and did not improve the stack. The reason to try
again is that such models need fewer rows, and these tables have at most 10,000. Changes made on toy data
before launch: one learned weight per column (redundant columns counted their evidence twice);
splits scored by a mixture of generating and separating; a chain of mean differences under squared
loss for regression; harder shrinkage of small leaves; the other rows scored by one fold model at a
time, as the training rows are; and only half of the score is used as the start.

- **A variant passes** by the rule of c1 against the same tree without it.
- `S_line_free` (no straightness test) and `S_nb` (independent columns) are the controls. If
  `S_line` does not beat `S_line_free`, the test is dropped; if `S_gen` does not beat `S_nb`, the
  chain of columns is not what helps and only the simple version is kept.
- Expectation, to be checked: lines help regression most; the generative start helps tables with
  fewer than 5,000 training rows and does nothing or harm above. These groups are read apart, but
  a pass is decided on all tables.
- `S_full` is also read against `S_line`, and `_full_node` against `_line_pairs`: if the stricter
  division of labour is not better, the simpler version is kept.
- Sixteen comparisons with a base are read, so a pass is repeated on new seeds before it counts.
- On toy data (300 and 1,500 rows, four worlds) the chain of columns was level with independent
  columns in three worlds and clearly worse in the fourth, where only a product of two columns
  matters. It is in the screen because real columns depend on each other in ways the toys do not.

## e1 result, read 2026-12-23 16:44

74 of 74 cells, no errors; `S` equals its d1 results. Percent change of the test loss against the same
tree without the option, 90% interval:

| arm | all 37 | regression (13) | classes (24) | better on |
|---|---|---|---|---|
| **`S_full_node`** | **-1.84 [-2.93, -0.86]** | -4.24 [-6.67, -2.08] | -0.52 [-1.21, +0.09] | 65% |
| **`L_full_node`** | **-1.75 [-2.84, -0.69]** | -1.78 | -1.73 | 81% |
| **`L_line_pairs`** | **-1.60 [-2.48, -0.77]** | -0.69 | -2.09 | 70% |
| **`L_line`** | **-1.46 [-2.22, -0.73]** | -1.38 | -1.50 | 81% |
| `S_line_pairs` | -1.03 [-2.47, +0.68] | -0.72 | -1.20 | 68% |
| `S_line` / `S_line_free` | -0.76 / -0.40 | -1.57 / +0.42 | -0.33 / -0.85 | 57% / 62% |
| `S_full` / `S_node` | -0.47 / -0.71 [-1.55, +0.04] | 0.00 / -2.92 | -0.72 / +0.50 | 68% / 62% |
| `S_nb` / `S_gen` / `S_gen0` | +1.29 / +1.58 / +3.18 | | -0.69 / +0.18 / +0.35 | |

- **Lines outside and inside, trees for the rest, passes on both shapes.** Without visualizing_soil,
  SGEMM_GPU, cpu_act and Moneyball `S_full_node` still gains 0.78 [0.26, 1.34]; 18 tables move down by
  more than 0.5 points and 4 up. It costs 1.9 times the time of `S`.
- Global lines alone break visualizing_soil, a table without noise (+17% to +47%); lines inside the nodes
  repair it (-12%). Without that table `S_full_node` and `S_line_pairs` are level (+0.21 [-0.35, +0.84]),
  so what the node lines are shown to add is safety, not average accuracy.
- The expectation holds: regression gains most on `S`, small tables gain more than large ones.
- **The generative start fails.** The chain of columns does not beat independent columns, so it is dropped.
  Independent columns help classification a little (-0.69 [-1.31, -0.18]; on top of the lines -0.53
  [-1.02, -0.08]) and harm regression. That split was seen after the fact: one arm in f2 may test it.
- The straightness test is kept: `S_line_free` is 0.36% worse on average, though only through one table.
- The reviewer's calls: direction right on 8 of 11, 6 of 7 and 12 of 14 tables called; rank correlation
  with the outcome 0.17, 0.43 and 0.59. The claim that few tables need lines inside nodes stands.

Against the better of default and tuned-default CatBoost, chosen on validation like ours (34 tables, nearly
all seed 1): `S_full_node` alone -4.06 [-5.72, -2.46]; the choice of `S_full_node` and `L_full_node` -4.45
[-6.03, -2.92], better on 85%, two tables worse by more than 0.5 points; regression -4.57, binary -3.34,
multiclass -8.91 (4 tables). Before e1 the same number was -2.85 at this rate. These tables were used to
choose the design, and the arm is the best of sixteen, so the number is optimistic.

## Units

`verdict_*.py` prints percent (geometric mean of the ratios). Tables that quote single numbers of the
first screens are 100 x the log ratio: small values are the same, large ones are not. The ridge
before boosting costs SGEMM_GPU +105.5 log points, which is +187%, and gains 26.0 on vehicle, which
is -23%.

## e2: lines inside trees, second design, written 2026-12-23 before launch and before any e1 result

Four independent reviews of the e1 design, then one trainer with what survived a shared toy
comparison (nine worlds, 400 and 1500 rows, seeds not used for tuning). `arms_e2.py`, 14 arms, 37 dev
tables, seeds 1 and 2.

| arm | what is new | why |
|---|---|---|
| `_slope` | a cut is also scored by the change of one column's slope, and hands both slopes on | once the line is out, a region with another slope has mean zero on both sides of every cut: the search is blind to it |
| `_joint` | one ridge over all columns before each tree; columns whose effect next to the others is bent are refused | near-copies of one column only matter as differences, which one-column lines cannot see |
| `_T`, `_Troot` | a line gets its own step, as large as its evidence, priced by depth; at the root only for `_Troot` | at the learning rate the tree chases the same straight effect with steps |
| `_full100` | 100 one-column steps instead of 20 | the cheap control of `_joint` |
| `_path` | raw-value ridge in the leaves on top | bins cannot follow a line inside a bin |

Toy results in points against `S`, 400 rows, 4 seeds: slope differs by region -9 to -11 (`_slope`),
near-copies -23 (`_joint`) against -10 to -14 for one-column lines, straight in the log -8 (`_T`),
steps only -0.4 (`_slope`), +0.4 (`_Troot`), +2.7 (`_joint_slope`). At 1500 rows gains are a third of that.

Dropped after the toy comparison: a trust factor and a threefold rate for node lines, shrinking node
lines at the learning rate, several root lines at the learning rate, one line column per level, a veto
on rows outside the sample. The joint line keeps 64 columns and gains nothing when two of 90 columns matter.

Rules, fixed now:

- **Pass** against the base: 90% interval below 0, mean below 0 on each seed, and among the tables
  that move by more than 0.5 points more improve than worsen. This replaces "better on more than half
  of the tables", which counts tables on which nothing happens.
- **Kept** only if it also has a mean below the simpler version named in `verdict_e2.py`: `_slope`
  against `S_node`, `_joint` against `_full100` and `S_line`, `_T` against `_Troot`, combinations against
  their parts.
- Two groups are named before launch. Global lines should show on vehicle, Moneyball, qsar_biodeg,
  ozone, nomao, us_crime; slope cuts on kin8nm, cpu_act, houses, SGEMM_GPU, covertype, electricity.
  A pass that comes from other tables only is reported as unexplained.
- `SGEMM_GPU` has near-copies of its target among its columns. A mean that needs it is no pass.
- Twelve arms are read, so one pass by luck is likely; a pass is repeated on new seeds.
- One reviewer expects almost no table to gain from lines inside nodes. That reviewer's calls for e1
  are in `predictions_e1.csv` and will be scored.

## a2 is released, 2026-12-23 14:58

Kaggle lists no such kernel among 1100 of the account and answers its status like that of a name that
cannot exist. With the user's approval the push of 01:26 is recorded as not sent. It had held one of
four CPU places; e1 started 30 seconds later. a2 goes last: it varies an older base.

## f1: confirmation on new splits, first written 15:00, rebuilt 16:46 on 2026-12-23, before launch

`arms_f1.py`, 16 arms, 37 dev tables, seeds 3 and 4, which no choice has used. Read by `verdict_f1.py`.
The version of 15:00 tested bending; e1 finished before f1 was sent, so f1 now tests what passed e1,
and bending moves to f2 with whatever passes e2.

- The pass rule is that of e2: interval below 0, both seeds below 0, more tables down than up among
  those that move by more than 0.5 points; also without SGEMM_GPU.
- **Lines and trees**: `S_full_node` against `S`, `L_full_node` against `L`, `L_line` against `L`.
- **Rate 0.025** (passed c2): `S_lr025` against `S`, `L_lr025` against `L`.
- Five rules, no other claim. A rule that fails here is dropped, not repeated on more seeds. If `L_line`
  and `L_full_node` both pass, the simpler one is kept unless the other has the lower mean here too; the
  same between `S_full_node` and `S_line_pairs`.
- Read without a rule: two and four settings of ours against as many of CatBoost, both chosen on
  validation. The tables are the ones the trainer was developed on; the verdict stays with the 50
  held-back tables and the tuned CatBoost.

For f2, on the same seeds: `S` or `S_auto` chosen on validation against `S` and against the choice
between `S` and `D4`; `C_auto` against `C`; the arms that pass e2, against `S_full_node`. The rule named
after d1 was that of c1, a gain on more than half of all tables. A choice between two arms leaves about half
of the tables exactly unchanged, so that rule could not be met by a real gain; the rule above is used.

## The map, 2026-12-23 17:16, and what changes

After e1 one reviewer went through all results (`h1` excluded) and drew a map. Recomputed here before
use; percent against `S`, 37 tables, splits 1 and 2:

| choice per table | all | under 2,000 rows (7) | from 6,000 rows (18) |
|---|---|---|---|
| `S_full_node` everywhere | -1.84 | -4.14 | -0.50 |
| best of 2 on validation | -2.46 | -4.18 | -1.40 |
| best of 4, with bent trees | -2.89 | -3.54 | -1.48 |
| best of all 52 arms on validation | -3.16 | -2.55 | -2.37 |
| best of all 52 on the test rows (luck included) | -5.19 | -8.92 | -2.74 |

- **What was optimised is not what will be judged.** All screens compare one fixed setting with `S`; the goal
  is 20 settings against 20. On small tables more settings make us worse. From now on every candidate is
  also read by `judge.py`: k of ours against the first k of CatBoost's 20 trials.
- cpu_act, visualizing_soil and Moneyball carry 59% of the gain of e1. Variants of one family cannot be
  told apart on these tables, so they are no longer ranked against each other.
- Leaf-wise trees beat `S_full_node` by 2 to 7% on both splits on six large tables.
- New work uses splits 3 and 4; 5 and 6 stay untouched for one last look at the finished recipe.
- **Parked: b2 and c1.** Their bases have no lines, so a pass would have to be repeated. The question of b2, whether the
  library options are worth recommending, returns with the finished recipe. a2 is last for the same reason.

Six lanes started at 17:20: a smooth model beside the trees, hinges and category levels, when to trust the simple
part, larger trees for larger tables, bags with an early race, and a second set of development tables.

## g1: the opponent on the development tables, written 2026-12-23 17:20 before launch

`arms_g1.py`: trials 2 to 19 of the CatBoost search of `arms_rivals_tuned`, 37 tables, split 3; trials 0 and 1 come from
f1. No rule: this is the yardstick for `judge.py`. The settings are those written on 2026-12-22 and are not changed.
Calls of the map before the result: four settings of ours against twenty end between -1.5 and -3; tables
under 2,000 rows lose 2 to 4 points of their lead.

## e2 result, 2026-12-23 17:26 (74 of 74 cells, no error, 41 minutes)

Percent against `S`, 37 tables, splits 1 and 2, 90% interval:

| arm | all | regression (13) | classes (24) | verdict |
|---|---|---|---|---|
| `S_full_slope` | -1.64 [-2.72, -0.70] | -3.99 | -0.34 | passes, below both parts |
| `S_joint_slope_path` | -1.29 [-2.47, -0.19] | -2.54 | -0.61 | passes, below both parts |
| `S_slope` | -0.97 [-1.97, -0.10] | -3.42 | +0.38 | passes, below `S_node` |
| `S_joint_slope` | -0.65 [-1.90, +0.54] | -1.75 | -0.05 | no |
| `S_full100` | -0.54 [-2.25, +1.68] | -0.21 | -0.72 | no; as `S_full` (-0.08) |
| `S_Troot` / `S_T` | -0.18 / +0.96 | +0.50 / -1.80 | -0.55 / +2.48 | no |
| `S_joint` | +0.56 [-1.50, +3.26] | +1.77 | -0.08 | no |
| `L_joint` / `L_T` against `L` | -1.30 / -0.46 | -2.62 / -1.57 | -0.58 / +0.15 | no |

- **None of the three improves on `S_full_node`**, which passed e1: `S_full_slope` +0.20 [-0.24, +0.71],
  `S_joint_slope_path` +0.55, `S_slope` +0.88. The slope cut does the work of the node lines (it also repairs
  visualizing_soil, where root lines alone cost 46%), at the same price in time. It replaces nothing.
- The groups named before launch came true: slope cuts gain on all six tables named for them (-4.7 with
  root lines), the joint ridge on five of the six named for it (-5.6), above all vehicle (-16).
- The joint ridge breaks segment (+17.5) and visualizing_soil (+56); a line with its own step (`_T`) costs classification
  2.5. Both are dropped. Twenty one-column steps are enough.
- What is left open: slope cuts on top of `S_full_node` were not an arm of e2. The toy worlds favour them; one arm of f2.

**The same setting gave other numbers in e2.** `S` was identical to the last digit in c2, d1 and e1,
although the code changed in between; in e2, on a machine 1.7 times as fast, 6 of 74 cells of `S` and 70 of
74 of `L` differ. The code was compiled for the machine it ran on, so another CPU rounds differently and near-ties
fall the other way. Size of that noise: `S` -0.01 on average, `L` -0.45 [-0.93, -0.01], 3.1 per cell.
Comparisons within a run are not affected; comparisons across runs, above all for `L`, are blurred by about
half a point. From f1 on every x86 machine gets the same instruction set, and the log names the CPU.

## A second set of development tables, 2026-12-23 17:35, not built yet

`data_dev2.py` draws 36 public tables (14 regression, 16 binary, 6 multiclass) and 16 reserves from CC18, CTR23, TabArena
and the Grinsztajn suites by a hash of their source, without looking at any result. No source is shared with the 91
tables of the first kernel, held-back ones included; names, ids, row counts and column names were compared
here, and the script compares the values themselves on Kaggle and drops what shares rows. Rules on size, trivial tables and
rare classes were written before the draw. Limits: only two binary tables reach the cap of 10,000 rows, and several
simulated tables are nearly free of noise, so medians are read beside means.

Use: a mechanism that passes on the first set is run once on the second with the same settings. Tuning on it is not allowed.

## The lanes, 2026-12-23 18:25 (toy data only; percent against `S_full_node`)

Each lane was built in its own copy, merged into one trainer
and checked: identical to each lane's own trainer with its option on, and to the old trainer in 282 of 282 old settings.

| lane | outcome | 400 rows | 1500 rows |
|---|---|---|---|
| smooth model (`sm_*`) | a kernel ridge, scored out of fold, competes with the tree of every round | two-way product -6, robot arm -23 | -2, -12.5 |
| | the same scores as a starting point: no, trees cannot take a ramp back | steps +17 to +21 | |
| curves (`glm_hinge`) | a whole one-column curve competes with the line | smooth -8, hinge -6 | -3, -2 |
| levels (`glm_cat`) | level means beside the lines | categories -8 | -3 |
| capacity | the leaf-wise arms keep 80% of their pair columns from tree to tree, the symmetric arms none | pairs -5 | -4 |
| | the symmetric arms cut category codes as ordered numbers; sets of levels existed (`sym_cat`) but never met a real table | categories -10 | -4 |
| trust | why lines sometimes hurt: with 0.5*x taken out of x*(z>0), what is left has no single cut that gains; cuts for a change of slope see it (`slope_split`), with classes only on a drawn column (`slope_draw`) | almost no noise -44, others -1 | -26, -0.5 |
| | fewer lines (price, stop, gate, smaller step): no gain | | |
| team | averages pay a little (two seeds -0.5 for twice the cost), choosing after 100 rounds does not | | |

Second look at real tables, by the orderer: keeping pairs gains 2.1 on the five large tables the lane looked at, but +0.90 [-0.95, +3.63]
on all 37 (`keep8` against `ob_mix_imp`) and -2.33 [-4.74, -0.37] in another pair of arms (`C` against `rl_const_pairs`): open. The lead over
CatBoost (choice of two) is 1.7% on the 19 tables with categorical columns and 6.6% on the 18 without: categories are the weak spot.
Together the parts add up on fresh toy seeds, but curves and kept pairs cost `steps` 1.8 at 1500 rows (2 seeds). Two more lanes started: the
smooth model for classes, and categories.

`bench.run` could lose a whole kernel when a worker died just before the next cell was handed out; repaired (12 of 12 repeats pass, before 8 of 12).

## f2: the parts on real tables, written 2026-12-23 18:27 before launch

`arms_f2.py`, 21 arms, 37 dev tables, splits 3 and 4, read by `verdict_f2.py`. Reference: `S_full_node`, in the same run.

- **PASS**: the rule of e2 on all tables (interval below 0, both splits below 0, more tables down than up among those that move, also without
  SGEMM_GPU).
- **part**: no pass, but on the tables named for the part (list in the script, taken from the lanes' predictions) the mean is at or below the
  bar on *each* split, and the mean over all tables is not above 0. The bars: smooth model, kept pairs, level sets -1.0; curves, levels, slope cuts -0.5.
- A part that must beat a simpler one (`_smooth` the linear kernel, `_pool` plain `_keep`, `_curves_lev` the curves alone) is kept only if its mean is lower.
- `S_fn_all` is kept as a recipe only if its mean is below that of its best part.
- What passes or counts as a part goes once, unchanged, to the second table set. Nothing is tuned on splits 3 and 4.
- Predictions of the lanes: smooth model -0.5 to -1.0 with kin8nm at -10; curves -0.4; kept pairs with sets -1.0, harm on ozone and qsar_biodeg.
- Slope cuts: named tables are SGEMM_GPU, visualizing_soil and kin8nm (their lane: no gain there means the explanation does not carry over, drop
  both arms). The drawn column acts on class tables only; regression cells equal `S_fn_slope` and are read as such. Added 18:29, before launch.
- Categories (lane report 19:10, added 19:16, before launch): `S_fn_cats` lets a column use sets of levels by its evidence on unseen rows and adds
  crosses chosen on unseen rows; `S_fn_sets` is its control. Its named tables are the nine the lane listed. The lane's own rule: drop the crosses if they do not
  add 0.3 there, drop all of it if it is not 0.5 better than the control there, or if a table under 2000 rows loses more than 3 on both splits.
  Lane's guess: -1.2 on the 19 tables with categories. On tables without categories these three arms equal `S_fn_curves`.
  Orderer's check on seeds 500 to 504, four of the eight worlds new to the lane, 1500 rows, against `S_full_node`: control / candidate
  cross of two -1 / -28, triple +15 / -22, thirty useless columns +6 / 0, store and weekday -11 / -16, classes by a cross -3 / -17, no cross -4 / -4.
- Smooth model for classes (lane report 19:15, added 19:20, before launch). The orderer's guess, that least squares on class indicators is the weak point, is
  measured false: a logistic refit changes -0.2 ±0.3. The old class worlds held little that is smooth; on a robot arm cut into classes the rival gains 7 to 20%. What
  helps is to judge each metric on rows that did not learn it (`sm_pick`): product -0.5 to -3.4 for two classes, -6.3 to -7.9 in regression (400 rows). Orderer's check on
  new seeds, 5000 rows (the lane had none above 1500), linear kernel / as before / judged: product -0.1 / -1.2 / -1.4, two classes -0.3 / 0.0 / -0.3.
  A linear kernel in the race gains up to 2 where nothing is linear, by replacing bad trees, so a smooth arm counts only if it beats `S_fn_smooth_lin`.
  `S_fn_smooth_pick` replaces the metric choice in the recipe if it beats `S_fn_smooth`; `S_fn_smooth_logit` is kept only if it beats `S_fn_smooth_pick` on class tables.
- `S_fn_all_cats` is everything together, the likely recipe (with the metric choice as before, so that it differs from `S_fn_all_slope` in one part).
- Bending (`S_auto`, `C_auto`), promised for f2, moves to a later run: it costs five times the time and aims at the same tables as the smooth model.

## The second table set is built, 2026-12-23 22:56 (before any fit on it)

`dev2.json`, from the private kernel `repleaf-strong-data-dev2`: 35 tables (14 regression, 15 binary, 6 multiclass; 21 with categorical columns; 12 with
under 2000 training rows, 16 with 6000 or more). 36 were planned. Six were dropped by the overlap rule and five of them replaced from the reserves.
Several of those six look like chance matches of small integers (a survey against `cpu_act`), but the rule was fixed before the build and stays.
No name and no table value set is shared with the first 91 tables. Runs on it: `push.py --manifest dev2.json --data masayakawamata/repleaf-strong-data-dev2`.
Rule, as before: what passes f2 is tried here once, unchanged. Nothing is tuned on these tables.

## A slow start-up found in f2, 2026-12-24 02:13

`run.py` imported numpy before `bench.py` limited the threads, so four workers fought with four BLAS threads each. Only arms that compute a smooth score
suffer: 60 to 300 s instead of a few, on tables of any size, about 40% of the run. Fixed in the template for runs built from now on; f1 (registered before) has no
such arm. Times of smooth arms in f2 are therefore not to be read.

## f2 read by its rules, 2026-12-24 02:52

74 of 74 cells, no errors, `verdict_f2.py` as written before launch. Change against `S_full_node`, percent, 37 tables, splits 3 and 4:

- **PASS**: `S_fn_smooth_safe` -1.12 [-1.80, -0.54], `S_fn_smooth_pick` -1.11, `S_fn_smooth` -1.05. All beat the linear kernel (-0.15), so what helps is the smooth
  model and not only the skipping of bad trees. `S_fn_smooth_logit` passes the numbers (-0.94) but does not beat `_pick`: dropped by its own rule.
- **part**: level sets `S_fn_cat` (electricity, connect_4 and churn together -2.74, all tables -0.09).
- **no**: curves +0.99, curves and levels +0.32, kept pairs +0.03 (named tables -2.81 and -0.88; the second misses the bar), slope cuts +0.30, levels by evidence
  +0.23, crosses +1.68 (three tables lose 11 to 39), all together +0.22, with slope cuts +0.27, with crosses +3.44.
- My synthetic worlds promised the crosses -28 and the slope cuts -8; real tables say no to both. Worlds built around a mechanism only show that it runs.
- One table (visualizing_soil, R2 0.99999) moves whole means by 2 to 4 points. With a floor of 1% of a constant guess's loss the verdicts stay the same.

g1, split 3 only: `S_full_node`, one setting, against the best of 18 CatBoost trials: -1.67 [-3.08, -0.26].

## i1 and i2: the second table set, written 2026-12-24 02:55 before any fit on it

`arms_i1.py` (14 arms) and `arms_i2.py` (CatBoost trials 2 to 19), 35 tables of `dev2.json`, splits 3 and 4, read by `verdict_i1.py`.

- **Measure, fixed now**: mean over tables of log((loss + c) / (reference + c)), c = 1% of the loss of a constant guess (spread of the target; log of the number of
  classes). Plain ratios are printed too, but the floor decides.
- **HOLDS**: 90% interval below 0 and both splits below 0. **leans**: both splits below 0. **no**: the rest.
- `S_fn_smooth_safe` is the first choice (lowest mean and mildest worst table in f2) and carries the claim. If it is "no" against `S_full_node` or against the
  linear kernel, the smooth model leaves the recipe. Lines leave the recipe if `S_full_node` is "no" against `S`.
- Level sets are judged on the 21 tables with categories. `S_safe_cat` was not run in f2: it is new, and counts only as a pair of parts that both hold.
- **Against CatBoost**: `S_fn_smooth_safe` alone against the best of 20 trials by validation loss, then four settings of ours (order in the script) against 20.
- Nothing is tuned here, whatever comes out. What is dropped here is dropped.
- My guess: lines -1.0, smooth -0.6, level sets -0.3, one setting against 20 trials -1.0 with classes near zero.

## j1: 20 of ours against 20 of CatBoost, written 2026-12-24 02:56 before launch

Where `S_fn_smooth_safe` still loses more than 1% to the best of 18 CatBoost trials (split 3: segment, connect_4, electricity, eye_movements, phoneme), CatBoost's
chosen trial grows depth-wise trees every time; over all 37 tables it does so on 54%. Five tables chosen for losing, so a hint only. Our first choice knows one shape.

`arms_j1.py`: the first choice, the leaf-wise and the depth-wise shape with the same lines and smooth model, then 17 random draws over shape, depth, rate, l2,
sampling, pairs on or off, linear or constant leaves. Drawn once with seed 4 and not redrawn. 37 dev tables, split 3, the cells of f2 and g1.

- Read by `judge.py j1.jsonl g1.jsonl --ours ours#0 ... ours#19 --seed 3`: k of ours against k of CatBoost for k = 1, 2, 4, 8, 20, both chosen by validation loss.
- **Good** if 20 against 20 has its interval below 0. **Search pays for us** if it is also lower than the first setting against 20.
- The depth-wise guess holds if `ours#2` beats `ours#0` on at least 4 of the 5 tables; otherwise the shape is not the reason.
- `ours#0` must equal `S_fn_smooth_safe` of f2 cell by cell (same machine code); if not, stop and find out why.
- These are development tables. The answer steers the recipe and is not the claim.
- My guess: 20 against 20 -2.5, first setting against 20 -2.3, so search adds little.

## i1 read by its rules, 2026-12-24 05:18

70 of 70 cells, no errors, 35 tables no choice had seen, floor of 1%, percent. Read once.

- **Smooth model leaves the recipe.** The arm that carried the claim, `S_fn_smooth_safe`, is "no" against `S_full_node` (-0.24 [-0.49, +0.01], splits -0.72 and +0.25) and "no" against
  the linear kernel (+0.04). `S_fn_smooth` (-1.15) and `S_fn_smooth_pick` (-1.28) read HOLDS, but one table (naval_propulsion_plant, -28) makes the mean: without it -0.21 and
  -0.41, median 0.00. f2 had promised -1.1: seven tenths of it was fitting my own tables.
- **Lines hold**: -1.47 [-2.73, -0.40], both splits. Median -0.21, better on 51% only; without the three largest movers -0.46. A gain on some tables, not on most.
- **Level sets hold**: -3.95 [-6.67, -1.76] on the 21 tables with categories, better on 86%; without the three largest movers -1.61. f2 saw only -0.18 on its 19.
  The symmetric arms had no way to split a category into sets before, so this closes a hole rather than adds an idea.
- `S_safe_cat` does not count (one of its parts fell). Half the rate: no (+0.26).
- **What stands: `S_fn_cat`, lines plus level sets.** Against CatBoost's default and tuned default, chosen by validation: `S_fn_smooth_safe`, the arm named beforehand,
  -2.56 [-5.29, -0.05]; `S_fn_cat` -4.66 [-8.20, -1.64], better on 63%, median -0.62 (read after the parts were judged, so a little favourable). 20 trials come with i2.
- `L_full_node` breaks on tables made of categories (auction_verification +388, kr_vs_kp +88 against CatBoost). It asks for 100 rows per category.

## j1 changed before launch, 2026-12-24 05:19

Not registered, nothing of it seen. The smooth model is out, level sets are in (`ours#0` is now `S_fn_cat` of f2, and must equal it cell by cell), the leaf-wise and
depth-wise shapes ask for 10 rows per category, rows per category (1, 10, 30) join the search, `L_old` keeps 100 for comparison with `ours#1`. Drawn once with seed 4.
The cue for the 100 came from the second table set, so that set can no longer confirm it; the 50 tables kept back can. Rules as written on 02:56; one added:
`cat_min_group=10` stays for leaf-wise trees if `ours#1` is below `L_old` in the mean over the 19 development tables with categories.

## i2: CatBoost with 20 trials on the unseen tables, read 2026-12-24 07:59

70 of 70 cells, no errors, 35 tables, splits 3 and 4, floor of 1%, `verdict_i1.py i1.jsonl i2.jsonl`. Both lines below were fixed before any fit.

- **One setting against 20: no.** `S_fn_smooth_safe` -0.07 [-2.47, +2.24], better on 51%. It has no level sets and loses 2.5 on the tables with categories.
- **Four settings against 20: HOLDS.** -4.45 [-8.62, -1.06], both splits, better on 63%, median -0.82; without the 1, 2, 3 largest movers -2.47, -1.35, -0.93
  (naval_propulsion_plant -53, polish_companies_bankruptcy -33). Chosen: careful with sets 25 of 70, half the rate 16, careful 15, leaf-wise 14.
- Read afterwards, so a hint: the recipe `S_fn_cat` alone -2.23 [-4.28, -0.38], better on 60%, median -1.11; regression -3.9, 6000 rows or more -4.4,
  two classes -0.9, under 6000 rows about zero. The recipe with the leaf-wise arm -4.07 [-8.01, -0.91].
- **The hint about depth-wise trees does not carry over.** On the 8 tables where the recipe loses more than 1%, CatBoost chose depth-wise trees in 5 of 16 cells, no more than elsewhere (33%).
- What is left: two tables lose more than 10 (auction_verification, wall_robot_navigation); two classes and small tables are even at best.
- This set has now answered its question. It may show where we are weak; it can no longer confirm anything.

## Review by `claude -p`, 2026-12-24 10:47 to 10:58

Five separate Opus 5.6 runs with read-only tools, each with its own copy of the material, no view of each other or of my opinion: two on the trainer, one on the comparison
with CatBoost, two for ideas. They could not run code. The 50 tables kept back were not in the material. I repeated every claim below on small tables or on the collected results.

**Errors and holes that are real** (`test_lab_review.py` fails without the fix)
- *Classes: lines were taken out of the gradients by their first-order change.* In the tails the sign turns: with a true log-odds of 2.5x, trees pushed x > 2 back by 0.33 after 10 rounds
  and 0.49 after 40. Exact for squared loss, wrong for classes. Lines gain 3.7% on regression and 0.1% on two classes, and this may be why. -> `glm_exact`
- *Several classes: the step is K / (K - 1) too long*, because the factor scaled the gradient as well as the second derivative (two classes as softmax move exactly 2.0 times the binary step). -> `mc_step`
- *Symmetric trees order the levels of a category by the whole sample, at every depth.* An effect that flips with another column is found in 0 of 6 tables with 12 levels; leaf-wise trees find it always.
  My first check used one seed and 4 levels and seemed to refute this; by luck. -> `sym_cat=2`
- *A useless column of 40 levels beats a weak true column* in 19 of 20 draws; with `gain_charge=1` in 2 of 20. The charge existed and was never measured with level sets. -> `gain_charge`
- Columns with codes of 250 and more are cut like numbers in arbitrary order (loss 0.43 against 0.30). -> `cat_many`
- Root lines have no price: on noise with 240 rows and 30 columns they cost 2%, with 1000 rows 0.4%. -> `glm_price`
- Pair columns with long tails crowd one cell of the equal-width grid. -> `ob_edges`
- `min_data` does nothing in symmetric trees (j1 searches it, so its S draws have one empty dimension).

**Not reproduced**: missing values that cannot be told from the smallest value: the recipe reaches 0.006 (lines and pairs separate them). `nan_learn` is cheap and joins anyway.

**On the comparison**
- *The round limit decides part of it.* At half the rate, 8 tables sit at 3000 rounds and lose 4.3%; the other 27 gain 0.9% (median 0.3%, 22 of 27). "Half the rate: no" was a statement about the limit.
  Without those 8 tables the four settings beat 20 trials by 2.4%, not 4.5%, and the recipe by 1.2%, not 2.2%. CatBoost's slow trials are cut there as well. -> l1
- *My intervals are 90%.* At 95% (t) the four settings read [-9.1, +0.5] and the recipe [-4.7, +0.3]: both include zero. The signed-rank test gives 0.04 and 0.05.
- Redrawing CatBoost's 18 random trials moves the -4.5 by about half a point (-5.3 to -4.3), so the draw was not lucky for us.
- The number named beforehand is -0.1 for one setting. -2.2 for the recipe was read afterwards.

## k1: the review, one switch at a time (written before launch, 2026-12-24 11:10)

37 development tables, splits 3 and 4 (the cells of f2), 20 arms on `S_fn_cat`; a switch that cannot act on a table copies the base there. `verdict_k1.py f2.jsonl k1.jsonl`, floor of 1%.

- `K_base` must equal `S_fn_cat` of f2 cell by cell. If not, only comparisons inside k1 count.
- **Corrections** (exact, exact2, mc, nan, sets2, edges, many) are right by construction and stay unless they do harm on the tables they touch: 90% interval above 0, or a mean above +0.5 with both splits above 0.
  Of exact and exact2 the one with the lower mean stays.
- **Ideas** (charge, sets2_charge, price, imp, noise, flat, clip, two, d8, slow) must win on the tables they touch: 90% interval below 0, both splits below 0, better on more than half.
  With 10 of them, one winning by luck is not surprising; a winner has to repeat on new splits before it enters the recipe.
- **`K_fixes`** (all corrections) is the next recipe if it does no harm on all tables.
- `slow` spends twice the rounds (6000) and is a statement about the recipe, not about CatBoost, which gets the same in l1.
- `noise` runs on all tables, although CatBoost's tuned default uses it for classes only.
- My guesses: exact2 -0.4 on classes, mc -0.2, sets2 -0.3 on categories, charge -0.2, slow -0.4, flat worse, the rest within 0.2.

## l1: does the round limit make the win? (written before launch, 2026-12-24 11:10)

The 9 of the 35 new tables where the chosen CatBoost trial or one of our five settings ran into the limit (`dev2_long.json`), splits 3 and 4, the settings of i1 and i2 unchanged except for
10000 rounds and a patience of 5 / rate on both sides (never below the 100 of before). These rows replace those of i1 and i2; the other 26 tables stay.

- Read: the two lines of `verdict_i1.py` (one setting, four settings, against 20 trials) and `S_fn_cat`, now with 95% intervals beside the 90% ones.
- **The claim of i2 survives** if four settings against 20 stay below 0 with the 90% interval; if the mean falls by more than half, I say that the limit made it.
- The patience of slow trials on the other 26 tables stays 100. That favours us a little and is not measured here.
- My guess: four settings from -4.5 to -3.5.

## j1 read by its rules, 2026-12-24 11:58

37 of 37 cells, no errors, development tables, split 3. `ours#0` equals `S_fn_cat` of f2 in 37 of 37 cells.

- **20 against 20: not good.** -1.48, 90% [-3.80, +1.35], median -1.18, better on 76%. The first setting against 20: -0.78 [-2.14, +0.73], median -0.63, better on 65%.
  k against k: 1 -3.45, 2 -1.94, 4 -2.09, 8 -1.80.
- One table makes the interval: visualizing_soil (+53), solved almost perfectly by both; 19 of our 20 settings end at the round limit there, and validation picked `ours#10` (0.0553 against 0.0556 for the recipe), whose test loss is 29% higher (0.0571 against 0.0443).
  With the 1% floor of `verdict_i1.py` 20 against 20 reads -2.19 with a 95% interval of [-4.21, -0.12]. That is not the reading fixed beforehand, so it does not turn the verdict.
- **Search does not clearly pay**: 20 of ours against our first -0.71 [-2.05, +0.94]. Every drawn setting is worse in the mean than the recipe (+0.2 to +9.3), so the recipe sits well in its space.
- **The depth-wise guess fails**: `ours#2` beats `ours#0` on 3 of the 5 tables (segment -9.0, eye_movements -2.9, phoneme -0.9; connect_4 +3.0, electricity +1.3).
  The kill rule of the second idea of the review (a duel of shapes) asked for 1.5% on validation and test on 2 of electricity, eye_movements, churn: only churn does. Not built.
- `cat_min_group=10` stays for leaf-wise trees by the rule (mean -0.18 on 19 tables), but it is better on 7 only: no real effect here.
- For the final comparison: a floor, a round limit that nobody touches, and 95% intervals, all fixed beforehand.

## m1: may the two library features go to main? Written 2026-12-24 13:40 before launch

What is on this branch in `src/` (`split_pairs`, `grow_policy="oblivious"`) was measured with the library's own code only in b1: the development tables, nearly all on one split.
`arms_m1.py` runs that code on the 35 tables of the second set, splits 3 and 4. No library arm has ever been fitted there. Six arms, no CatBoost: i1 and i2 hold its 20 trials.
Read once by `verdict_m1.py m1.jsonl i1.jsonl i2.jsonl`: floor of 1%, one table one vote, **95% t interval**.

- A comparison **holds** if the interval is below 0, the mean is below 0 on both splits, and more than half of the tables improve.
- **`split_pairs` goes to main** (opt-in, default off) if `rl_obl_pairs` against `rl_obl` holds and `rl_const_pairs` against `rl_const` is below 0 in the mean.
- **`oblivious` goes to main** (opt-in) if `rl_obl` against `rl_sym` holds. If not, it leaves `src/` and stays in the research trainer.
- An error in any cell stops both until it is fixed. No default changes either way.
- Against CatBoost: reported, decides nothing.
- b1 said -2.3 (pairs) and -5.2 (oblivious), carried by a few tables. My guess here: -1.5 and -1.5, and the second may miss the interval.

## k1 read by its rules, 2026-12-24 14:27

74 of 74 cells, no errors, `K_base` equals `S_fn_cat` of f2 in 74 of 74.

- **The corrections do not raise accuracy.** On the tables they touch: exact +0.41, exact2 +0.24, nan -0.10, sets2 +0.14, edges -0.01 (stay: no harm by the rule); mc +0.71 and many +0.58 (dropped).
  All together (`fixes`) +0.19 [-0.28, +0.67]. I had expected -0.4 on classes from the exact gradient after the line; the wrong sign in the tail is real on toy data and does not matter on these tables.
- **PASS, two** (a column with two levels becomes a number, so lines and pairs can use it): -0.87 [-1.49, -0.29] on 15 tables, both splits, better on 67%. Carried by SGEMM_GPU, covertype and churn.
- **PASS, slow** (half the rate, patience 200, 6000 rounds): -0.34 [-0.58, -0.11], both splits, better on 73%; -0.36 without the table at the old limit. CatBoost can do this too, so it is no edge over it.
- No: charge, sets2_charge, price, imp, noise, flat, clip, d8. price (+0.55) and flat (+0.85) are worse than the recipe beyond their intervals.
- So the reviews found real errors and none of them explains the gap in two-class tables.

## n1 and n2: do two and slow repeat? Written 2026-12-24 14:27 before launch

`arms_n1.py`: base, two, slow, both, the four harmless corrections (keep), keep with both. n1: 37 development tables on splits 5 and 6, never used. n2: the 35 tables of the second set, splits 3 and 4.
`verdict_n1.py n1.jsonl n2.jsonl i1.jsonl i2.jsonl`, floor of 1%, read once.

- **two and slow each enter the recipe** if on n1 the 90% interval and both splits are below 0 and more than half of the touched tables improve, and the mean on n2 is below 0.
  NATICUSdroid does not count for two (it gave the idea). For slow n2 is not untouched: i1 had shown half the rate at the old limit.
- **The corrections enter only if their mean is below 0 on both table sets.** This is stricter than the rule of k1 (stay unless harmful): what brings nothing should not be carried into the library.
- `N_base` must equal `S_fn_cat` of i1 on n2. Against CatBoost: reported, not a claim, those tables were read before.
- My guesses: two -0.6 and -0.5, slow -0.3 and -0.6, keep +0.1.

## p1: may level_cat_subsets go to main? Written 2026-12-24 14:42 before launch

The level sets are now in the library (branch feat/level-category-sets, ADR 0016, merged here). The port differs from the prototype in one thing that may matter: the prototype's
symmetric trees have no minimum number of rows per leaf at all, while `symmetric` in the library lets one node veto a set. So the -3.95 of i1 was measured on trees that main does not have.
`arms_p1.py`: 8 arms on the 21 tables of the second set with categories (`dev2_cat.json`), splits 5 and 6, never fitted by anything. `verdict_p1.py p1.jsonl`, floor of 1%, 95% t interval, read once.

- **It goes to main for `symmetric`** if `rl_sym_sets` against `rl_sym` holds: interval below 0, both splits below 0, more than half of the tables better.
- If only `rl_obl_sets` against `rl_obl` holds, it goes in together with `oblivious`, provided m1 lets that in. If neither holds, it stays on the branch.
- The arms with the default guard of 100 rows per category are read for the documentation: does the feature do anything out of the box?
- The tables are the ones that confirmed the idea; only the splits and the code are new. A pass says that the port works, not that the effect is larger than i1 said.
- My guesses: symmetric -2, oblivious -3, with 100 rows about half of it.

## m1 read by its rules, 2026-12-24 15:31: neither feature goes to main

70 of 70 cells, no errors, 35 tables, floor 1%, 95% t interval. The numbers were recomputed from the raw rows.

- **split_pairs: no.** On shared-split trees -0.77 [-3.57, +2.11], better on 54%; without its three best tables +0.78. On leaf-wise trees -1.01 [-3.12, +1.14].
  It costs much on three tables whose training still improves at round 3000: fps_benchmark (+34, both tree shapes), auction_verification (+18), video_transcoding (+4). The cause is not known.
- **oblivious: no.** Against symmetric -12.6 [-26.2, +3.4], better on 77%. The rule asked for an interval below 0 and it is not.
  Read after the fact, so it decides nothing: the interval is wide because of the size of the wins (fps_benchmark -96%, auction_verification -70%), the worst table is +4.8%,
  and a signed-rank test gives p = 0.0003 here and p = 0.003 on the 34 other tables of b1. **A t interval on log ratios punishes a change for winning by very different amounts.** From q1 on the rule uses the signed-rank test.
- I wrote that oblivious would leave `src/` if it failed. I am not doing that yet: p1 is built on it, and the recipe needs these trees. It does not go to main on this evidence. Decide after p1.
- Against the best of 20 CatBoost trials: the shipped library **+10.6** [+0.2, +22.1], better on 17%; oblivious with pairs +1.5 [-2.0, +5.1]. The research recipe was at -2.2. So the library as published is far behind, and the gain is all in the prototype.

### Where the published library loses: small tables with categories

Leaf-wise trees with constant leaves against LightGBM (lgb_td, second set): -3 to -6% in three of four groups, **+18.8% on small tables with categories (8 of 9 lost)**.
The guard explains it. The docs say "LightGBM semantics and defaults" and that is wrong. LightGBM lets a category in with `cat_smooth` = 10 rows in the node and applies `min_data_per_group` = 100 to the *group* added since the last cut;
features with at most 3 categories are split one against the rest with no such guard. The library asks for 100 rows in **every single category**, so a node with 150 rows cannot use most categorical columns at all.
The 100 was checked once (Phase 8b), on three tables of 15,000 rows. Sources: feature_histogram.cpp read today; `cat_rule.py` reproduces the first split of LightGBM 4.6.0 in 175 of 175 random tables without very rare categories
(with them 5 of 150 differ, because LightGBM drops the rarest 1% of the rows when it bins a column).

## q1 and q2: which guard should the library have? Written 2026-12-24 15:31 before launch

`arms_q1.py`, 7 arms: shipped settings and constant leaves, each with the guard as it is, with `min_data_per_group=10` (a default to change, no code) and with LightGBM's rule (`cat_rule.py`, NumPy only); lgb_td for scale.
q1 = the 19 development tables with categories, q2 = the 21 of the second set, splits 5 and 6 of both. `verdict_q1.py q1.jsonl q2.jsonl`, floor 1%, one table one vote, 40 tables together, read once.

- **A guard passes** if, for the shipped settings: signed-rank p < 0.025 (two candidates), median below 0, mean below 0 in both table sets, and on tables with at least 8000 rows the mean is not above +0.5%.
- If both pass, the 10 rows win unless LightGBM's rule beats them by the same test: a number is cheaper than a new kernel in Rust and NumPy.
- A pass is a proposal to change a default, with this report. The tables are the ones on which I found the gap, on new splits, so the size of the gain is not an independent estimate.
- An error in any cell stops the reading until it is fixed.
- My guesses: on small tables -5, on large ones 0, and the two candidates close to each other.

## l1 read by its rules, 2026-12-24 16:47: the round limit did not make the win

18 of 18 cells, no errors. The 9 tables were fitted again with 10000 rounds and longer patience on both sides; the other 26 keep their rows.

| against the best of 20 CatBoost trials | limit 3000 | limit 10000 | 95% at 10000 |
|---|---|---|---|
| four settings, one chosen by validation | -4.45 | **-3.83**, 90% [-7.74, -0.68] | [-8.22, +0.76] |
| the recipe alone (`S_fn_cat`, read afterwards) | -2.23 | -1.82, 90% [-3.79, -0.09] | [-4.13, +0.55] |
| the one setting fixed beforehand (`S_fn_smooth_safe`) | -0.07 | -0.05, 90% [-2.54, +2.25] | [-3.03, +3.02] |

- **The claim of i2 survives by its rule**: below 0 with the 90% interval, and the mean lost 14% of its size, not half. At 95% it contains 0, before and after.
- The limit still binds in 26 of our 90 fits and 90 of the 360 CatBoost fits, about the same share, on fps_benchmark, video_transcoding, naval_propulsion_plant and sarcos. Which side more rounds would help is not known.
- For the final comparison this fixes the limit at 10000 rounds and patience 5 / rate for both sides.

## q1 and q2 read by their rules, 2026-12-24 17:43: the guard stays

80 of 80 cells, no errors, 40 tables, read once. Recomputed from the raw rows without the floor: same signs, same p values to the second digit.

| shipped settings, against the guard of today | mean | median | signed-rank p | better on | small tables | large tables |
|---|---|---|---|---|---|---|
| `min_data_per_group=10` | -5.63 | -0.14 | 0.073 | 52% | -13.96 | -0.82 |
| LightGBM's rule | -4.44 | 0.00 | 0.55 | 45% | -12.11 | -0.04 |

- **Neither passes** (p < 0.025 was asked). The mean is made by two tables, auction_verification (-82% without the floor) and kr_vs_kp (-46%); the development tables show -0.30.
  On most tables the guard does not matter. The worst with 10 rows is eucalyptus, +4.1%.
- **My explanation of the gap was half right.** The guard is what loses auction_verification and kr_vs_kp, the two tables that made the +18.8%. It is not a general weakness on small tables with categories; I guessed -5 for all of them.
- With constant leaves 10 rows give p = 0.024 and better on 60%. That was not the comparison that decides.
- LightGBM's rule is not better than the plain number (+1.26, better on 22%), so there is no reason to port it.
- Twice today a test and a few huge wins did not get along: the t interval (m1) and the signed-rank test (here) fail for opposite reasons. Changing the ruler a third time would be choosing the answer.
  What users get instead: the docs say what the guard does and that 10 is worth a try on small tables with categories.

## p1 read by its rules, 2026-12-24 21:26: level_cat_subsets stays on the branch

42 of 42 cells, no errors, the 21 tables with categories of the second set, splits 5 and 6, floor 1%, 95% t interval.

- Symmetric trees: -15.1 [-36.2, +12.9], median -0.06, better on 57%; without the three best tables -0.67. **Does not hold.**
- Oblivious trees: -2.72 [-6.00, +0.68], median +0.04, better on 38%; without the three best -0.12. **Does not hold.** With pairs as well: -3.47 [-7.94, +1.22].
- The gain is three tables: fps_benchmark, video_transcoding and auction_verification. There the port does what the prototype did.
- **Correction, 2026-12-24 21:27.** I first wrote that the -3.95 of i1 came from the same three tables. That was wrong, I had not looked. In i1 the prototype gained on 18 of 21 tables, median -1.01, signed-rank p = 0.0006, and -1.61 without its three best tables.
  The port has a median of about 0. The difference sits on small tables: credit_approval (-7.8 in the prototype, +1.3 in the port on oblivious trees), Marketing_Campaign (-4.1, +0.2), splice (-4.7, +0.1), kr_vs_kp (-4.1, -1.1). r1 asks why.
- With the default guard of 100 rows the option does great harm on small tables (auction_verification +465%, kr_vs_kp +112% on oblivious trees). If it ever ships, it needs its own guard.

**The pattern of today.** Pairs, oblivious growth, the guard of 10 rows and the category sets as ported all fail in the same way: a very large gain on 2 to 4 tables, and about nothing on the median table.
(Corrected later the same evening: I had written that these are always the same low-noise tables. For the pairs they are others: naval, polish and SDSS17 win, while fps, auction and video lose.)
None of these four moves the median table by more than 0.7% (pairs on leaf-wise trees -0.66, oblivious -0.59, the other two -0.14 or less in size). So single parts will not pass a rule that asks for the typical table, and the lead over CatBoost rests on the same few tables.
Next: stop shipping parts one by one. Read n1 and n2, freeze the recipe, and judge it as a whole in the final comparison.

## r1: why does the port gain less than the prototype? Written 2026-12-24 21:27 before launch

A diagnosis, not a test for adoption. i1 measured the prototype with lines on splits 3 and 4; p1 measured the port without lines on splits 5 and 6. `arms_r1.py`: the prototype on the tables and splits of p1, plain (S) and with lines (S_full_node), each with and without the sets.
`verdict_r1.py r1.jsonl p1.jsonl`. A gain is called broad if the median is -0.5% or lower and the signed-rank p is below 0.05.

- `S_cat` against `S` broad: the port differs from the prototype. Compare the two codes until the difference is found.
- Only `S_fn_cat` against `S_full_node` broad: the sets need the lines. Then the port waits for the lines.
- Neither broad: the gain of i1 on small tables was luck of the splits, and the size I gave for the sets is too large.
- My guess: the third, in part. Four of the five small tables have fewer than 3200 rows.

## Five `claude -p` runs on the points where I was stuck, 2026-12-24 22:14 to 22:45

Isolated, read-only, no view of each other: four Opus 5.6 (port of the category sets, harm of pairs, typical table, final comparison) and one Fable 5.2 (typical table, the same question). The 50 kept-back tables and n1 were not in the material. What I recomputed from the raw rows is marked [R].

**Errors in my own summary that they had to work around**
- "Bagging over folds" and "averaging two shapes" stood on the list of things that lost on real tables. **Both were measured on toy data only**, and the fold bag never used the validation rows for training. Averages of separately trained models have never been measured on a real table.
- fps, auction and video lose with pairs, they do not win.

**What holds**
- [R] *The whole lead over CatBoost on the 35 new tables comes from the category sets*: without them +0.17, with them -2.23. On the development tables the same sets do nothing: 13 tables change, mean -0.28, median +0.03, better on 6.
  Development and new tables together (72, the first with one split): recipe against 20 trials -1.62, 95% [-2.97, -0.26], median -0.74, better on 45. The -2.2 was read on the tables that made me add the sets, so -1 to -1.6 is the honest size.
- [R] So "the port loses the gain" has a simpler reading: the gain on small tables may never have been there. r1 decides. One real difference in the code: the prototype may put all eligible categories against the rare rest, the port may not (`limit = present.size - 1`).
- [R] *The final comparison would pass with a chance of about 0.65* (signed-rank, 50 tables, two splits) if the truth is what the new tables show, and with far less if it is -1.2. More tables help, more splits hardly.
- *A perfect choice among our own settings moves the median table by 0.3%.* Both advisers on the typical table say independently: no room left for one more switch on a single model with 60% of the rows. Room may be in averages, in the validation rows (a quarter of all labels, used for one integer), and in models trained across tables.
- [R] *Pairs: with or without, chosen by validation*: library, oblivious -0.77 -> -2.18 (p = 0.001), leaf-wise -1.01 -> -2.03. Validation sees the harm of the pairs. It costs two fits.
- The docstring of `Tree.left_categories` says that unseen categories go right, ADR 0016 says left. Checked on a small table: they go where missing values go, so the ADR is right. The docstring is corrected here and goes to main with the next documentation change.

**Not taken up**: a pretrained in-context model as a starting point (both name it as the largest reserve). The gain would belong to that model, not to a GBDT. A charge per splittable node for pair columns: waits for s1.

## s1: averages, all labelled rows, and the choice about pairs, with the same for CatBoost. Written 2026-12-24 22:50 before launch

`arms_s1.py`, 37 development tables, splits 7 and 8 (new). Every bag has four members and costs four fits. `turn` = member 0 is the plain model; the other three each hold out a third of the training rows to stop on and train on everything else, validation rows included, so each sees about as many rows as before.
`mix` = recipe, recipe without pairs, leaf-wise trees with linear leaves, recipe. `refit` = one model on training and validation rows with 1.2 times the rounds (1.2 is a guess, the same for both sides). CatBoost = its tuned defaults (`cat_td`), which are as good as its defaults on validation.
`verdict_s1.py s1.jsonl t1.jsonl`, floor 1%, one table one vote.

- **A step pays** if the signed-rank p is below 0.05, mean and median are below 0, and both splits are below 0.
- bag4 against base: do averages pay at all? mix4 and turn4 against bag4: does variety, or do the additional rows, pay beyond seeds at equal cost? race against bag2: is choosing about the pairs worth more than averaging the same number of fits?
- **It is a lead only if we gain more than CatBoost from the same step** (difference of the two gains, same test). Otherwise it raises the level of both, and may become a convenience of the library, but never a claim against a CatBoost that was not given the same.
- If neither mix4 nor turn4 beats bag4 and bag4 gives less than 0.3 in the median, the road of combining models is closed.
- My guesses (median): bag4 -0.5, mix -0.2 beyond that, turn -0.4 beyond that, refit -0.6, race 0.0 (mean -1), and CatBoost gains about the same.

## t1: soft labels. Written 2026-12-24 22:50 before launch

Idea of the Fable run, the only one that stays a single model under the old protocol. `arms_t1.py` on the 18 development tables (`splits_early.json`) with two classes or regression where the recipe stopped before round 400 in k1; splits 7 and 8.
Five models, each blind to a fifth of the training rows, predict that fifth. The student trains on half label, half prediction (`half`) or on the prediction alone (`full`). Validation labels stay as they are.

- **A share passes** if its signed-rank p is below 0.025 (two candidates), mean, median and both splits are below 0, and it beats `D_slow` in the mean: otherwise it is one more way to buy what half the rate gives.
- `D_teachers`, the mean of the five teachers, is read beside it: if it is better than the student, averaging does the work and the student only compresses it.
- My guess: half -0.2, not enough to pass.

## n1 and n2 read by their rules, 2026-12-24 22:55: half the rate enters the recipe, two-level columns do not

n1 74 of 74 cells, n2 70 of 70, no errors, read together once. `N_base` equals `S_fn_cat` of i1 in 70 of 70 cells. Recomputed from the raw rows without the floor: same signs.

| against the recipe | n1: 37 development tables, new splits | n2: 35 tables of the second set | verdict |
|---|---|---|---|
| half the rate, 6000 rounds (`slow`) | -0.48, 90% [-0.75, -0.20], better on 73% | -0.44 [-1.13, +0.20], better on 57% | **enters** |
| two-level columns as numbers (`two`) | -0.36 [-1.14, +0.49], 53% of 15 | -0.33 [-1.41, +0.60], 29% of 14 | out |
| both | -0.72 [-1.17, -0.29], 73% | -1.01 [-1.89, -0.20], 69% | not a candidate by the rule |
| the four corrections (`keep`) | +0.29 [-0.09, +0.67], 35% | -0.90 [-2.54, +0.15], 49% | out (worse on one table set) |

- `two` had -0.87 [-1.49, -0.29] in k1. On new splits of the same tables it is a third of that, and on the second set the median is above 0. A winner among ten ideas that did not repeat, as the rule of k1 feared.
- `slow` repeats for the third time and is the broadest effect of all switches: 46 of 72 tables, signed-rank p = 0.004 without the floor, median -0.2. It costs twice the rounds, and CatBoost can do the same. **It makes the model better, it is no edge.**
- `both` holds on both table sets although `two` alone does not. Read after the fact, not used.
- The corrections win 25% on one table (polish_companies_bankruptcy) and lose on most others.
- Against the best of 20 CatBoost trials (3000 rounds, so not a fair budget for `slow`), without the floor: recipe -2.62, with `slow` -3.33, medians -1.1 and -1.0. A comparison with equal rounds is part of the final one.

**The recipe is now `S_fn_cat` + lr 0.025, patience 200, 6000 rounds.** It stays open until r1 (category sets), s1 and t1 are read.

## r1 read by its rules, 2026-12-24 22:55: the port is fine, the broad gain is about half of what i1 showed

42 of 42 cells, no errors: the prototype on the tables and splits of p1.

- **Neither comparison is broad** (asked: median -0.5% or lower and p < 0.05): with lines -3.46, median -0.40, p = 0.049, better on 11 of 21; without lines -3.44, median 0.00, p = 0.09, better on 10. The port on the same splits: -2.72, median +0.04, better on 8.
  On the same splits prototype minus port is -0.31 in the mean and 0.00 in the median, so there is no reason to look for an error in the port or to change its limit rule.
  By the rule the broad gain of i1 does not repeat. All four splits together leave a small one (next point; signed-rank p = 0.003, half of it from the splits that showed the effect first), so 18 of 21 was partly luck, not all.
- What repeats on all four splits is the same three tables: fps_benchmark (-27 to -34), video_transcoding (-11 to -13), auction_verification (-7 to -14). Over the four splits, 21 tables: mean -5.55, median -0.64; without those three -1.23, better on 15 of 21.
- The sets stay in the recipe: large where categories matter, about nothing elsewhere, no table much worse (worst coil2000_insurance_policies +1.5).
- **For the claim against CatBoost** this means: the lead of -2.2 on the new tables rests on the sets, and the sets rest on three tables.

## t1 read by its rules, 2026-12-25 01:59: soft labels do not help

36 of 36 cells, no errors, 18 tables where the recipe stops early.

| against the recipe | mean, 95% | median | better on | worst |
|---|---|---|---|---|
| half label, half prediction | +0.29 [-1.08, +1.68] | -0.11 | 12 of 18 | sylvine +10.6 |
| prediction alone | +2.24 [-0.63, +5.19] | +0.29 | 7 of 18 | sylvine +25.6 |
| mean of the five teachers | -0.10 [-1.12, +0.93] | -0.08 | 13 of 18 | sylvine +5.7 |
| half the rate | -0.23 [-0.67, +0.22] | -0.06 | 13 of 18 | wilt +1.3 |

- **Neither share passes.** On sylvine and churn the student copies the errors of teachers that saw a fifth less data.
- *Rows matter there more than anything done to the target*: on sylvine and churn even the mean of five models with 80% of the rows is worse than one with all of them (+6, +2 without the floor). That speaks for using the validation rows (s1), not for more regularisation.
- *Many of these tables are at their floor*: on heloc, albert, default_credit, numerai28, delays_zurich and Allstate_Claims the half share, the teachers and half the rate all stay within 0.4%.
  The Fable run had proposed soft labels for exactly these tables. Whatever a single GBDT does to its variance, they do not move.

## s1 read by its rules, 2026-12-25 02:06: refitting on all rows is the largest broad gain so far, and CatBoost gains as much

74 of 74 cells, no errors, 37 development tables, splits 7 and 8. Recomputed from the raw rows without the floor: same signs.

| treatment | ours: mean, 95% | median | better on | CatBoost: mean | median | ours minus CatBoost's |
|---|---|---|---|---|---|---|
| mean of 4 models (`bag4`) | -0.68 [-0.99, -0.36] | -0.44 | 33 of 37 | -1.46 | -1.05 | **+0.79 [+0.28, +1.32]** |
| 4 models that take turns with the validation rows (`turn4`), against `bag4` | -1.61 [-2.20, -1.03] | -1.16 | 32 of 37 | -1.63 | -1.06 | +0.81 [+0.31, +1.32] (against one model) |
| one model refitted on training + validation rows (`refit`) | **-2.62 [-3.59, -1.63]** | -1.62 | 33 of 37 | -2.35 | -1.95 | -0.27 [-1.11, +0.57] |

- **By the rule there is no lead in any of them.** CatBoost gains more than we do from averaging and the same from the rows.
- **`refit` is the one to keep**: against `turn4` the difference is -0.46 without the floor, median +0.07, at two fits instead of four. The rows give the gain, not the averaging.
- `mix4` (four different settings) does not beat `bag4` by the rule (mean +0.14, visualizing_soil +16.4). `mixturn4` neither beats `turn4`.
- Choosing with the validation rows whether to use the pair columns (`race`) does not carry over from the library to the prototype: -0.15 [-0.37, +0.06], better on 8 of 37. Leaving the pairs out costs +1.82 [+0.67, +2.98]. The pairs stay, always on.
- Level on these tables, which the recipe was built on, against one CatBoost setting with the same treatment: -3.99 as they are, -3.23 `bag4`, -3.21 `turn4`, -4.26 [-6.26, -2.21] `refit`. Not a result for tables we have not used.
- What follows: `refit` belongs in the recipe and in the final comparison, **for both sides**. It has to be confirmed on the second table set together with half the rate.

## u1: the refit and half the rate meet the second table set, for both sides. Rules, 2026-12-25 02:08, before launch

35 tables of `dev2.json`, splits 3 and 4 (the cells of i1/i2, so that the best of 20 CatBoost trials is known without fitting them again; `chosen_catboost.json`).
No refit has been fitted on these tables. The recipe was not built on them, but `slow` was confirmed here (n2) and the category sets were seen to work here (i1): they are *second*, not untouched.

- Arms: recipe `E_base`, `E_refit`, `E_slow`, `E_slow_refit`; CatBoost's best trial `C_tuned` with the same three treatments (half its own rate, 6000 rounds, patience 200); the library with its defaults `L_shipped`, `L_shipped_refit`.
- `refit` trains one model on training + validation rows for 1.2 times the rounds the plain model stopped at, as in s1. 1.2 is not tuned.
- **Refit enters the recipe** if `E_slow_refit` against `E_slow` has signed-rank p < 0.05, mean and median < 0 and both splits < 0.
- **The comparison that counts**: `E_slow_refit` against `C_tuned_slow_refit`. A win = the same four conditions. Everything else is read as description.
  Ours is one setting against the best of 20, with equal rounds and equal rows. A win here is still not the final one (50 tables kept back).
- **Refit goes to the library** as an option of its own (small pull request, off by default) if `L_shipped_refit` against `L_shipped` meets the four conditions.
- Checks: `C_tuned` must repeat i1/i2 and `E_base` must repeat `S_fn_cat` of i1, cell by cell; no refit may keep less than 95% of its rounds.

## Third round of `claude -p`: how to win large on more tables. Checked claims, and v1/v2, written 2026-12-25 02:28 before launch

Four independent readers (three Opus 5.6, one Fable 5.2), read-only, on the state after s1. [R] = recomputed here from the raw rows.

- [R] **Pair columns do great harm on two tables**: on top of the category sets, in the library, fps_benchmark +69 / +55% and auction_verification +50 / +38%, and the library without pairs beats the prototype's recipe there by 29 / 31% and 36 / 27%.
  Over the 21 categorical tables of p1 pairs cost +3.2 in the mean, 0.0 in the median. Choosing by validation loss instead of always: -4.1, better on 7, worse on 2. s1 could not see this, the development tables hold no such table.
- [R] Two-level columns as numbers fail in the mean but repeat on named tables, on every split seen: covertype (-2 to -6), SGEMM_GPU (-5 to -6), fps_benchmark (-7, -17), kr_vs_kp (-6, -10), NATICUSdroid (-2, -4). Against: PhishingWebsites (+1.9, +1.4).
- [R] Lines earn in regression only: 14 new regression tables -5.1 (median -1.1), 21 classification tables +0.3. In e1 the simple lines before each tree (`S_line`) give -3.0 of the -3.6 on 12 regression tables; visualizing_soil is the exception (+18 against -12).
- [R] Leaf-wise trees with linear leaves beat the recipe by 41 / 48% on naval_propulsion_plant and by 4 / 3% on sarcos.
- Read in the code: a line inside a node is extended beyond the range of the node without limit (`line_x`). On a made-up table a row outside the range got 28.7 where the largest target is 5; with the new `line_clip` 3.3.
  Found while testing that: the ridge of such a line is in units of the whole column, so it is shrunk most where the node is narrow (`line_scale` counts it in rows).
- The refit was checked for leaks: none found. The round that is stretched is the *best* one, not the one at which training stopped. Whether rows or rounds give the gain is open (no refit with 1.0 was run).
- All four say again that nothing in the files shows a treatment from which we gain more than CatBoost, except the structures named here.

**v1**: 35 tables of `dev2.json`, splits 7 and 8. **v2**: 37 development tables, splits 9 and 10. 17 arms (`arms_v1.py`), 144 cells, read once, together.
fps_benchmark, auction_verification, video_transcoding, naval_propulsion_plant and kr_vs_kp gave the ideas, so a pass here is a reason for a confirmation, not a result.

- *Pairs that do not hurt*: none; charged for their number of cuts (`gain_charge`, lost in k1, where no table of this kind was present); the best pair split must beat the best plain split on the rows this tree did not sample, level by level (`ob_honest=1`) or by a running sum (2).
- *Lines*: also in the leaves of a symmetric tree (`leaf_line`), flat outside the node and with the ridge in rows (`line_clip`, `line_scale`); only simple lines before the tree; none inside nodes.
- *Questions about several columns*: two-level columns as numbers, the same without pairs, the same with sums of up to six columns.
- *Names*: numeric columns with 4 to 250 values enter a second time as categories. *Log link*: the model on log(y) for a positive target, for us and for CatBoost.

Rules. An arm passes if (a) signed-rank p < 0.05, mean < 0, median < 0 and every split < 0 over the tables it changes, or (b) its named tables improve on both splits by the size asked and the mean is < 0 and the median < +0.1:
fps_benchmark and auction_verification by 15% (all four pair arms); naval_propulsion_plant and sarcos by 3% (`V_leaf`); two of video_transcoding, auction_verification, SGEMM_GPU by 3% (`V_names`); two of video_transcoding, auction_verification, fps_benchmark by 10% (`V_log`); four of the five tables above by 2% (`V_two`).
`V_nopair` cannot pass alone (pairs carry other tables): it is the control that says how much there is to save. A pair arm must also stay within 3% of the base on naval_propulsion_plant, polish_companies_bankruptcy and SDSS17.
The log link counts as ours only as far as CatBoost gains less from it. If `V_nonode` is not worse than the base (mean below +0.3, 95% interval below +1), lines inside nodes are not ported to the library. If `V_two_sums` beats `V_two` by 2% on both splits of three of six tables, counting columns (m of n) are built; otherwise not.

## u1 read by its rules, 2026-12-25 04:54: refit passes everywhere, and the recipe beats the tuned CatBoost on equal terms

70 of 70 cells, no errors. Both checks hold: `C_tuned` repeats i1/i2 and `E_base` repeats `S_fn_cat` in 70 of 70 cells. No refit lost rounds.

| comparison (35 tables, splits 3 and 4) | mean, 95% | median | p | better on | verdict |
|---|---|---|---|---|---|
| recipe with half the rate: refit against not | **-5.41 [-8.15, -2.59]** | -2.86 | < 0.0001 | 31 | **enters the recipe** |
| **ours against the best of 20 CatBoost trials, both with half the rate and refit** | **-3.03 [-5.98, +0.00]** | -0.96 | 0.011 | 22 | **a win by the rule** |
| library with its defaults: refit against not | **-5.28 [-8.13, -2.34]** | -1.97 | < 0.0001 | 30 | **goes to the library** |
| CatBoost's best trial: refit against not | -4.43 [-6.58, -2.24] | -2.20 | < 0.0001 | 29 | |
| library with refit against CatBoost with refit | +9.63 [-1.14, +21.58] | +2.12 | 0.0007 | 7 | the gap of the library stays |

- *What the win is worth*: one setting of ours against the best of 20, equal rows and rounds. The 95% interval ends at 0.00, 13 of 35 tables go the other way, and these tables had a part in two choices (category sets, half the rate). Without the floor -3.2; without the three best and three worst tables -2.1.
  Regression -7.2, two classes -2.6, several classes +5.4 (wall_robot_navigation alone: +62% of a loss close to zero). The final comparison on the 50 tables kept back is still the one that decides.
- *Refit is no edge*: ours minus CatBoost's gain is -0.8 [-2.3, +0.7], median 0.0.
- The recipe is now `S_fn_cat` + half the rate + refit. v1 and v2 (pairs that do not hurt, lines in leaves, log link, names) are the open part.

## v1 and v2 read together by their rules, 2026-12-25 08:00: one pass, no gain over CatBoost from it; the recipe is at the end of this line

70 and 74 cells, no errors. Against `V_base`, 1% floor, one table one vote. Only `V_log` meets its rule; everything else fails.

| arm | mean, 95% | median | better on | verdict |
|---|---|---|---|---|
| `V_nopair` | +1.8 [+0.3, +3.4] | +0.39 | 19 of 72 | control: pairs carry the recipe |
| `V_charge` | +1.2 [+0.3, +2.1] | -0.04 | 38 | fails |
| `V_honest` (per level) | +0.05 [-0.6, +0.6] | 0.00 | 32 | fails |
| `V_run` (running sum) | -0.2 [-1.2, +0.8] | +0.12 | 23 | fails |
| `V_leaf` | -0.1 [-0.5, +0.3] | 0.00 | 33 | fails (naval -2 / -3, sarcos 0) |
| `V_clip` | 0.0 [-0.3, +0.4] | -0.04 | 39 | no effect |
| `V_line` / `V_nonode` | +0.6 / +0.5 [0.0, +1.1] | +0.13 / +0.05 | 25 / 24 | **lines inside nodes stay** (soil +16, fps) |
| `V_two` | -0.4 [-1.0, +0.2] | -0.25 | 20 of 30 | fails (2 of 5 named, 4 asked) |
| `V_two_sums` against `V_two` | | | 2 of 6 tables | counting columns are not built |
| `V_names` | +3.5 [+1.1, +5.9] | +1.19 | 12 of 48 | fails, harmful (sylvine +39) |
| `V_log` | -4.5 [-10.7, +2.1] | -0.26 | 9 of 16 | passes by its named tables: video -28 / -23, fps -17 / -19 |

- **My premise about pairs was wrong for the recipe.** The harm of pair columns on fps_benchmark was measured in the *library* (+69 / +55%); in the prototype leaving them out changes fps by -1 / -2%. Only auction_verification is hurt in both (-16 / -39%). Checking the pair split on unsampled rows recovers half to all of that one table and nothing else.
- **The log link is no edge.** Chosen by validation loss on the 16 tables with a positive target: ours -5.4 [-11.2, +0.7], CatBoost -6.3 [-15.4, +3.8], difference +0.9. auction_verification swings between +60 and -69 with the split. Worth a line in the documentation, not a feature.
- Choosing any of these parts by validation loss gains at most 0.7% besides the log link.
- Side reading, not a test of the goal: the recipe against one CatBoost setting (`C_td`, no search) -5.1 [-7.1, -3.2], better on 62 of 72; new tables -5.7, development tables -4.7. The harder comparison is the one in u1 (best of 20, both refitted): -3.0.

After b1 to v2, additions to the recipe stop paying: the last arm that passed on accuracy and is not shared with CatBoost was the category sets. **The recipe is frozen here**: `S_fn_cat` + half the rate + refit. Next: the port to the library and the final comparison on the tables kept back.

## The final comparison, written 2026-12-25 08:05 before launch (condition agreed with the user on 2026-12-25: one setting of ours against the best of 20 CatBoost settings)

**Question**: does the frozen recipe, one setting for every table, have a lower test loss than CatBoost tuned by 20 trials, on tables that no choice of ours has touched?

- *Tables*: the 50 kept back since 2026-12-22 (`role = holdout`). No arm of ours was ever run on them. h1 ran the rivals there, once, and only set the bar. Two splits (0 and 1), 60/20/20, at most 10000 training rows.
- *Ours* (`E_slow_refit`): `S_fn_cat` with rate 0.025, then a refit on training and validation rows for 1.2 times the best round.
- *CatBoost* (`C_half_refit`): the best of 20 settings on validation, then the same two treatments: half its rate, and the same refit. Trial 0 is the default, trial 1 the published tuned default, 18 are drawn from the published space,
  now with its own lower limit of the rate (0.005 instead of 0.02). The draws differ by table and split, so that one lucky or unlucky list cannot decide.
- *Rounds*: at most 10000 in the search, 20000 at half the rate, patience 5 / rate, for both sides.
- *Loss*: test loss plus 1% of the loss of a guess, taken from the labels (standard deviation of the target; log of the number of classes). One table is one vote: log ratio averaged over the two splits.
- **Rule**: the recipe wins if the two-sided signed-rank test over the 50 tables gives p < 0.05, and mean, median and both splits are below zero. Otherwise the sentence is "no difference was shown", not "they are equal".
  If a cell fails, it is repaired and rerun before anything is read; the script refuses to read an incomplete run. It is read once. No second try with other splits, settings or tables.
- *Chance*: with the difference seen on the 35 tables of u1 (mean -3.0, median -1.0) a pass is likely but far from certain; the reviewers put it at 0.6 for -2.2 and below 0.3 for -1.2. A failure is a possible and acceptable end.
- *What a win supports*: "typically lower loss than a tuned CatBoost on tables of up to 10000 training rows". Not "clearly better everywhere", and nothing about the released library.
- *Described, not judged*: both sides without the treatments; our single model against the average of CatBoost's five best trials; by task, size and categories; the plain recipe against the best of 20 LightGBM and XGBoost settings of h1 (split 0).

`arms_final.py`, `verdict_final.py`; two kernels of 25 tables each.

### The library's pairs are not broken (2026-12-25 08:08; from finished runs, nothing new was fitted)

Earlier this file said that pair columns ruin fps_benchmark "in the library only" (+69 / +55%) because the prototype lost only 1-2% there. That compared unlike things: the prototype's arm also had lines. Like with like, on the 21 tables and the two splits that p1 and r1 share:

- `rl_obl_pairs` against the prototype's `S` (pairs, no lines, no category sets): mean +0.11% [-0.67, +0.91]. With category sets in both (`rl_obl_pairs_sets` against `S_cat`): -0.08% [-1.13, +0.98]. **The two implementations agree.**
- Pairs themselves do the harm on two low-noise tables (fps_benchmark, auction_verification), in both implementations. Lines hide it on fps: with lines the prototype ends at the same place with and without pairs, and worse than the library's plain oblivious trees with category sets (0.23-0.26 against 0.35-0.37).

Where the released version loses to tuned CatBoost, step by step (35 tables, splits 3 and 4, 3000 rounds, no refit on either side; descriptive):

| model | mean | median | better on |
|---|---|---|---|
| released defaults | +12.4 | +2.5 | 6 |
| oblivious trees | +3.5 | +1.0 | 10 |
| oblivious trees and pairs | +3.0 | -0.25 | 19 |
| the recipe of the prototype (adds lines and category sets) | -2.6 | -1.1 | 21 |

So the library lacks one part: the lines. Category sets, pairs and oblivious trees are on the research branch.

### w1 and w2: the library with all parts, written 2026-12-25 08:15 before launch

The library now has the missing part: `linear_steps` (ADR 0017), the simplest version of the lines (single columns, before each tree; no lines inside nodes or on pairs). On made-up data it does what the prototype does (regression 0.353 against 0.346-0.349, two classes 0.463 against 0.464, same number of rounds). A first version tied the step to the learning rate and lost most of the gain; the prototype's step is a flat 0.1.

w1: the second table set (35), splits 9 and 10. w2: the development tables (37), splits 11 and 12. Eight arms, 3000 rounds, rate 0.05, no refit. `python3 verdict_w1.py w1.jsonl w2.jsonl`, read once, after both.

- **Question**: `N_full` (oblivious trees, pairs, category sets with 10 rows per category, lines) against `N_shipped` (the released defaults), 72 tables. It pays if the signed-rank test gives p < 0.05 and mean, median and both splits are below zero. Then the bundle goes to main as an opt-in setting with a documented recipe; defaults do not change.
- **Parts**: each is left out once. A part belongs to the bundle if leaving it out is worse on average and on both splits (lines: tables without multiclass; category sets: tables with categories). This is a choice, not a test, and is reported as such.
- **Port**: `N_full` equals the prototype (`P_line`) if the mean difference is within 1% and the 95% interval within 2%. Otherwise the difference is looked for before anything goes to main.
- **Rebuilt 2026-12-25 08:36, still before launch**, with library commit 22fae99. An independent review of `linear_steps` found four defects, all reproduced and fixed: the straightness test counted bins instead of rows and let steps on skewed count columns pass as lines (error 0.15 instead of 0.035 on made-up data); the estimate of luck was wrong for uneven weights; refused lines used up the budget; the quantile loss made no sense with lines (now refused). The prototype has the first and the third too, so `N_full` may now differ from `P_line` for a good reason; tables where they differ are looked at with that in mind.
- Every part was chosen on these tables in the prototype, so the size of the gain is optimistic. The unbiased number for the prototype is the final comparison; the library has none yet.

### x1 and x2: the level of linear leaves under the log loss, written 2026-12-25 10:53 before launch

A review of the survival estimator found that a linear leaf does not shrink its level: it is -G/H, while a constant leaf has -G/(H + l2). For the squared error H is the number of rows, so nothing is lost. For the log loss H is n p(1-p). A leaf of 40 rows at p = 0.999 with one row of the other class moves by -24 in log odds, a constant leaf by -0.9; at p = 0.9999 by -249 against -1.0 (before the learning rate). The released default has linear leaves, so this can hurt wherever classes are nearly certain.

x1: the 24 classification tables of the development set, splits 13 and 14. x2: the 21 of the second set, splits 11 and 12. Five arms, released defaults otherwise, 3000 rounds, rate 0.05. `python3 verdict_x1.py x1.jsonl x2.jsonl`, read once, after both.

- **Question**: `shipped_level` against `shipped` on tables with a numeric column. It pays if the signed-rank test gives p < 0.05 and mean, median and both splits are below zero. Then a change of the default for the log loss is proposed with this report; the user decides.
- `adaptive` (a gate chooses between linear and constant leaves) and its version with a shrunken level, and `constant`, are descriptive. In `adaptive_level` single surprising rows also no longer set the margin of the gate.
- The switch is `EmbeddedLinearLeafModel.small_hessians`, off in the library except for censored times.

### A second reading of the final comparison, written 2026-12-25 13:43 while it runs; no score has been collected or looked at

An independent expert split the older results by how well the rival itself does. The lead of the recipe sits in *quiet* regression tables, those that tuned CatBoost predicts with less than 0.2 of the loss of a guess. Recomputed here on u1 (35 tables, `E_slow_refit` against `C_tuned_slow_refit`):

| u1 tables | n | mean | median | better on |
|---|---|---|---|---|
| quiet regression | 6 | -10.1 [-20.5, -2.3] | -4.7 | 5 |
| all others | 29 | -1.5 [-3.8, +0.7] | -0.7 | 17 |

- **The rule above decides and does not change.** The second reading is printed by `verdict_final.py` next to it and can neither turn a failure into a win nor the other way round.
- *Holds* if at least 8 of the 50 tables are quiet, their median is at most -3%, their mean and both splits are below zero, and at least 75% of them are better. The rival's loss draws the line, not ours.
- The line at 0.2 was drawn after seeing u1, so u1 is no evidence for it. The 50 tables are.
- With 8 or 9 such tables and differences from -28 to +13 this is a weak test. If it holds, the next goal is "clearly better on measurements, simulations and performance data", to be tested on fresh tables of that kind.

### Two shapes, one race: closed without a new fit (2026-12-25 13:43)

The same expert proposed to grow the recipe and `L_full_node` (leaf-wise) side by side and to switch only if validation is better by 2%. Replayed from finished runs:

- i1 -2.0 (p 0.03), e1 -0.5 (p 0.02), and for a related pair f2 -1.0 (p 0.004) looked good. These were seen first.
- The confirmation is v1 and v2, where both shapes ran with the final parts on 72 tables; margin fixed at 2% beforehand: **-0.69 [-2.1, +0.2], median 0, p 0.14**, better on 9 tables, worse on 3 (splice +10.4, vehicle +4.7). naval_propulsion_plant alone gives -33 on its own table; quiet regression -4.4 with one table better out of 9.
- The expert's own kill rule (mean of the low-loss tables not below -3%) is met by one table only, so this is a remark about naval_propulsion_plant, not a part. Closed.

### o1 and o2: a column with two categories, written 2026-12-25 13:53 before launch

The library asks for 100 rows in every category of a node. A True/False column that is True in 90 of 400 rows is therefore never used, in any node, without a warning (effect found below 0.2 where 1.0 was put in; checked in `test_cat_rule.py`).
pandas bool columns count as categories, so this meets ordinary users. An independent statistician derived what the guard is good for: under no effect the best split of m equal categories sorted by gradient gains about 0.64 m times the noise of one row group,
so the guard limits **m**; with m = 2 there is nothing to sort, and the luck is that of a number with one cut (1.0 against 1.0; m = 3: 1.8 against 1.55).
Checked against q1/q2: house_sales has 10,000 rows and still loses 3.5 to 4.1% to 10 rows per category; connect_4 (three categories everywhere) gains 2.3 to 3.1% from the guard.

Released settings and three rules, NumPy scan (`cat_rule.few_levels`): `two_column` (columns with two categories need only `min_samples_leaf`), `two_node` (nodes in which two categories are left), `two_rest` (as `two_node`, and with more categories also "all that pass against all that do not").
o1: the 19 development tables with categories, splits 15 to 17. o2: the 21 of the second set, splits 13 to 15. `python3 verdict_o1.py o1.jsonl o2.jsonl`, read once, after both.

- **This is a repair, so the question is harm, not gain.** On the tables whose predictions change: (1) mean log ratio, each table cut at 5%, has a one-sided 95% upper bound of at most +0.5%; (2) the mean over tables with 8000 rows or more is at most +0.5%;
  (3) no table is worse on all three splits and by more than 2% on average.
- `two_column` is the smallest change and the first choice. `two_node` replaces it if it is harmless and lower in the mean. `two_rest` is something new, not a repair: it also has to beat `two_node` with p < 0.05.
- `two_missing` (added 13:54, before launch): as `two_node`, and missing values count as one of the two. In the released version a column that says "yes" or nothing is never used, whatever the number of rows (1200 rows, effect 1.0, found 0.0).
  It joins the repair if it is harmless and not worse than `two_node` in the mean of the tables where they differ. Few of these tables have missing categories, so it will mostly say "no difference".
- A pass is a proposal to change the default, with this report; the user decides. If only connect_4 speaks against `two_node`, that is what `two_column` is for: no further run.
- My guess: `two_column` -2% in the mean, carried by kr_vs_kp and house_sales, 0 in the median; `two_node` a little worse because of connect_4; `two_rest` no better.

### z1: can one switch of LightGBM do what the recipe does? Written 2026-12-25 14:03 before launch

LightGBM can fit a line in every leaf (`linear_tree`). It was never among the rivals. On a made-up table with one linear column it cut LightGBM's error by a third to a half, and the lead of the recipe sits where lines matter.

The 70 cells of u1 (35 tables of the second set, splits 3 and 4), where `E_slow_refit` and `C_tuned_slow_refit` exist. New: `G_lin` (20 settings of LightGBM, all with `linear_tree`, `linear_lambda` searched) and `G_plain` (20 without),
each also refitted, and at half its rate and refitted. Limits as in the final comparison (10000 rounds, patience 5 / rate, rates from 0.005). `L_shipped` is repeated to show that the cells are the same. `python3 verdict_z1.py z1.jsonl u1.jsonl`, once.

- **What counts**: `E_slow_refit` against `G_lin_half_refit` on the 6 quiet regression tables (CatBoost's loss below 0.2 of a guess). If its mean or its median is above -2%, one switch does what the recipe does there, and that lead may not be claimed against "other GBDTs", only against CatBoost.
- On all 35 tables the recipe should be ahead in the mean, the median and both splits; otherwise LightGBM with lines joins CatBoost as the opponent to beat, also in the next comparison on fresh tables.
- A table on which the recipe is behind by more than 5% on both splits is looked at by hand: what does a full line in a leaf do there that ours does not?
- These cells helped to choose parts of the recipe, so a win here is no evidence of a lead. A defeat is evidence of a gap.
- The final comparison is not touched: its rival was agreed before launch.
- My guess: 0.6 that the recipe stays ahead by 2% or more on the quiet tables, 0.9 on all.

### Runs now stop by themselves before Kaggle ends the session (2026-12-25 17:03)

The two runs of the final comparison were given 28000 s for starting cells; cells already running then go on to the end. One cell there fits 20 CatBoost settings with up to 10000 rounds and again at half the rate, so the last ones can last hours, and a session that reaches 12 hours is ended, possibly without its records. The running kernels cannot be changed (s0 reaches 12 hours at 20:06, s1 at 21:30). `bench.run` now gives up the cells still running after 11.5 hours (`stop_sec`), keeps the finished ones and leaves the rest to the next run.

If a run of the final comparison is lost, the same cells are run again in smaller parts: same arms, tables, splits and rule. No score has been collected or looked at, so this is a repair in the sense of the rule, not a second try.

### RESULT of the final comparison, read once at 2026-12-25 17:26: no difference was shown

Both runs complete: 50 tables, splits 0 and 1, 8 arms, no failed fit. `verdict_final.py` unchanged since 13:44, before any score was seen. Records: `results_final_s0.jsonl`, `results_final_s1.jsonl`.

- **The frozen recipe, one setting, against the best of 20 CatBoost settings: mean -0.92% [-2.04, +0.21], median -0.38, signed-rank p 0.057, better on 31 of 50, splits -0.65 and -1.19.** The rule asked for p < 0.05, so the sentence is "no difference was shown". This does not say that the two are equal, and p 0.057 is not "almost a win".
- The difference is a third of what the 35 tables of u1 showed (-3.0): those tables had helped to choose parts, and the average there rested on a few of them.
- **Second reading (regression that CatBoost predicts well): does not hold.** Only 5 such tables (8 were asked for), mean -2.19, median -2.21, better on 4. The claim is dropped.
- Without the 1% floor the mean is +3.5: on tables where both are close to perfect the recipe is worse in relative terms.
- Lost by more than 5%: Amazon_employee +12.3, car +10.0, house_16H_reg +5.6. Won by more than 5%: space_ga, road_safety, house_prices, Brazilian_houses, pol_cls.
- By group (described, not tested): no categories -1.56 (27 tables), some categories -0.17 (23); regression -1.48, two classes -0.99, several classes +1.07 (7).
- Refit pays on both sides again (-3.3 and -2.4). The best of 20 against the average of CatBoost's best five: no difference.
- Plain recipe against the best of 20, split 0, 3000 rounds: LightGBM -3.4 (median -1.3, 36 of 50), XGBoost -4.7 (median -1.7, 36 of 50), CatBoost -0.4.

**What may be said**: with one fixed setting the prototype does about as well as CatBoost tuned by 20 trials. **What may not be said**: that it beats CatBoost. These 50 tables are now open; a later claim needs new ones.

### After the verdict: where the lead is missing (2026-12-25 17:29; exploration, hypotheses only)

`explore_final.py`, `explore_cats.py`. One setting of ours against the best of 20 CatBoost settings, the 50 tables and the 35 of u1 together:

| share of categorical columns | tables | mean | median | better on |
|---|---|---|---|---|
| none | 41 | -2.3 | -1.4 | 30 |
| up to half | 19 | -2.9 | -2.4 | 13 |
| more than half | 17 | -0.6 | +0.3 | 7 |
| all | 8 | +1.0 | +0.5 | 3 |

- **The development tables could not show this: only 4 of the 37 have more than half categorical columns.** The parts for categories (target statistics, crosses, level means, names) were rejected on them. On those 4, the category parts alone (`S_fn_cats`) read about -0.3. (Corrected 2026-12-25 17:49: this line said -2.5, but `S_fn_all_cats` also holds curves, kept pairs, a kernel ridge and slope cuts.)
- One setting against one setting (split 0, 3000 rounds): CatBoost's defaults -4.0 (median -1.5, 36 of 50), LightGBM's -5.6 (48 of 50), XGBoost's -7.1 (47 of 50).
- With the 50 tables open there are 29 open tables of this kind for development (corrected 2026-12-25 17:49: not 32; three of those were never run and stay closed). The next claim needs new tables.
- **CatBoost did meet its round limit** (corrected 2026-12-25 17:49; `arms_final.py` said that no limit binds): 9 cells of `C_half` ended at 20000 rounds and 8 cells of `C_best` at 10000, on 8 tables (car, sulfur, elevators, pol_reg, space_ga, Bike_Sharing_Demand, Brazilian_houses, MiamiHousing2016). Without those tables the mean is -0.74, the median -0.20, p 0.135. The verdict was a little kind to us and stays the same: no difference shown.

## Fourth round of `claude -p` (consult-1225c), and y1. Written 2026-12-25 17:49 before launch

Four independent answers (categories, several classes, an audit of the final comparison, a reformulation). What I checked myself:

- **Columns with more than 250 levels were never categories in the prototype.** `lab.cpp` cuts their codes like a number. The switch that keeps their frequent levels (`cat_many`) is not in the recipe, and only two development tables could test it. 10 open tables have such columns, among them Amazon_employee (6 of 9 columns, our largest loss).
- **Ordered target statistics had no fair trial.** The K-fold version was rejected on the 37 tables, of which 4 are of the kind that needs it.
- **Several classes: the loss on car is not overconfidence but the reverse.** The leaf value is -G/(H + 1). As the model grows sure, H falls and the 1 weighs more and more, so nearly solved tables learn ever more slowly.
- Not supported: "one tree per class is why we lose with several classes". Without car and wall_robot_navigation the lead there is -1.6.

New parts, off by default (default fits are bit-identical to the previous commit):

- `ts=1`: for every categorical column of 3 or more levels, the mean target of the rows with the same level that come earlier in a random order. Validation and test rows use all training rows. 4 orders; tree t sees order t mod 4. The weight of the prior and the columns that enter are chosen by the squared error on the training rows, which is honest because no row sees its own label. These columns take part in splits only, not in pairs or lines.
- `ts=2`: also up to 10 crosses of two or three columns. A cross starts from what its parts say, alone or added up, and enters only if it beats that by more than luck.
- `l2_rows=1` (classes only): the ridge and the smoothing of level sets shrink with the mean second derivative, by at most 64 times.

**y1**: the 51 open tables with a categorical column of 3 or more levels, plus 4 nearly solved ones for the ridge; splits 18, 19 and 20, which nothing has used; plain rate; 165 cells. 23 tables have more than half categorical columns ("heavy"). `open_cat_*.json` were chosen from the columns alone. CatBoost's arms (its defaults, not tuned) only explain.

Two reviewers who saw neither each other nor my reasons read the code and the plan (consult-1225d). No path from a label to its own features was found. Fixed before launch: the limit on columns cut by position instead of strength; two-level columns could not enter crosses; the ridge was restored before the leaves were done; all statistics of passing pairs were kept in memory. In the plan: `ts` was judged against the recipe although it includes `cat_many` (a useless `ts` would have passed in about 1 of 10 cases); two splits were too few; the harm rule failed harmless parts in 1 of 5 cases.

Rules, written 2026-12-25 18:00 before launch (`verdict_y1.py`, tried on made-up numbers; read once, when all 165 cells are there; every loss includes 1% of the loss of guessing):

1. `cat_many`, tables with more than 250 levels in a column: at least 6 changed, mean and median < 0, p < 0.1, mean < 0 on 2 of 3 splits. It corrects an oversight, hence the mild p. A useless part would pass in at most 5% of cases.
2. `ts=1` and `ts=2`, each against `cat_many`: on heavy tables mean < 0, median <= -0.3%, signed-rank p < 0.025, mean < 0 on 2 of 3 splits and without Amazon_employee; and mean < 0 against the recipe. Harm on the other tables fails it: mean above +1%, or above +0.3% with p < 0.1.
3. If both pass, `ts=2` is taken only if it beats `ts=1` on heavy tables in mean and is not worse in median.
4. If a statistic is taken, `cat_many` stays only if `ts=1` with it is no worse than without it on the tables with more than 250 levels; otherwise rule 1 decides.
5. The ridge, three versions (`l2_rows=1`; with leaf values capped at 4; worth four rows whatever the share of a class, capped): on tables with classes mean < 0, median <= 0, p < 0.0167, mean < 0 on 2 of 3 splits, no table worse by 2% on every split. The best mean of those that pass is taken.
6. **Words.** "The hole is closed" needs a mean of -2% or less against the recipe on heavy tables. A statistic that fails while its 95% interval still holds -1.5% is "undecided", not useless; then splits 21, 22 and 23 are run once and read alone by rule 2.
7. What passes enters the recipe. The recipe is then a new one, and the final comparison says nothing about it.

**The gap, said plainly**: if the lead on heavy tables became as large as elsewhere, the mean over the 50 tables would move from -0.9% to about -1.5%. That is not "clearly better than CatBoost" (I put that at -3% in the mean and 70% of the tables). This part closes a weakness; it does not reach the target alone.

A look at the records before launch: on car, CatBoost's winning trials used l2 of 3.8 and 0.5, two or more leaf iterations and 6,000 to 10,000 rounds. That does not support "a smaller ridge is what car needs"; the ridge arms are a cheap test, not a favourite.

### z1 read by its rules, once, 2026-12-26 08:30: LightGBM's lines do not do what the recipe does

70 of 70 cells (58 in the first run, 12 in its continuation), no failed fit; the library repeats its u1 result in 70 of 70. Records: `results_z1.jsonl`. Recipe (one setting) against the best of 20 LightGBM settings, both with half the rate and refit:

| tables | with a line in every leaf | without |
|---|---|---|
| all 35 | -4.5 [-10.5, +1.8], median -0.7, p 0.14, better on 20 | -4.6 [-8.5, -0.4], median -1.0, p 0.017, better on 23 |
| quiet regression (6) | -16.8 [-42.9, +21.2], median -8.8, better on 4 | -18.7 [-30.2, -5.3], median -14.0, better on 6 |

- **The rule**: mean and median on the quiet tables are both below -2%, so the switch does not do what the recipe does there. On all tables the recipe is ahead in the mean, the median and both splits, so LightGBM with lines does not join CatBoost as the opponent to beat.
- **What this is not**: evidence of a lead. These cells helped to choose the recipe, and against the lines the interval holds zero.
- The switch is erratic: on naval_propulsion_plant it cuts LightGBM's loss by 45%, on video_transcoding it doubles it. On average it adds nothing (-0.0).
- **Behind by more than 5% on both splits: sarcos and wall_robot_navigation.** To be looked at by hand, as written before launch. wall_robot_navigation is also the table with the largest loss to CatBoost in u1.
- 7 to 18 fits per arm of LightGBM ended at the round limit, so its losses are a little too high.

### The unsent runs were built again after a reboot (2026-12-26 08:31, before any of them was sent)

The machine restarted on 2026-12-26 and the temporary folder with the launcher and all unsent kernels was lost. No result was: they are in the ledger's folder. Launcher, kernels and results now live in a folder that survives a restart (`notes/lane/` of the main checkout, not in git).

- y1b, w1, w2, o1, o2, x1 and x2 were packed again with the same arms, tables, splits and budgets, from commit 7111d6f. As a check, y1a and sv1 were packed again too: both have the hash that was sent.
- **w1 and w2 now hold the library of 7111d6f instead of 22fae99**: main with #79 to #85 and the fixes of the joint review. Arms and rule are unchanged. This is the version that would go to main.
- sv2 was packed from c09c3aa, the commit of sv1, because the prototypes have changed since.
- a2 and f1, planned on 2026-12-23, stay unsent: their kernels are lost and later runs have answered or replaced their questions.

### y1 read by its rules, once, 2026-12-26 09:15: nothing passes; statistics of the target are not what the recipe lacks

165 of 165 cells, no failed fit. Full output: `verdict_y1.txt`; records in the ledger's folder.

| part | tables | mean | median | better on | verdict |
|---|---|---|---|---|---|
| `cat_many` (keep the frequent of more than 250 levels) | 10 | +1.0 | +0.6 | 3 | fails |
| `ts=1` against `cat_many`, more than half categorical | 23 | +9.6 | +0.2 | 8 | fails, harmful |
| `ts=2` (with crosses), the same tables | 23 | +8.3 | +0.5 | 10 | fails, harmful |
| the ridge that keeps its worth in rows, three versions | 36 | +0.3 each | 0.0 | 17 | fail |

- Neither statistic is "undecided", so splits 21 to 23 are not run. The recipe is unchanged.
- **My premise was wrong.** I took CatBoost's statistics for the reason why it holds its own on tables full of categories. Without them (one-hot up to 255 levels, no crosses) CatBoost's own defaults get *better*: -5.6 in the mean on those 23 tables, median -0.1, better on 14; -9.4, median -0.1, on the other 28.
- **The harm is probably not a defect of our version**: CatBoost's statistics hurt the same tables. car +148 (ours +314), auction_verification +182 (+101), PhishingWebsites +16 (+36), connect_4 +15 (+20). Of the 10 tables that move by 2% in both, 8 move the same way. These tables are close to a rule without noise: there a level's mean, seen through few earlier rows, blurs what a split on the level says exactly. On car our fit stops after 219 rounds instead of 2907. (Reading, not a test.)
- They do help on Amazon_employee, ours by 6 to 7%. That is one table of 23.
- **Where the recipe stands on these 23 tables**, against CatBoost's untuned defaults: mean -4.3, median +0.2, better on 10. Against its one-hot version: -2.9, +0.2, 10. So the typical table is a tie, and no large part for categories is missing. **The search for one ends here.**

### sarcos and wall_robot_navigation, looked at by hand as promised for z1 (2026-12-26 09:20)

- **wall_robot_navigation is noise of a solved table**: 2 to 7 wrong rows of 1,092 for every method, and the order of the methods turns with the split. No work on it.
- **sarcos is not settled**: our fit ended at its limit of 6,000 rounds on both splits, LightGBM with lines at 10,000 and then 24,000. The table rewards very long runs, so the gap of 5.5% holds an unknown part of round limit.

## pk1: a choice among eight of our own settings. Rules, 2026-12-26 09:33, before launch

The final comparison set one setting of ours against the best of 20 of CatBoost's. What would a small choice of our own be worth? First from finished runs, nothing new fitted.

- *Which settings*: the recipe and seven shapes of v1/v2. Chosen on the first table set alone (v2, 37 tables), one after the other by what each adds to a choice on validation, no table counting for more than 10%:
  charge, two_sums, leafwise, names, leaf, nopair, run. After six the gain stands still (-1.2, and that is flattered by the choosing).
- *Honest estimate* on the second set (v1, 35 tables, splits 7 and 8), which had no part in choosing the eight: **-3.40 [-6.48, -0.21], median -0.68, p 0.001, better on 23**; without the three best and three worst -1.5. The first four alone: -2.1, median -0.35.
  naval_propulsion_plant (-33%) and auction_verification (-30%) carry much of the mean.
- *What it cannot say*: those fits had neither half the rate nor the refit, which may already give a part of this.

**Run**: 35 tables of `dev2.json`, splits 3 and 4 (cells of u1, where the best of 20 CatBoost settings with the same treatment is known) and 16 and 17 (new). The eight at the usual rate; the best on validation again at half its rate and refitted, like CatBoost's.

- **The choice enters the recipe** if `P8_slow_refit` against `E_slow_refit` has signed-rank p < 0.05 over the 35 tables, and mean, median and all four splits are below zero.
- **A new final comparison** (100 new tables, two splits) is worth its price if it enters and the mean is -1.5 or lower. If the mean is above -0.5, the line of shapes ends here. Both limits are chosen, not measured.
- Only described: the first four; both against the best of 20 CatBoost on splits 3 and 4. These tables flatter us (-3.0 for the recipe here, -0.9 in the final comparison), so no win is claimed from them.
- Checks: `E_slow_refit` and `P_base` repeat u1 cell by cell. Read once, complete, by `verdict_pk1.py`.
- *My expectation*: -1.5 to -2 in the mean, median near -0.4.

### pk1 read by its rules, once, 2026-12-26 17:56: the choice among eight enters the recipe, narrowly

140 of 140 cells, no failed fit; `E_slow_refit` and `P_base` repeat u1 in 70 of 70 cells. Full output: `verdict_pk1.txt`.

| 35 tables, four splits | mean, 95% | median | p | better on | splits |
|---|---|---|---|---|---|
| **`P8_slow_refit` against the recipe** | **-1.70 [-3.74, +0.38]** | -0.25 | 0.0495 | 24 of 35 | -3.0, -1.8, -0.9, -1.1 |
| the first four alone (described) | -1.64 [-3.56, +0.32] | -0.15 | 0.0099 | 24 of 35 | -3.5, -1.8, -0.5, -0.7 |

- *By the rule*: it enters (p below 0.05, mean, median and all four splits below zero), and the mean passes -1.5, so a new final comparison is worth its price.
- **It passes by a hair**: p 0.0495 against a limit of 0.05, and the interval of the mean holds zero. naval_propulsion_plant alone gives -25; without the three best and three worst tables the mean is -0.8. The usual table gains a quarter of a percent.
- As expected before launch (-1.5 to -2, median near -0.4), and about half of the -3.4 that the same choice gave before half the rate and the refit.
- *Described only, on tables that flatter us*: against the best of 20 CatBoost settings with the same treatment -5.4 [-10.1, -0.5], median -1.3, better on 27 of 35; the recipe alone -3.0, better on 22.
- **No win is claimed.** Whether the recipe with its choice beats a searched CatBoost is decided on tables that nobody has fitted yet.

## A third table set is planned, not yet built. 2026-12-26 11:22, before any fit on it

For a new final comparison, if pk1 makes one worth its price. `dev3_plan.json`: 100 tables (40 regression, 40 two classes, 20 several classes; 37 with more than half of the columns categorical,
16 of them with a column of more than 250 levels) and 24 reserves, two in each of the 12 cells. `data_dev3.py --bundle` writes the one file a private kernel needs; both earlier data kernels must be its inputs.

- *Who*: written by codex (gpt-6.3-astra) under an order that forbade looking at any result; reviewed and changed here. No name, id or origin is shared with the first two sets.
- *Rules added at the review, before any result*: at least 4 predictors; in regression at most 0.6 of the target's variance in 1% of the rows (the measured tables of the second set reach 0.59);
  no table a company released to advertise its own data. They replaced 10 of the 100.
- *Checked here*: all 124 tables rebuilt from the originals, no failure, every count equal to the plan; the kept and dropped columns of every table read for leaks, none found.
- *Not checked*: rows shared with the 143 earlier tables. Those files exist only on Kaggle; the build tests it there and puts a reserve in the place of a table that fails. The test draws random numbers,
  so a borderline pair can change with the tables around it. That is accepted: a replacement is made before any fit.
- *Known weak points*: several tables have repeated subjects (Parkinson, mice), some targets are reconstructions (age from a questionnaire), and some hold little signal. Both sides meet the same tables.

### w1 and w2 read by their rules, once, 2026-12-26 13:55: the bundle pays, every part belongs to it, and the port equals the prototype

144 of 144 cells, no failed fit. Full output: `verdict_w1.txt`; records in the ledger's folder.

| 72 tables, two splits each | mean, 95% | median | p | better on | verdict |
|---|---|---|---|---|---|
| **`N_full` against the released defaults** | **-7.92 [-11.68, -3.99]** | -3.28 | < 0.0001 | 64 of 72 | **pays: goes to main as an opt-in setting** |
| oblivious growth, given the rest | -2.65 [-5.26, +0.04] | -0.29 | 0.036 | 44 of 72 | in |
| category sets, given the rest | -1.97 [-3.99, +0.10] | -0.03 | 0.019 | 21 of 40 | in |
| pair columns, given the rest | -1.49 [-3.01, +0.05] | -0.45 | 0.0001 | 49 of 72 | in |
| lines, given the rest | -0.45 [-1.08, +0.17] | -0.16 | 0.035 | 36 of 61 | in |
| `N_full` against the prototype | +0.18 [-0.40, +0.78] | -0.02 | 0.99 | 35 of 61 | equal by the rule |

- *One table is worse by more than 5%*: SGEMM_GPU, +5.1. The gain is the same with and without categorical columns (-7.9, -8.0) and in every task.
- *Described only, one setting each, no search and no refit*: `N_full` against CatBoost's published tuned default -4.55 [-6.81, -2.23], better on 60 of 72; the released defaults against the same +3.66 [-1.07, +8.62], better on 31.
- *What this does not say*: every part was chosen on these tables in the prototype, so the sizes are optimistic. The final comparison on 50 untouched tables found -0.9 for the prototype against a CatBoost searched over 20 settings, not significant.
- **The price is time**: 3.4 hours for the 144 fits against 0.35 for the defaults and 0.9 for CatBoost; median fit 43 s against 4 s and 6 s. The prototype needs 0.8 hours for the same 144 cells. So most of the time is the port, not the method: next piece of work.
- *Correction to the times above, 2026-12-26*: they are not like for like. Four fits ran side by side. CatBoost and the prototype use one thread per fit; the Rust part of the library was not held to one (`bench.py` limits OpenMP and BLAS only, not rayon). `N_full` against `N_shipped` is fair, the comparison with CatBoost and the prototype is only a rough one. Set `RAYON_NUM_THREADS=1` before the next timing.

## The second final comparison: eight settings of ours against 20 of CatBoost's, on 100 new tables. Rules, 2026-12-26 18:10, before the tables exist

**Question**: does the best of our eight frozen settings, chosen on validation, have a lower test loss than the best of 20 CatBoost settings, on tables that nobody has fitted?
The first comparison (50 tables, one setting of ours) showed no difference: -0.9, better on 31. pk1 then found that a choice among eight is worth -1.7, by a hair.

- *Tables*: the third set, `dev3.json` (100 planned, reserves fill gaps by the rule of its builder). Whatever number it ends with is used. Splits 0 and 1, 60/20/20, at most 10000 training rows. No table is dropped after a fit.
- *Ours* (`P8_slow_refit`): exactly pk1's arm. *CatBoost* (`C_half_refit`): exactly the rival of the first comparison. Both choose on validation, train the choice again at half its rate, and refit it on all labelled rows. CatBoost has 20 tries, we have 8.
- *Loss*: test loss plus 1% of the loss of a guess. One table is one vote: log ratio averaged over the two splits.
- **Rule**: we win if the two-sided signed-rank test over the tables gives p < 0.05, and mean, median and both splits are below zero. The win is *clear* if the mean is also -3 or lower (chosen, not measured).
  Otherwise the sentence is "no difference was shown". Read once, complete, by `verdict_final2.py`; it refuses a run with a failed, missing or doubled cell. No second try with other splits, settings or tables.
- *Chance*, from finished runs: if the -0.9 of the first comparison is the truth, 100 tables show it in 77 of 100 cases without any gain from the choice, and in 97 if half of pk1's gain is real. If the truth is zero, in about 2. The -0.9 itself was not significant, so the first two numbers are optimistic.
- *What a win supports*: "typically lower loss than a CatBoost tuned over 20 settings, on tables of up to 10000 training rows", for the research prototype. Nothing about the released library, larger tables, or time.
- *Described, not judged*: our one setting; CatBoost's first eight tries, so that both sides have as many; CatBoost without the treatments; by task, kind of columns, size, and regression that CatBoost predicts well.
- **Then**: after a win the eight settings are ported to the library as one documented choice. After no win the third set is spent, the goal "clearly better than CatBoost" is reported as not reached, and the user decides what follows.
- *Price*: about 0.6 core hours per cell, 120 in all: five kernels of 20 tables, about 8 hours each.

**The library, a question of its own, fixed now and run later on the same cells**: `N_full` of w1 (the released opt-in parts, one setting), at half its rate and refitted, against the same `C_half_refit`, by the same rule.
It is read apart and changes nothing above. Its setting is frozen here, because CatBoost's numbers will be known by then.

`arms_final2.py`, `verdict_final2.py`, `test_verdict_final2.py`.

*Changed 2026-12-26 19:21: the tables exist, nothing has been fitted on them.*

- The builder gave 98 tables of the planned 100 (two cells ran out of reserves), without errors, doubles, or names of earlier tables. It left out 19 because they seemed to share rows with an earlier table.
  Some of these are surely false alarms: small whole numbers agree by chance (`sick` with `houses`). The rule was fixed before and errs on the safe side, so it stands.
- **Eight tables are too large and leave, one reserve comes in: 91 tables** (`dev3_final.json`, by `narrow_dev3.py`). The limit is the largest table of the first comparison, 1.7 million training values (rows x columns x classes).
  A cell that needs more than 12 hours never ends, and the verdict refuses a run with gaps. The slowest table before took 3.7 hours per million, so the limit means about 6. The choice used sizes only.
  This narrows the claim: "up to 10000 training rows *and 1.7 million training values*". It also lowers the chances given above a little.
- The two sides run in kernels of their own (`arms_final2_ours.py`, `arms_final2_cat.py`; they share no fit): one for ours, three for CatBoost. The verdict now also refuses to read if the two sides were not tested on the same rows.
- One vote per table, the arms, the rule, and what follows from it are as before.

*The library's run, 2026-12-26 19:23, still before any fit*: `arms_final2_lib.py` (`N_full_slow_refit`: rate 0.025, at most 6000 rounds, patience 200, refit with 1.2 times the rounds) and `verdict_final2_lib.py`, on the same 182 cells, in one kernel with the published native module 0.4.0. It is sent after the four kernels above, and read apart.

### The second final comparison: result, read once, 2026-12-27 06:51

364 of 364 cells, no failed fit. `results_final2_*.jsonl`, everything in `verdict_final2.txt`; the first line was recomputed from the raw records without the verdict script.

**No difference was shown.** The best of our eight settings against the best of 20 CatBoost settings, 91 new tables: mean -1.62% [-3.27, +0.06], median -0.12%, p 0.119, better on 52, worse on 39, splits -1.54 and -1.70.
The goal "clearly better than CatBoost" is not reached. The third set of tables is spent.

*Described, not judged*

- Better by more than 2% on 20 tables, worse on 12; the rest are ties. The mean hangs on a few tables: without the five best and the five worst it is -0.58.
- The choice among eight is worth -0.26 [-0.69, +0.17] over our one setting (which stands at -1.37 against CatBoost), not the -1.7 of pk1. pk1 passed by a hair on tables that had been used before; this is what that is worth.
- With as many tries for CatBoost as for us (8): -1.70, p 0.076. CatBoost's 12 further tries are worth 0.08.
- By task: binary -2.5, multiclass -2.1, regression -0.4 (median +0.2). Four of our five worst tables are regressions with many categories (prices, salaries). The earlier gap on tables with mostly categorical columns: +0.6 with few levels, -3.2 with many.
- Up to 1000 rows +0.4, above 6000 rows -2.8.
- Time of all fits with the search: 5.5 hours for our eight, 1.8 for our one, 34.4 for CatBoost's 20.
- *After the fact*, so no evidence of its own: our one setting met the same rival in both final comparisons, on 141 different tables: -1.21 [-2.46, -0.23], median -0.18, better on 83, p 0.022. The honest summary is "about level, perhaps 1% ahead in the mean, not in the typical table".

**What follows by the rule**: the eight settings are not ported. The user decides what comes next.

### The library against CatBoost on the same tables: read once by its rule, 2026-12-27 08:00. No difference shown, and a defect found

182 of 182 cells, no failed fit. `results_final2_lib_s0.jsonl`, `verdict_final2_lib.txt`.

**The verdict of the rule**: the library with every part on, against the best of 20 CatBoost settings: mean +4.09%, median 0.00, p 0.26, better on 45 of 91, splits +5.65 and +2.55. No difference shown. This stands as read; nothing below changes it.

**Why the mean is so bad: the library threw whole columns away.** Our tables reach it as pandas categoricals with integer categories. When a row is missing, pandas hands such a column over as floats, the values read "0.0" and "1.0", the categories learnt were "0" and "1", nothing matches, and every row counts as missing. One warning says so, and `bench.py` runs with warnings off. Reproduced on made-up columns, in this branch and in 1.15.0 from PyPI: loss over the loss of guessing 1.000 with integer categories and 10% missing, 0.768 with the same categories as strings. The line is from the first version of the library.

*After the fact*, split by whether the defect could act:

| tables | against CatBoost's best of 20 | against the prototype |
|---|---|---|
| categories and missing values (35) | +13.8, median +1.7, better on 10 | +14.3, median +0.3, better on 12 |
| all others (56) | -1.6 [-3.8, +0.1], median -0.1, better on 35 | +0.4 [-0.1, +0.9], median -0.0, better on 30 |

- Where the defect cannot act, the port does what the prototype does. That the defect explains the 35 tables is likely, not shown: it takes a run with the repaired library.
- **Every earlier measurement of the library on tables with categories and missing values is too bad**: b1, m1, p1, q1, r1, u1's and z1's library arms, w1, w2, o1, o2. Comparisons between two arms of the library lost those columns on both sides, so they are blurred, not turned; comparisons of the library with others are unfair to the library. The prototype and the rivals take another path and are not touched, so both final comparisons stand.
- x1 and x2 (library arms only) are held until the repair is in. o2 was already running.
- A check to keep: no categorical column of a run may be entirely missing after encoding when it was not before.

## Five independent advisers (gpt-6.3-astra), and what they found in our own records. 2026-12-27 10:04

The user chose to go on with accuracy and to ask several astra runs. Five areas: categories, loss, formulation, an audit of the code, other models. Orders and answers: `notes/consult-1227/` of the main checkout (not in git). None saw another's answer. Checked by me against the code and the records before use:

**Corrections to this log**

1. **Category codes carry the order of the rows.** `data_dev2.py:97` numbers the categories by first appearance in the whole table, before the split. `lab.cpp` uses category sets only up to 250 levels and cuts longer columns at a threshold of that number. So on tables sorted by date, place or price the prototype gets a hint that CatBoost, which receives strings, does not. 25 of the 91 tables of the second final comparison have such a column; our one setting stands at -1.84 there and at -1.19 on the other 66. The three largest wins after flchain (-45.7) are among the 25: EaseMyTrip -24.6, sf_police -17.5, Pantheon -14.2. Both comparisons said "no difference shown", and that stands; the size of the lead named beside it may be too good.
2. **The refit did not always give the rounds it was asked for.** `bench.py:306` assumes that the loss of rows that are in the training set falls until the end. It need not. CatBoost came back with at least 1% fewer rounds in 11 of 182 fits (Cricket: 615 of 4,682), our one setting in 1. Whom this hurt is not known.
3. **The straight lines are not an opening.** Up to 20 steps are taken before EVERY tree, not in the first 20 rounds; 10% of them enters the prediction and all of it leaves the gradient. My summary for the advisers had this wrong.
4. **y1, CatBoost without its statistics.** "-5.6 in the mean" compares one-hot with statistics without crosses. Against CatBoost's defaults it is about -1.4 (+4.47 and -5.58 one after the other). The verdict of y1 does not hang on it. y1 also had none of the tables on which we now lose: no regression with mostly categorical columns had one of more than 250 levels.
5. **"1.8 hours for our one setting" is too low**: 34 of its 182 fits were taken over from the search among eight. The 5.5 hours for all eight are right.

**What they agree on.** If every table we lose became a tie, the mean would move by 0.9%. So no repair of a weakness reaches the 1.5% that this round asks for; only something that also helps where we already win can. No adviser gives his best idea more than 10%.

### o1 and o2 will not be read as they are

Both are finished and unread. They use the library with the defect of the previous section, which removes columns on some of their tables in all arms. They are run again with the repaired library (o1b, o2b; same arms, tables, splits) and only those are read, by the rules of 2026-12-25. x1 and x2 are packed again for the same reason.

### as1 and as2: the last ideas, all at once. Rules, 2026-12-27 10:04, before any code exists

Tables: the 91 of the second final comparison (as1) and the 50 of the first (as2); splits 2 and 3, on which nothing was fitted. Our one setting (`E_slow`: half rate, at most 20,000 rounds, early stopping, no refit). **In every arm but the first the category codes are relabelled at random**, by one relabelling per table and split that all arms share.

| arm | what |
|---|---|
| `order` | the recipe with the codes as they were |
| `base` | the recipe with relabelled codes; everything below is this plus one part |
| `miss` | a category split may separate the missing rows alone, and may send them to either side |
| `all` | columns of 250 levels or more take part with sets of all their levels, never as a number; a set enters only if it also gains on the rows the tree did not draw |
| `dir` | at each level of a tree one split candidate more: the pair of numbers and the direction that explain most of what is left, over all nodes together |
| `dir0` | its control: a random direction in the same place |
| `sum` | one split candidate more per tree: the sum of the straight lines just taken, if at least three columns are in it |
| `sum0` | its control: the same columns with random signs |
| `four` | miss, all, dir and sum together |

Log ratio of (test loss + 1% of the loss of guessing), averaged over the two splits of a table, then over the 141 tables. Read once, when every cell of both runs is there.

1. **Enough**: an arm of `miss`, `all`, `dir`, `sum`, `four` with a mean of -1.5% or less against `base`, a median not above 0, and a mean below 0 on both splits and without its best table. `dir` and `sum` must also beat their controls in the mean with signed-rank p < 0.05. Then the search for accuracy goes on from that arm.
2. **Real but small**: mean below 0, median not above 0, both splits below 0, signed-rank p < 0.01 (five arms), and the same condition on the controls. Noted as a part for the recipe, not a reason to go on.
3. **If no arm is enough, the search for accuracy ends here**, as agreed with the user on 2026-12-27, and the work turns to the same accuracy in a fraction of the time: defaults, speed, release.
4. `order` against `base`, on the tables with a column of 250 levels or more: only described. It says how much the order of the rows was worth. If its mean is -0.5% or less, both final comparisons get a sentence with the lead without it, from a run of the relabelled recipe on their own splits.

My guess before the run: `four` between -0.3 and -0.8, no arm enough.

*The code, 2026-12-27, before launch.* Written by codex (gpt-6.3-astra), reviewed here. `arms_as1.py`, `verdict_as1.py`, `test_as1.py`, `test_verdict_as1.py`; the parts are in `lab.cpp`, `lab.py` and `bench.py`, all off by default. What the rules left open:

- `all`: a set enters if it gains more than the best ordinary split on the drawn rows, and on the rows not drawn gains more than that split and more than nothing. Those rows are not fully fresh: the straight lines before the tree were accepted on them too. Columns whose largest code is 249 already count as wide.
- `dir`: the direction is found on the drawn rows of all nodes of the level; the control takes a random pair of the pool and a random angle.
- `sum`: the full, unshrunk lines of this round; a rank column or a pair counts by the numeric columns it is made of. The control flips the sign of each line at random.
- New random numbers come from a stream of their own, so an arm that adds a part draws the same rows and pairs as `base` in the first tree. Later its pairs follow its own importance, as they would in use. (A first version replayed the pairs of `base` in every arm; removed, since nobody would run it that way.)
- All signed-rank tests are two-sided.
- `keep_last` repairs the refit that returned fewer rounds than asked (see the corrections above). No arm of this experiment refits.

Checks: training without the new parts is bit-identical to commit cc204f5 (24 of 24 fits by codex, 12 of 12 others by me); other labels on the validation and test rows leave every tree the same (54 of 54). Time per round against `base`: `all` 1.21, `dir` 1.17, `four` 1.40 on a made-up table. as1 and as2 run as one kernel each, 10 hours at most, no internet.

### libfix, o1b, o2b, x1b, x2b: the library runs again with the repair. 2026-12-27 10:06, before launch

The library of commit cc204f5; it differs from the one of the second final comparison in `data/preprocessing.py` only.

- **libfix**: the arm `N_full_slow_refit` on the 35 tables where the defect could act and on 7 where it could not, splits 0 and 1. The seven must repeat their losses exactly; if not, the comparison of old and new says nothing. Then the 35 replace their old values and the 91 tables are read once more against CatBoost's best of 20. This is a description after the fact: the verdict of the rule stays "no difference shown".
- **o1b, o2b, x1b, x2b**: arms, tables, splits and rules of o1, o2, x1 and x2, unchanged. o1 and o2 stay unread.

### libfix: the defect explains the whole deficit of the library. 2026-12-27 11:07, a description after the fact

84 of 84 cells, no failed fit. `results_libfix_s0.jsonl`; `python3 read_libfix.py` gives `read_libfix.txt`; the means and the counts of wins were recomputed without the verdict code.

**The controls hold**: on the 7 tables where the defect could not act, all 14 fits repeat loss and rounds exactly. Of the 70 fits where it could, 54 changed.

| 91 tables, one setting of the library with every part on | before | after the repair |
|---|---|---|
| against CatBoost's best of 20 | +4.09, median 0.00, better on 45 | -1.12 [-2.63, +0.42], median -0.11, better on 54, p 0.46 |
| the same, the 35 tables | +13.8, better on 10 | -0.39, better on 19 |
| against the prototype's one setting | +5.53, better on 42 | +0.25 [-0.12, +0.63], better on 51 |
| against the prototype, the 35 tables | +14.3 | +0.04 |

- The verdict read by the rule stays "no difference shown", and the repaired library would not have passed it either (p 0.46).
- What it does show: the port is as good as the prototype wherever we can look, and the library with one setting stands level with 20 tried settings of CatBoost.
- The largest gains: soybean -85, GermanHousePrices -57, regensburg appendicitis -45, Mammographic -22 (percent of the floored loss). No table lost more than 0.8.
- **The hint in the category numbers reaches the library too**: it cuts columns with more levels than `max_bins` (256) at a threshold of the declared order, and `bench._frame` declares the numbers of `data_dev2.py`. Against CatBoost: -1.82 on the 25 tables with a column of more than 250 levels, -0.85 on the other 66. Take the lead as about 1% or less.
- Worst now: GermanHousePrices +11, Motorcycle +10, Dubai apartments +7.5, profb +6.5, employee_salaries +5.8, Perth +5.6. All but profb are regression.

### o1b and o2b read by the rules of o1 and o2, once, 2026-12-27 17:48: a column with two categories does not need the guard

120 of 120 cells, no failed fit. `results_o1b_s0.jsonl`, `results_o2b_s0.jsonl`, `verdict_o1b.txt`; the first mean and count of wins recomputed without the verdict code.

| against the released settings | changed | mean | median | better on | mean, each table cut at 5% (upper bound) | large tables | verdict |
|---|---|---|---|---|---|---|---|
| **`two_column`** | 32 of 40 | -2.90 | -0.01 | 18 | -0.84 (-0.37) | -0.50 | **harmless: proposed** |
| `two_node` | 37 | -2.25 | -0.08 | 22 | -0.64 (-0.26) | -0.44 | harmless, but not lower in the mean |
| `two_missing` | 37 | the same fits as `two_node` | | | | | harmless |
| `two_rest` | 39 | -2.48 | +0.00 | 19 | -0.68 (-0.22) | -0.42 | fails: connect_4 +2.7 on every split |

- **By the rule `two_column` is the proposal**: a column with two categories needs only `min_samples_leaf`. It is a change of defaults, so the user decides.
- One table carries the mean: kr_vs_kp -51. Without it -0.71, better on 17 of 31. Seven tables gain more than 1%, none loses more than 1%. The typical table does not notice.
- **`two_missing` was not tested**: no table differs from `two_node`, so no table has a column with one category and missing rows. The script prints "True" because nothing differs. What speaks for it is the made-up example alone (a column that says "yes" or nothing is never used).
- My guess was -2% in the mean, carried by kr_vs_kp and house_sales, 0 in the median: right this time.

### as1 and as2 read by their rules, once, 2026-12-27 18:53: no part is enough. The search for accuracy ends

282 of 282 cells, no failed fit. `results_as1_s0.jsonl`, `results_as2_s0.jsonl`, `verdict_as1.txt`; means and wins recomputed without the verdict code.

| against `base`, 141 tables | mean | median | p | better, worse | verdict |
|---|---|---|---|---|---|
| `miss` | -0.05 | 0.00 | 0.41 | 20, 13 | no |
| `all` | -0.28 | 0.00 | 0.049 | 19, 11 | no |
| `dir` | -0.13 | 0.00 | 0.19 | 61, 56 | no; against its random control -0.01, p 0.83 |
| `sum` | -0.14 | 0.00 | 0.14 | 56, 47 | no; against its random control -0.07, p 0.54 |
| `four` | -0.40 | 0.00 | 0.20 | 66, 68 | no |

- **None comes near -1.5, so by the rule and as agreed with the user the work turns to the same accuracy in less time**: defaults, speed, release.
- My guess for `four` was -0.3 to -0.8: it is -0.40. The five advisers, who gave no idea more than 10%, were right too.
- `dir` and `sum` do what a random direction does. The recipe already draws pairs at random; learning them adds nothing.
- *Described only*: `all` gains 1.3 on the 30 tables with a column of 250 levels or more (Wheat -9.8, GermanHousePrices -8.0, employee_salaries -6.5), and cannot change the other 111. It is the one part aimed at a weakness that hits it. Seen after the fact among many groups, so it is a hypothesis; if it is ever built, it needs its own test on such tables.

**The order of the rows was worth more than I thought.** `order` against `base`: -2.36 on those 30 tables (sf_police -18.2, Pantheon -11.3, Traffic_violations -6.3), -0.02 on the others, -0.52 over all 141. By point 4 of the rules both final comparisons now get the lead without that hint, from runs on their own splits:

- **rl1, rl2** (`arms_relabel.py`, before launch): `E_slow_refit` with relabelled codes, on the tables with categories of the first (rl1) and the second (rl2) final comparison, splits 0 and 1, and on 4 and 3 tables without categories, which must repeat the old losses exactly. The tables without categories keep their old values. Then `E_slow_refit_relabelled` against `C_half_refit` over all 50 and all 91 tables. A description: the verdicts "no difference shown" stand. My guess: the lead shrinks from 1.2 to about 0.7.

## Speed. The first question: how long does the same accuracy take? Rules, 2026-12-27 18:55, before any timing

All times so far are rough: four fits ran side by side, a search among settings reused fits, and the library's Rust part was not held to one thread. They cannot carry a claim.

**tm1**: 12 tables of the second final comparison, every eighth in order of rows times columns from the third on, the largest included (`time_tables.json`), split 0. Every fit alone on the machine, once with one thread and once with four. The library of 1.15.1 with `repleafgbm-native` 0.5.0.

| arm | what |
|---|---|
| `R_default` | the library's defaults, rate 0.05, early stopping |
| `R_full` | every part on, rate 0.05, early stopping |
| `R_best` | every part on, half the rate, refit on all labelled rows: the one setting that stands level with CatBoost's best of 20 |
| `C_default` | CatBoost's defaults, rate 0.05, early stopping |
| `C_best20` | the best of 20 settings, half its rate, refit: the rival of both final comparisons |
| `L_default`, `X_default` | LightGBM and XGBoost, the same way |

- **What is read**: per table the ratio of wall times, then the geometric mean over the 12 tables; for `R_best` against `C_best20`, for `R_best` and `R_full` against `C_default`, at one and at four threads. Time includes everything between the raw table and the predictions.
- Every arm but `C_best20` runs twice, in an order drawn per table; the mean of the two counts. If the two differ by more than 25% on more than a quarter of the pairs, the machine was not quiet and nothing is read.
- The losses are written down, but 12 tables cannot say anything about accuracy.
- **A profile** of `R_best` with one thread on the smallest, the middle and the largest table says which part to make faster next.
- What may be claimed afterwards: "one setting of RepLeafGBM is level with CatBoost tuned over 20 settings and takes x% of the time". Not "as fast as CatBoost", unless `R_best` against `C_default` is at most 1.
- My guess: `R_best` takes a tenth of `C_best20` with one thread, and three times `C_default`; four threads help CatBoost more than us.
- **Changed 2026-12-27 19:08, before any timing** (found in the review of the code): the first version of these rules took the smaller of two times. `C_best20` runs once, for lack of hours, so that would have favoured us; now the mean counts. Added: data in which a fit uses more processor time than its threads allow are refused; a table that was not finished starts again, so that all its fits share one machine; the kernel stops if the Rust part is older than 0.5.0. `C_best20` turns its categories into text for each of its 21 fits, which a user would do once: 0.5 s per fit at 114 columns and 20,000 rows, about 1% of its time.

### x1b and x2b read by the rules of x1 and x2, once, 2026-12-27 20:10: the level of linear leaves stays as it is

90 of 90 cells, 45 classification tables (39 with a numeric column), no failed fit. `results_x1b_s0.jsonl`, `results_x2b_s0.jsonl`, `verdict_x1b.txt`; means and wins recomputed without the verdict code.

- **`shipped_level` against `shipped`: -0.14 [-0.53, +0.25], median +0.15, p 0.56, better on 14 of 39. The default stays.** A leaf can take a wild step when the classes are nearly certain, but that is not what costs accuracy on these tables.
- *Descriptive*: constant leaves are better than the default linear leaves on classification, -1.08 [-1.79, -0.36], better on 28 of 39, in 0.85 of the time; the gate (`adaptive`) gives -0.89 in 1.5 times the time and is no better than constant leaves (+0.19). `docs/roadmap.md` calls constant leaves "equal and cheaper" for classification; here they are a little better.
- So the leaf is a matter for a review of all defaults together, on tables that did not suggest it.

## df1: which settings should be the defaults? Rules, 2026-12-27 20:11, before launch

The parts that stand level with CatBoost are opt-in, and the released defaults lose to CatBoost's. From the records of w1 and w2 (with the defect for integer categories, and with the slower Rust part 0.4.0): leaf-wise trees with constant leaves, pairs and lines are 5.4% better than the defaults at 3.3 times their time; CatBoost's tuned defaults 3.5% better at 2.7 times.

**df1a**: the 72 tables of w1 and w2, splits 21 and 22, which nothing has used. The library of 1.15.1 with `repleafgbm-native` 0.5.0. `arms_df1.py`, 11 arms: the released defaults (`shipped`); leaf-wise trees with constant leaves, sampled rows and columns and a guard of 10 rows (`plain`), the same with pairs and lines (`plain_parts`); oblivious trees with category sets (`obl`), with lines, with pairs, with both (`full`); the defaults of the three rivals and CatBoost's tuned defaults.

- **Choice, by rule**: a candidate may take no more time than `C_default` in the same run (geometric mean over tables of the ratio of times, one thread each, four fits side by side). Among those allowed the lowest mean loss is taken, but a faster candidate within 0.5% of it goes first. Loss as always: log of the floored test loss, mean of both splits, against `shipped`.
- **df1b, the confirmation**: the chosen candidate, `shipped` and `C_default` on the 91 tables of the second final comparison, splits 2 and 3. It becomes the proposal if mean and median against `shipped` are below zero, p < 0.05 (signed-rank over tables), both splits are below zero, and no kind of task has a mean above zero. These tables have shown how the full recipe does, not how these candidates compare.
- **What is proposed then is the user's to decide**: new defaults change every model trained without explicit settings. The other way is a named preset next to the old defaults.
- If the speed work makes a slower candidate as fast as `C_default`, only its time is measured again; the losses stay.
- Not asked here: the number of trees (100) and the rate (0.1) that a call without any setting uses. No rival can be compared there without choosing its number of trees too.
- `two_column` (o1b, o2b) is a rule for the guard of 100 rows. If the guard goes to 10 it matters less; it is decided together with this.
- My guess: `obl` or `plain_parts` is chosen, 4 to 6% better than `shipped`, and level with `C_default` or a little better.
- **From df1 on every kernel also sets `RAYON_NUM_THREADS=1`.** Before, the library's Rust part could use idle processors while the rivals had one thread each, so our old times against CatBoost were too good. It changes no loss (tm1's dry run: the same losses with one and four threads).
- df1a runs as two kernels, df1a1 (37 development tables) and df1a2 (35 of the second set). The verdict is read after both.

### tm1 read by its rules, once, 2026-12-28 00:22: a seventh of the time of the tuned CatBoost, and nothing gained from more threads

315 fits, each alone on a Kaggle CPU machine, no failure; 5 of 144 pairs differ by more than 25%, so the machine was quiet. `results_tm1_s0.jsonl`, `verdict_tm1.txt`; ratios recomputed without the verdict code. Geometric means over 12 tables, 95% interval over tables.

| wall time | one thread | four threads |
|---|---|---|
| `R_best` / `C_best20` | **0.145 [0.10, 0.20]** | **0.145 [0.11, 0.18]** |
| `R_best` / `C_default` | 7.5 [3.9, 13.1] | 8.4 [5.0, 13.5] |
| `R_full` / `C_default` | 2.1 [1.1, 3.6] | 2.4 [1.4, 3.7] |
| `R_default` / `C_default` | 0.42 | 0.47 |
| `L_default`, `X_default` / `C_default` | 0.13, 0.24 | 0.19, 0.27 |

- **What may be claimed**: one setting of RepLeafGBM is level with CatBoost tuned over 20 settings (91 tables, no difference shown) and takes about 15% of its time (12 tables). Not "as fast as CatBoost": against CatBoost's defaults the same setting takes 7 to 8 times as long.
- **Four threads do not help the library**: 1.03 times faster, 1.0 to 1.6 processors in use. They hardly help CatBoost either on tables this small (1.16; 2.2 on the largest).
- **Where the time goes** (`R_best`, one thread, the smallest, the middle and the largest table): the Rust part does 4 to 30% of the work. The rest is Python and NumPy on small arrays, once per level of every tree: choosing among category sets (`_best_level_set`, 6 to 22%), sums (8 to 14%), stacking the children's statistics (3 to 9%), committing splits.
- So the next step is not more threads but **growing a whole oblivious tree inside Rust**, with the same result bit for bit. If the Python around the Rust calls disappeared, two to three times less time is possible. `R_full` would then be as fast as `C_default`, and the rule of df1 would admit it as the default.
- My guesses: a tenth of `C_best20` (it is a seventh), three times `C_default` (it is seven and a half), four threads help CatBoost more (true, but little).

### df1a read by its rules, once, 2026-12-28 07:44: oblivious trees with category sets are the candidate for the defaults

144 cells, 1,584 fits, no failure; `results_df1a1_s0.jsonl`, `results_df1a2_s0.jsonl`, `verdict_df1a.txt`; recomputed without the verdict code, same numbers. 72 tables, splits 21 and 22, one thread each. Loss against `shipped`, geometric mean:

| arm | loss | against `C_default` | time / `C_default` | allowed |
|---|---|---|---|---|
| `full` | -8.6% | -4.0% | 1.75 | no, too slow |
| `obl_pairs` | -8.4% | -3.7% | 1.64 | no, too slow |
| `obl_lines` | -6.9% | -2.2% | 1.06 | no, too slow |
| **`obl`** | **-6.6%** | -1.9% | 0.88 | **chosen** |
| `plain_parts` | -6.0% | -1.2% | 0.90 | yes |
| `plain` | -3.0% | +1.9% | 0.32 | yes |
| `C_default` | -4.8% | 0 | 1 | |
| `C_td` | -4.2% | +0.6% | 0.55 | |
| `L_default` | -2.0% | +2.9% | 0.14 | |
| `shipped` | 0 | +5.1% | 0.30 | |
| `X_default` | +1.7% | +6.8% | 0.19 | |

- **`obl` is chosen**: 57 of 72 tables better than `shipped`, median -1.9%, p 4e-7. Three tables carry much of the mean (auction_verification, kr_vs_kp, fps_benchmark); without them it is -2.6%.
- Against `C_default` it is level: median +0.1%, 31 of 72 won, p 0.63.
- **These are not fresh tables.** The parts were developed on 37 of them and seen on the other 35; only the splits are new. The confirmation is df1b.
- `full` misses the limit of time by a factor of 1.75. This was measured with `repleafgbm-native` 0.5.0. Growing whole trees in Rust (PR #92) makes a round with all parts 1.05 to 4.2 times faster on made-up tables, and lines and the binning of pairs are next.
- **df1b waits for that speed work**, decided now, after this reading: the rule lets a slower candidate in once its time is measured again, and losses do not change because models are the same bit for bit. So the tables of df1b are used once, for the candidate that the rule names then. If the next round of speed work does not bring `full` below 1, df1b runs with `obl`.
- My guess before was `obl` or `plain_parts`, 4 to 6% better than `shipped`: `obl`, 6.6%.

### df1t: the times of df1a again with the faster Rust part. Rules, 2026-12-28 08:20, before launch

The second round of speed work (PR #93: linear steps in Rust, pair columns binned with one sort; it contains PR #92) takes 0.53 of the time of 1.15.1 with all parts on, as a geometric mean over five made-up shapes, one thread. If that held on df1a's tables, `full` would stand at 0.92 of `C_default` and be admitted.

- **df1t1, df1t2**: df1a1 and df1a2 once more, the same 11 arms, tables, splits and runner; only the library differs (this branch with `repleafgbm-native` 0.6.0). All arms run again, so that every ratio of times comes from one run on one machine.
- **First check**: every loss of the library's arms must equal df1a's. This is also the first comparison of the new kernels on real tables and on x86. If one differs by more than 1e-9 in log loss, nothing is read and the cause is looked for.
- **Then the same rule, the same script**: `python3 verdict_df1.py a` on the two new files, once. What it names goes to df1b, whatever it is; there is no third measurement of times before df1b.
- My guess: `full` at 1.0, too close to call; if not `full`, then `obl_pairs`.

### rl1 and rl2 read, 2026-12-28 08:24: without the hint in the category codes the lead over CatBoost is 0.6%, not 1.4%

200 cells, no failure: `results_rl1_s0.jsonl`, `results_rl2_s0.jsonl`, `verdict_relabel.txt` (`verdict_relabel.py`, written and tried on made-up results before the last run was in); the numbers were recomputed without it. The 14 cells of tables without categories repeat the old losses exactly. `E_slow_refit`, our one setting, against `C_half_refit`, the best of 20 CatBoost settings with the same refit:

| comparison | as it was | codes relabelled at random |
|---|---|---|
| first, 50 tables | -0.92 [-2.04, +0.21], 31 won | -0.91 [-2.04, +0.23], 31 won |
| second, 91 tables | -1.37 [-2.99, +0.28], 52 won | **-0.58 [-2.13, +1.00], 45 won**, median +0.02 |
| second, the 70 tables with categories | -1.34 | -0.31 |

- The first comparison is untouched. In the second a few tables sorted by place or date gave the lead: sf_police_incidents (+23% without the hint), Pantheon (+18%), three more near +7%.
- **The verdicts stand: no difference shown.** What changes is the description: level with a tuned CatBoost, with a mean lead of 0.6 to 0.9%, not 1 to 1.4%.
- **The library's own numbers carry the same hint** (libfix, w1, w2, df1a): `bench.py` hands it a categorical whose declared order is that of first appearance, and above `max_bins` levels the library cuts at that order. libfix's -1.12% is therefore too good by an amount not measured. Users who pass strings get alphabetical codes, so for them there is usually no hint.
- My guess was a shrinking from 1.2 to about 0.7: right for the second comparison, wrong for the first.

**Change of df1b, before its launch**: all arms get the same relabelled codes, one relabelling per table and split (`"@relabel"` in `bench.py`, tested). Its comparison of the candidate with `shipped` and with `C_default` is then free of the hint. df1t keeps the old codes, because its first check needs losses equal to df1a's.

### df1t read by its rule, once, 2026-12-28 12:07: with the faster Rust part every candidate is within CatBoost's time, and `obl_pairs` is chosen

**First check passed**: on all 144 cells the 1,584 losses and the numbers of rounds equal df1a's exactly (`same_losses.py`). The new kernels change nothing on 72 real tables on x86 either. `results_df1t1_s0.jsonl`, `results_df1t2_s0.jsonl`, `verdict_df1t.txt`; ratios recomputed without the verdict code.

| arm | loss against `shipped` | against `C_default` | time / `C_default` before | now | own time now / before |
|---|---|---|---|---|---|
| `full` | -8.6% | -4.0% | 1.75 | 0.97 [0.74, 1.28] | 0.58 |
| **`obl_pairs`** | **-8.4%** | **-3.7%** | 1.64 | **0.96 [0.73, 1.26]** | 0.61 |
| `obl_lines` | -6.9% | -2.2% | 1.06 | 0.44 | 0.43 |
| `obl` | -6.6% | -1.9% | 0.88 | 0.38 | 0.45 |
| `plain_parts` | -6.0% | -1.2% | 0.90 | 0.80 | 0.93 |
| `plain` | -3.0% | +1.9% | 0.32 | 0.33 | 1.07 |
| `shipped` | 0 | +5.1% | 0.30 | 0.30 | 1.05 |

- **`obl_pairs` is chosen**: all six are allowed, `full` has the lowest loss, and `obl_pairs` is within 0.5% of it and a little faster.
- It takes 3.2 times the time of `shipped`; `obl` takes 1.27 times and has most of the gain. The interval of `obl_pairs` against CatBoost's time includes 1: about as fast, not faster.
- My guess was `full` at 1.0, too close to call: 0.97.

### df1b: rules, 2026-12-28 12:08, before launch

- `arms_df1b.py`: `shipped`, `obl_pairs`, `obl`, `C_default`; the 91 tables of the second final comparison, splits 2 and 3; relabelled category codes for all arms; library of main (PR #93), `repleafgbm-native` 0.6.0.
- **`obl_pairs`** is read by the four conditions written in df1 (`verdict_df1.py b obl_pairs`, on the lines of its three arms).
- **`obl` second, and only if `obl_pairs` passes**, by the same conditions. It is added now because it costs the user so much less time; the order of the two tests keeps the error rate.
- The comparison with `C_default` and the times stay descriptions.
- Then the user is asked, once: new defaults, a named preset, or no change; and with which of the two.
- My guess: both pass. `obl_pairs` 6 to 8% better than `shipped`, 2% better than `C_default`.

### df1b read by its rules, once, 2026-12-28 12:46: both candidates pass

182 of 182 cells, no failed fit. `results_df1b_s0.jsonl`, `verdict_df1b.txt` (`obl_pairs` first, `obl` only after it passed); recomputed without the verdict code. 91 tables, splits 2 and 3, relabelled category codes for all arms.

| arm | against `shipped`, mean | median | won | worse by > 2% | against `C_default`, mean | median | won | time / `shipped` | time / `C_default` |
|---|---|---|---|---|---|---|---|---|---|
| **`obl_pairs`** | **-6.0 [-9.4, -2.5]** | -1.7 | 77 | 0 | -1.7 [-3.6, +0.3] | +0.2 | 40 | 2.21 | 0.65 [0.50, 0.85] |
| **`obl`** | **-5.0 [-8.3, -1.5]** | -1.4 | 74 | 2 | -0.6 [-2.3, +1.1] | +0.5 | 31 | 1.12 | 0.33 [0.27, 0.41] |
| `shipped` | 0 | 0 | | | +4.6 [+1.9, +7.4] | +1.9 | 12 | 1 | 0.29 |

- **All conditions hold for both**: mean, median, p (1e-13 and 2e-11), both splits, all three kinds of task.
- Robust: without the five best and the five worst tables -3.5% and -2.5%. The largest gain is soybean (-78%), a small table with categories only, where the released guard of 100 rows shuts most columns out.
- Against CatBoost's defaults (a description): `obl_pairs` is level. `obl` is a little worse on the typical table (31 of 91 won, rank test p 0.003). Above 256 levels both are 1.1% worse than CatBoost.
- `obl_pairs` against `obl`: -1.1 [-1.8, -0.4], median 0, twice the time.
- Limits: 403 to 10,000 rows; learning rate 0.05 with early stopping for every library arm, which is not the constructor's default (100 rounds, rate 0.1, no early stopping); the times need `repleafgbm-native` 0.6.0.
- My guess was right: both pass, 6 to 8% and 2% better.
- What to do with it (new defaults, a named setting, nothing) is the user's decision.

### Decision of the user, 2026-12-28 19:20

A named setting in 1.16.0 (`from_preset("strong")` = `obl_pairs`), the constructor's defaults stay. New defaults would be 2.0.0 and are looked at again if the gain also holds without early stopping and above 10,000 rows. `two_column` waits for that too.

### df2: rules, 2026-12-28 19:22, before launch: does the gain hold for someone who sets nothing else?

- `arms_df2.py`: `shipped`, `obl`, `obl_pairs` with the constructor's own 100 rounds, rate 0.1, no early stopping. Everything else as df1b: 91 tables, splits 2 and 3, relabelled codes, the same library and Rust part.
- Read once, when all 182 cells are in: `verdict_df1.py b obl_pairs`, the same four conditions, with the `C_default` lines of df1b added because the script wants them. CatBoost had early stopping there, so that comparison says nothing about who is better. `obl` second, only if `obl_pairs` passes.
- These tables have been seen in df1b. This run asks about the way of fitting, not about new tables.
- **Pass**: the documents may say that the gain does not depend on early stopping, and the case for new defaults stands on one leg more. **Fail**: the documents say that the setting is for fits with early stopping.
- My guess: passes, 4 to 6% in the mean; the median nearer 1%, because 100 rounds are too few for the larger tables whatever the trees.

### df2 read by its rules, once, 2026-12-28 19:50: passes in the mean, but 100 rounds are too few for some tables

182 of 182 cells, no failed fit. `results_df2_s0.jsonl`, `verdict_df2.txt`; recomputed without the verdict code. Against `shipped`, all with 100 rounds, rate 0.1, no early stopping:

| arm | mean | median | won | worse by > 2% | time / `shipped` | up to 1,000 rows | 1,000 to 6,000 | above 6,000 |
|---|---|---|---|---|---|---|---|---|
| `obl_pairs` | -7.8 [-11.4, -3.9] | -3.4 | 75 of 91 | **8** | 1.48 | -14.6 | -8.6 | -1.3 |
| `obl` | -6.8 [-10.6, -3.0] | -3.0 | 70 of 91 | **9** | 0.74 | -14.2 | -7.2 | -0.6 |

- **All four conditions hold for both.** The conditions did not ask about single tables, and there the picture is worse than in df1b: mocap_hand_postures +111% (the loss doubles), parkinsons_telemonitoring +12%, employee_salaries +10%. With early stopping no table was more than 2% worse.
- **Cause: too few rounds.** With early stopping `obl_pairs` used about 1,900, 1,000, and 2,500 rounds on these three; the shipped linear leaves need fewer. mxmh (+7%) is the other case: there both sides fit too long.
- For everybody, 100 rounds at 0.1 cost 5 to 7% against 3,000 at 0.05 with early stopping.
- **What follows**: the documents say to use many rounds and early stopping with the preset, and give these numbers. The case for new defaults is weaker than the mean says: the trees cannot be changed alone, the number of rounds has to change with them.
- My guess was 4 to 6% and a median near 1%: too low for both. I did not foresee the tables that get much worse.
