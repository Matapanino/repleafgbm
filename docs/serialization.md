# Model Serialization

## Goals

- Fully reproduce predictions after `save_model` → `load_model`
  (`np.allclose`, tested).
- Survive future encoder types that carry binary weights (PyTorch state
  dicts), which is why the format is a **directory**, not a single JSON file.
- Stay diff-able and inspectable where possible (JSON for structure, npz for
  numeric payloads).

## Directory layout (format_version = 3 / 4 / 5 / 6 / 7 / 8 / 9)

```text
model_dir/
  model_config.json      # format_version, model_class, objective, hyperparameters
  tree_ensemble.json     # init_score, learning_rate, routing trees (flat arrays)
  leaf_params.npz        # tree_{i}_bias (n_leaves,), tree_{i}_weights (n_leaves, d_z)
  encoder_config.json    # encoder registry name + constructor config (absent for constant leaves)
  encoder_state.npz      # fitted encoder arrays (bin edges, means/scales, projection)
  feature_metadata.json  # feature names/types, categorical code maps, frequency maps (v4)
  summary.txt            # human-readable model summary; informational, never read back
```

What each file owns:

- **model_config.json** — everything needed to reconstruct the estimator
  object: class name (`RepLeafRegressor` / `RepLeafClassifier`), objective
  name, all `__init__` hyperparameters, plus subclass extras (e.g. the
  classifier's `classes_`; for `RepLeafSurvival` the baseline hazard and
  `linear_start_`, whose scores are added to those of the trees; with `time_varying` the baseline is
  `time_blocks_`, the hazard in each block of time). A `format_version` field is checked on load and
  mismatches are rejected explicitly.
- **tree_ensemble.json** — split features/thresholds, child indices, and
  per-node `missing_left` (v2; True routes NaN left — natively grown trees
  are all-True, extracted LightGBM routes carry learned directions), plus
  the early-stopping state (`best_iteration`, `best_score`; null when early
  stopping was not used). All grown trees are saved; prediction uses the
  first `best_iteration` trees. Thresholds are real values (bin boundaries
  resolved at save time), so prediction does not need the training-time
  binning. The stored `learning_rate` here is authoritative for prediction
  (model classes such as RouterExtractionRegressor have no learning-rate
  hyperparameter of their own). Multiclass ensembles (v5) additionally store
  `n_classes` and a per-class `init_score` list; trees are round-major
  (round r, class k at index `r * n_classes + k`) and `best_iteration`
  counts rounds. Multi-output regression ensembles (v6) instead store
  `n_outputs` and a per-output `init_score` list; there is one shared tree
  per round (vector leaves), so trees are stored sequentially as usual.
- **leaf_params.npz** — leaf biases and weight matrices. Constant leaves are
  zero-width weight rows, so one schema covers all leaf models. Linear-leaf
  models additionally store `tree_{i}_zmin` / `tree_{i}_zmax` (per-leaf
  embedding clip bounds, the Phase 7 extrapolation guard); the keys are
  optional on read — older directories load with clipping disabled, exactly
  reproducing their original predictions. Multi-output vector leaves (v6)
  store a 2-D `tree_{i}_bias` (n_leaves, n_outputs) and 3-D
  `tree_{i}_weights` (n_leaves, d_z, n_outputs); the clip bounds stay 2-D
  (n_leaves, d_z), shared across outputs.
- **encoder_config.json / encoder_state.npz** — split between constructor
  config (JSON) and fitted arrays (npz). A projection-wrapped encoder nests
  its base encoder's config and prefixes its state keys with `base__`.
  Routed and target-correlation encoders use the same recursive convention;
  models containing either write v8 so older readers fail clearly instead of
  misinterpreting an unknown nested encoder. Expert bundles recursively store
  every child plus its numerical-column subset and write v9.
- **feature_metadata.json** — the train-time `FeatureMetadata`; applied to
  prediction inputs so categorical codes and column order always match.
  `frequency_maps` (Phase 15 frequency encoding) is written only when used —
  that is the only v4 schema addition, so ordinal-only models keep writing
  format_version 3 and stay readable by older builds. Leaf-only column names
  are added only when used and cause the model to write v9.
- **summary.txt** — the output of `model.summary()`: class, objective, tree
  counts (with early-stopping state), leaf model + encoder, feature counts,
  key hyperparameters, and the top features by gain. Written for humans;
  the loader ignores it.

## Validation on load (Phase 15)

`load_model_dir` validates the schema up front instead of failing deep
inside prediction, with the offending file named in the error:

- required files exist (`tree_ensemble.json`, `leaf_params.npz`,
  `feature_metadata.json`; `encoder_state.npz` whenever
  `encoder_config.json` is present),
- required keys exist (`model_class` / `objective` / `config`;
  `init_score` / `learning_rate` / `trees`; encoder `name` / `config`),
- leaf parameters are cross-checked against the routing trees: every tree
  has its bias/weights arrays, row counts equal the tree's leaf count, and
  the extrapolation-guard bounds (`zmin`/`zmax`) come in pairs with the
  weight matrix's shape.

## Versioning policy

- `format_version` increments on any breaking layout change.
- Loaders reject unknown versions rather than guessing.
- Supported read versions: **1 through 12**. v1 directories lack
  `missing_left` (loaded with the all-True default those trees were trained
  under, covered by `test_format_v1_compat`); v1/v2 lack `left_categories`
  (categorical subset splits, v3; covered by `test_format_v2_compat`);
  v4 adds optional `frequency_maps` to feature_metadata.json and is only
  written when frequency encoding is used (covered by
  `test_frequency_encoded_roundtrip_is_version_4` /
  `test_ordinal_models_stay_version_3`); v5 adds multiclass ensembles
  (`n_classes` + vector `init_score`) and is only written for multiclass
  models (covered by `test_multiclass_models_write_format_v5` /
  `test_binary_models_keep_format_v3`); v6 adds multi-output regression
  ensembles (`n_outputs` + vector `init_score`, 2-D bias / 3-D weights) and
  is only written for multi-output models (covered by
  `test_save_load_roundtrip` in tests/test_multioutput.py) and for `RepLeafSurvival` with
  `time_varying`, whose leaves hold a value for each of the two scores (objective
  `cox_time_varying`; covered by tests/test_survival_time_varying.py).
  v7 adds optional robust-target location/scale arrays. v8 identifies models
  containing the recursive `column_subset` or `target_correlation` encoder
  config. v9 adds leaf-only metadata and the recursive expert bundle. v10 adds
  an optional per-tree `split_pairs` entry (operation, two raw feature indices,
  and weights for each derived split column; covered by
  tests/test_pair_growth.py). v11 adds `linear_terms.npz`, the lines fitted before
  the trees (round, column, kind of score, slope, and center of every step, and the bin
  thresholds and scores of the columns they use; covered by
  tests/test_linear_steps.py). v12 is a directory of another kind: `RepLeafSurvival`
  with `n_folds` writes one ordinary model directory per fold model (`fold_0/`,
  `fold_1/`, ...), `model_config.json` with the common baseline, and `summary.txt`
  (covered by tests/test_survival_estimator.py). Models using none of these retain
  their older written version.
- Custom (callable) eval metrics are stored by name only; a reloaded model
  must be handed the metric object again before refitting with eval sets.
- Additive estimator controls such as `subsample`, `subsample_freq`, and
  `colsample_bytree` live in `model_config.json` and do not change the layout;
  older configs load with their disabled defaults.

## Future extensions (not implemented)

- `encoder_state.pt` for PyTorch encoders (the encoder entry in
  `model_config.json` will record which state file format is used).
- Compiled/compact prediction format (flat buffers) for the native backend.
- Optional single-file archive (`.repleaf` zip of the directory) for
  distribution convenience.
- Storing training history (`evals_result_`) alongside the model.
