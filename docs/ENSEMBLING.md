# Ensembling

*Draft.*

`evaluate-models` ensembles across folds, seeds, models and inputs. Everything below needs `--nfolds`
except plain averaging.

```bash
evaluate-models --models ridge random_forest lightgbm --input morgan --input rdkit \
    --nfolds 5 --cv-split scaffold --nseeds 3 --ensemble nnls \
    --folds-out results/folds_scaffold5.csv
```

- `--nfolds N`, `--cv-split random|scaffold|butina`: k-fold CV on the training
  split; `--folds-out` saves each training molecule's fold to a new CSV.
- `--nseeds N`: seed averaging per model (models without `random_state` train once).
- `--ensemble average|min|max|nnls|caruana|ridgecv|elasticnetcv`: how models are combined into
  an `ensemble[...]` row. `caruana` is greedy selection with replacement
  (nonnegative weights summing to one, no intercept). The stackers learn per-target weights from out-of-fold
  predictions (`ridgecv` and `elasticnetcv` need `--nfolds >= 3`), print the
  weights, shares, intercept and chosen hyperparameters, and score the stack
  with leave-one-fold-out refits. Models are still averaged over folds and seeds.
- With several input sets (`--input` repeated), each target also gets an
  `all inputs` ensemble over every (model, input) pair; `--no-input-ensemble`
  turns that off.
- `--cv-filter r2 RAE`: before ensembling, drop models whose out-of-fold R² is below
  0.15 and models whose validation RAE is more than 2x their out-of-fold RAE
  (the leakage check). If none pass, all are kept with a warning. This is the
  default with `--nfolds`; `--cv-filter none` disables it.
- Models whose validation predictions correlate above 0.95 (Pearson, complete
  linkage) are averaged into one before ensembling; `--no-cv-deduplication`
  disables this. It runs after the filters.
- `--affine-recalibration`: recalibrate every model and ensemble row with
  `y = slope * prediction + intercept` (Platt-style linear recalibration; the
  calibration slope/intercept of Steyerberg et al. 2010, fit-on-held-out as in
  Kuleshov et al. 2018). The least-squares map is fitted on the out-of-fold
  predictions only and applied once to the validation and blind rows; the CV
  metrics use a map fitted on the other folds, so they stay honest. Slopes and
  intercepts are printed in an `Affine recalibration` table. Plain `--nfolds`.
  Every model then appears twice in the result tables, once under its own name
  for the unadjusted predictions and once as `<model> [affine]`, so the
  adjustment can be read off directly; everything a run exports (predictions,
  plots, blind predictions) uses the recalibrated one.
  An `affine` plot is drawn per target and model, showing the out-of-fold
  predictions before and after the map with each cloud's trend line; it can also
  be asked for on its own with `--plots affine`, which fits the map for the plot
  without applying it to the scores. Both need `--nfolds`.
  The maps are also written to `affine.csv` in the run folder, one row per
  (target, model, input) with the `split`, `seed` and `n_oof` they were fitted
  under. A small `n_oof` means a noisy slope. `--affine-out <path>` writes them
  somewhere else instead; either way an existing file is never overwritten.
- `--center-spread moments.csv`: recentre and rescale every prediction set onto a
  target mean and standard deviation per target, read from a CSV with the columns
  `target,mean,std` (`3A4` or the full target column name; a CSV written before the
  rename, whose first column is headed `isoform`, is still accepted). Each set is mapped so it
  carries exactly that mean and spread, with the cross-validation folds sharing the
  pooled out-of-fold scaling; the transformed predictions are what the run exports, and
  each model is also scored untransformed as a comparison row. Being monotone, it leaves
  Spearman and Kendall untouched. It cannot be combined with `--affine-recalibration`:
  moment matching sets the mean and spread outright, so the affine map's effect on them
  is overwritten. For squared error it is the worse of the two unless the supplied
  numbers are genuinely better than what the training labels imply — see
  `src/models/center_spread.py` for why.
- `--nn-uncertainty-scaling`: shrink each prediction toward the per-target training
  mean by how well the molecule is supported by its nearest training neighbours,
  `p' = prior + alpha(support) * (p - prior)`. Needs `--nfolds`, since the curve is
  fitted on out-of-fold predictions. Every model appears twice, once unshrunk and once
  as `<model> [nn-shrunk]`. **It does not improve the metric on the CYP challenge data, and
  the flag is off by default for that reason** — see
  [NEIGHBOUR_SUPPORT.md](NEIGHBOUR_SUPPORT.md) before using it; the behaviour on any other challenge is unmeasured. The threshold
  mode steps at `--nn-support-cutoff` (default 0.25, a value calibrated on CYP).
  Two CSVs land in the run folder whenever the flag is on, and nothing is written when it is
  off: `nn_support.csv`, the per-target, per-split summary (`target, split, n, cutoff,
  flagged, flagged_pct, unsupported_rule, unsupported_rule_pct`, plus the support
  distribution's `min, q05, q25, median, q75, max, mean`), and `nn_support_molecules.csv`
  beside it, one row per scored molecule per (target, model, input): `molecule, smiles,
  target, split, model, input, support, cutoff, flagged, alpha, nn_similarity, nn_id,
  y_true, prediction_raw, prediction_shrunk`. The molecule and SMILES column names are read
  from the scored dataset's spec rather than hardcoded. *Every* scored molecule is written,
  not only the flagged ones, with a boolean `flagged` column — so the file doubles as the
  support distribution in raw form, and an unflagged row is what makes a flagged one
  interpretable beside it. `nn_similarity` and `nn_id` name the nearest training neighbour
  that was actually *available* to that molecule (its own fold's pool for a training row, the
  whole training split for a validation or blind one), so "flagged, nearest neighbour is
  OCNT-1685194 at 0.27" is a claim someone can go and check. `--nn-support-report PATH` writes
  the pair somewhere else; `--no-nn-support-report` writes neither.
- Every filter and deduplication decision is logged to stderr and summarised in an
  `ensemble filters` table with each model's scores, kept/dropped status and cluster.

Stackers are fitted only on out-of-fold predictions, never on predictions the base
models saw in training. Validation informs selection, so validation metrics are
development results.

Feature models do not use auxiliary target columns, but can use embeddings from auxiliary-trained
checkpoints (`chemprop[...]`, `unimol[...]`, `atom_jepa[...]`, `atom_jepa_bio[...]` inputs). Checkpoints
must not have been trained on held-out labels. Record their resolved paths and hashes, keep weights
immutable, and use fresh caches when changing them.
