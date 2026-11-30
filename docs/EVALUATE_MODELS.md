# evaluate-models

*Draft.* The main entry point: standardize, split, fit, cross-validate, ensemble, recalibrate, plot and
export. Every flag has `--help`; this page is the long form.

```bash
evaluate-models --targets 2D6 3A4                       # two of the scored targets
evaluate-models --input morgan                          # one representation
evaluate-models --input count_morgan rdkit --split butina --seed 0
evaluate-models --input all                             # every representation on its own, one table
evaluate-models --models ridge --input morgan --predictions-out results/validation/morgan.csv
evaluate-models --input morgan --unblinded              # also score on released test labels
```

Related pages: representations and models in [MODELS_AND_DESCRIPTORS.md](MODELS_AND_DESCRIPTORS.md),
cross-validation and stacking in [ENSEMBLING.md](ENSEMBLING.md), figures in [PLOTTING.md](PLOTTING.md),
run folders in [LOGGING.md](LOGGING.md), standardization modes in [ADDING_DATA.md](ADDING_DATA.md).

## Which dataset, which targets

There is no flag for which dataset is scored: the scored dataset spec names it and its target columns, and
`CHALLENGE_DATASET` points at another (see [ADDING_DATA.md](ADDING_DATA.md#the-scored-dataset)). `--targets` only narrows which of its
targets a run scores. It accepts a target's full column name, its shorthand (`CYP2D6` for
`CYP2D6_pIC50_direct_inhibition`), or any unambiguous tail of one (`2D6`); matching ignores case, and a
name that matches nothing is refused with the valid choices listed. One model is fitted per target, so
narrowing is a compute lever as well as a reporting one.


## Scoring a released test set

`--unblinded` adds a second table: every fitted model predicts the test molecules
(`data/test.csv`) and is scored against the released labels in `data/test_unblinded.csv`
(`data fetch test_unblinded`). Models are fit on the train split only, so these are
held-out numbers; the Train/Val column counts the scored test rows on the right. It takes
a dataset name or alias, a filename under `--data-dir`, or a path
(`--unblinded test_unblinded`, `--unblinded data/other.csv`), so any labelled set with the
same `Molecule_Name` and target columns can be scored.


## Predicting the blinded set

`--predict-blind` predicts the blinded molecules with every fitted model and writes one
`<run folder>/<model>_<input>_blind_predictions.csv` per (model, input). Models are fit on the train
split only.

## Exports

`--predictions-out` optionally saves one UTF-8 long-format CSV containing
validation predictions for every selected model, input set, and target — bare it writes
`predictions.csv` in the run folder, or pass a path. When blind-set
predictions are computed, via `--predict-blind` or `--plots train-test`, it also writes a
sibling `<stem>.blind.csv`, `molecule,target,model,input,split,seed,y_pred`, which
`plot-results` reads; `--predict-blind` separately writes one
`<run folder>/<model>_<input>_blind_predictions.csv` per model and input:

```text
smiles,target,model,input,split,seed,y_true,y_pred
```

`smiles` preserves the source `SMILES` string; `target` is the full target
column name and `model` is its registry name. Combined inputs use their ordered
names joined with ` + ` (for example, `count_morgan + rdkit`); `--input all`
produces separate groups. `split` records the executed strategy (`random`,
`scaffold`, `butina`, `blind_histogram`, or `analog_series`), and `seed` is the **split seed only**. This evaluator
does not use the pinned split column. With `--nseeds 1` models keep their own
default seeds; with `--nseeds N` they are seeded `--seed` to `--seed + N - 1`, but
the CSV still records only `--seed`. Record the command alongside exports, including
`--val-split`, `--butina-cutoff`, and the data source, which are not CSV columns.

Each model predicts validation once, and those exact values are scored and
exported. Non-finite feature values are first set to 0 (with a warning on stderr), then
`drop_nan_rows` drops rows with a non-finite label, selecting features, labels,
and SMILES together and retaining their order. Every surviving
row is saved, even if another representation drops that molecule. Duplicate
source SMILES within a `(model, input, target, split, seed)` group cause export
to fail with an explicit error before writing; rows are never deduplicated.
Repeated selections that duplicate the same group also fail. Without the flag,
evaluation retains its existing behavior, including duplicate rows.

Use ignored `results/` paths for generated CSVs. Missing parent directories are
created. Existing files are refused (exclusive creation, no overwrite or append).
Write errors report the destination and underlying error and exit unsuccessfully;
an I/O failure after creation can leave a partial file, which must be removed or
given a new destination before retrying. Cross-run SMILES inner joins and
prediction/residual correlations are a separate next task.
