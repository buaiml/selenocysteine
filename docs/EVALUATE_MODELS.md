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
run folders in [LOGGING.md](LOGGING.md), the scored dataset and dataset specs in
[ADDING_DATA.md](ADDING_DATA.md).

## Which dataset, which targets

There is no flag for which dataset is scored: the scored dataset spec names it and its target columns, and
`CHALLENGE_DATASET` points at another (see [ADDING_DATA.md](ADDING_DATA.md#the-scored-dataset)). `--targets` only narrows which of its
targets a run scores. It accepts a target's full column name, its shorthand (`CYP2D6` for
`CYP2D6_pIC50_direct_inhibition`), or any unambiguous tail of one (`2D6`); matching ignores case, and a
name that matches nothing is refused with the valid choices listed. One model is fitted per target, so
narrowing is a compute lever as well as a reporting one.


## Splits

`data_tools.load.load_data` supports `random`, `scaffold` (Bemis-Murcko), `butina` (Tanimoto cluster),
`blind_histogram` and `analog_series` train/val splits; `evaluate-models` exposes them as `--split` and
`--seed`. `blind_histogram` makes the validation slice match the nearest-neighbour similarity distribution
of the blinded set; `analog_series` holds out analogues of the most potent compounds while keeping those
parents in train, reproducing how the CYP blind set was built. Both need the blinded file present.

`blind_histogram` holds out 75% novel scaffolds rather than 100%, so it scores lower than `scaffold` and
is not comparable to it: it says how much the pinned split understates performance, it is not a reporting
axis. Measured here with `evaluate-models` over three feature models, the shift averaged -0.0134 (range
-0.0095 to -0.0204) and the model ranking did not change. That measurement is this evaluator's; it says
nothing about a fine-tuned encoder under `fm train --split-strategy blind_histogram`.

## Hyperparameters

A model name carries its own arguments: `name[key=value, ...]`, or `name(key=value, ...)` where the shell
is quoted. Square brackets exist because parentheses need quoting and brackets do not.

```bash
evaluate-models --models xgboost[max_depth=8,learning_rate=0.03]
evaluate-models --models "ridge(alpha=10, loss=huber)" lightgbm[num_leaves=64]
evaluate-models --models knn[metric=tanimoto,n_neighbors=5] --input morgan
evaluate-models --models tabpfn[pca=None,device=cpu]
```

Inputs use the same shape where they take options at all: `nn_features[space=rdkit,k=10,power=2]`, and
the weights specs `chemprop[ALIAS]`, `unimol[/path/model_0.pth]`, `atom_jepa[/path/encoder.pt]`.

What the parser does with a value (`models/hyperparams.py`):

- **A tunable argument is coerced through the model's `search_space`.** An `Int` refuses `max_depth=3.5`,
  a `Float` takes anything numeric, and a `Categorical` refuses a value that is not one of its choices and
  says which they are. Some parameters also accept a named special — `max_depth=None`,
  `n_estimators=auto` — and some accept extra spellings: `ridge[loss=hinge]` is
  `epsilon_insensitive`, `knn[metric=tanimoto]` is `jaccard`.
- **Any other constructor argument** (`random_state`, `device`, `n_jobs`, `model_path`, `pca`) is read as
  a Python literal, falling back to the string: `pca=None` is `None`, `device=cpu` stays `"cpu"`.
- **An argument the constructor does not take is an error** naming the argument and listing what is
  accepted, rather than being silently dropped.

The search ranges are where a search would look, not a fence: a value given by name may sit outside them.
Choices are strict either way. Per-model arguments and their ranges are tabled in
[MODELS_AND_DESCRIPTORS.md](MODELS_AND_DESCRIPTORS.md#what-each-model-takes).

A model named with arguments reports under a name that carries them — `ridge(alpha=10, loss=huber)` — in
the result tables and the exported CSVs (the run folder keeps the string as you typed it), so two settings
of one model can sit in the same run and stay distinguishable:

```bash
evaluate-models --models xgboost xgboost[max_depth=3] xgboost[max_depth=12] --input rdkit --nfolds 5
```

Arguments the evaluator sets itself still win: `--nseeds` overrides `random_state` per seed, so seeding is
a property of the run rather than of the name.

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

## Structural identity

Sources spell the same molecule differently (salt vs free base, explicit vs implicit stereo), so raw
SMILES comparison under-reports overlap. External sources are joined, and every overlap measurement
keyed, on the **InChIKey connectivity block** (first 14 characters), invariant to stereochemistry,
protonation and isotope labelling. In-house sources (the same molecules) collapse on the full InChIKey so
stereoisomers stay distinct. See `data_tools.standardize`.

## Standardization before featurization

Identity keys decide which rows are the same molecule; they do not change the string a featurizer sees.
That is `data_tools.standardization`, and every dataset passes through it before featurization — the
cached representations (`data_tools.inputs.featurize`) and the merged table the graph backends read SMILES
off (`models.training.common.merge_stage`) alike. Without it, the same molecule spelled two ways in train
and blind gets two cache rows and two different feature vectors.

`--standardization` picks the mode on `evaluate-models`, `foundation-model train`, `representations` and
the other `foundation-model` subcommands:

| Mode | What it does |
| --- | --- |
| `none` | The SMILES reaches the featurizer exactly as written. |
| `normal` (default) | Largest fragment by string length, then RDKit canonical SMILES. What the project has always done, so it is the behaviour every recorded result was produced under. |
| `advanced` | `rdMolStandardize` Cleanup → FragmentParent → Uncharger, then canonical SMILES: normalizes functional groups, takes the parent by molecular weight, neutralizes charges. |
| `tautomer` | `advanced` plus `TautomerEnumerator.Canonicalize`, so a tautomer family collapses to one representative. Slowest. |

The modes differ on salts and charge states. `CCO.[Na+]` standardizes to `[Na+]` under `normal`, because
the longest *string* component wins, and to `CCO` under `advanced`, which picks by weight. `CC(=O)[O-]`
keeps its charge under `normal` and becomes `CC(=O)O` under `advanced`. `Oc1ccccn1` and `O=c1cccc[nH]1`
stay apart under `advanced` and both become `O=c1cccc[nH]1` under `tautomer`.

`tautomer` sets `SetRemoveSp3Stereo(False)` and `SetRemoveBondStereo(False)` against RDKit's defaults,
which otherwise strip stereo wherever a transform *could* reach it — enough to flatten methotrexate's
alpha carbon and diethylstilbestrol's double bond. Four molecules in train+test still lose stereo because
a transform genuinely moves that centre: two mifepristone-type steroids whose enone tautomerizes across
the ring fusion, a rapamycin-type macrolide whose ketone enolizes, and vitamin K, which aromatizes to the
hydroquinone. RDKit's scoring function likes aromatic rings, and that is where its canonical tautomer is
least chemically convincing.

Measured on train+test (5,655 molecules): `tautomer` takes about 40 s against 7 s for `advanced`, rewrites
363 of them relative to `advanced`, and merges **no** two molecules — every one already had a distinct
canonical tautomer. On a 4,000-row sample of the PubChem AID1851 auxiliary data it raised exact string
matches to the challenge from 21 to 22. Its value here is representational consistency, not deduplication:
the identity keys already run through InChI, whose mobile-H layer merges most tautomers before the join.
Treat it as something to A/B, not an obvious win.

The feature cache is content-addressed by the standardized SMILES, so switching mode recomputes rather
than reusing. Nothing has to be invalidated by hand, but a mode change does mean an embedding run. A
molecule RDKit cannot parse is passed through unchanged rather than dropped, so it fails where it always
did.

Adding a mode is one entry in `_MODES` in `data_tools/standardization.py`; the CLIs read their choices
from that registry.
