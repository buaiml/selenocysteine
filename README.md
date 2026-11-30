# Felina

A framework for faster iteration on small molecule property blind challenges.

Manage datasets with multiple targets natively (isoforms, assays, auxiliary heads), train models on
different splits, cache every representation, fine-tune and ensemble foundation models, pull a Hugging
Face leaderboard and its contestants' method reports, and log every run so any number here can be
reproduced. Adding a dataset, a representation or a model is one file each.

Challenges it has been pointed at: **CYP inhibition** (the dataset currently scored), **PXR induction**
(`src/data_tools/dataset_defs/pxr/`), **ExpansionRx** (`dataset_defs/metabolism/expansionrx.py`).

## Setup

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -e .   # installs requirements.txt and registers the CLI entry points
```

## Getting the data

Every dataset is one file under `src/data_tools/dataset_defs/` carrying its own download and parse step —
no manual effort, nothing else to edit. `ls src/data_tools/dataset_defs` to see them. To add your own, see
[docs/ADDING_DATA.md](docs/ADDING_DATA.md).

```bash
data list                  # every known dataset, status, rows, size, what it trains as
data fetch NAME            # fetch and derive it (or `all`); --redownload goes back to the source
data remove NAME           # delete the downloaded files, not the definition
data alias NAME ALIAS      # short alias, stored in data-alias.csv
```

## Looking at the chemistry

```bash
data explore test          # Butina clusters, their medoids, and what separates them
                           # plus, where the table has labels, whether neighbours' labels transfer
data compare train test    # separability, distance, overlap, coverage and the features behind them
```

More in [docs/DATA_EXPLORATION.md](docs/DATA_EXPLORATION.md).

## Training models

`evaluate-models` is the main entry point: standardization, splitting, cross-validation, ensembling,
recalibration and export. Representations and models are listed in
[docs/MODELS_AND_DESCRIPTORS.md](docs/MODELS_AND_DESCRIPTORS.md); every flag is in
[docs/EVALUATE_MODELS.md](docs/EVALUATE_MODELS.md).

```bash
evaluate-models                                          # RDKit descriptors, xgboost
evaluate-models --input morgan --models xgboost lightgbm # two models on one representation
evaluate-models --input morgan --input rdkit --models xgboost   # morgan vs rdkit, separate tables
evaluate-models --input morgan rdkit --models xgboost    # one model given both, hstacked
evaluate-models --split butina                           # a different validation split
```

## Foundation models

```bash
fm avail                                         # weights on disk, embedding coverage, fine-tunes
fm train --model chemeleon --datasets challenge  # fine-tune on exactly the datasets you list
fm embed --model unimol                          # embed train+test, cached per molecule
```

More in [docs/FOUNDATION_MODELS.md](docs/FOUNDATION_MODELS.md).

## Ensembling

```bash
evaluate-models --input rdkit --input morgan --models xgboost tabpfn --nfolds 3 --ensemble nnls
```

Stackers, filters, deduplication and recalibration: [docs/ENSEMBLING.md](docs/ENSEMBLING.md).

## Plots

```bash
evaluate-models --plots train-test heldout-skew --plots-terminal
plot-results predictions.csv                     # redraw from a saved export
```

More in [docs/PLOTTING.md](docs/PLOTTING.md).

## Predicting the blinded set

```bash
evaluate-models --predict-blind        # one CSV per (model, input) in the run folder
evaluate-models --unblinded            # score against released labels once they exist
```

## Leaderboard

Once submissions are live, snapshot the leaderboard and pull every linked method report and repo:

```bash
download-leaderboard
leaderboard-lit --fetch
```

More in [docs/LEADERBOARD.md](docs/LEADERBOARD.md).

## Logging

Every `evaluate-models` and `fm train` run gets its own folder under `results/runs/` holding its command,
git commit, log, tables and exports.

```bash
list-runs
list-runs RUN_ID
```

More in [docs/LOGGING.md](docs/LOGGING.md).

## Cluster jobs

`.qsub` wrappers in `scripts/` forward every argument to the CLI command they wrap:

```bash
qsub scripts/evaluate_models.qsub --input rdkit --models tabpfn
qsub scripts/train_model.qsub --model chemeleon --datasets challenge pubchem:CYP1A2
qsub scripts/foundation_representations.qsub --model unimol
```

## .env

Paths default to this repo. Set them elsewhere — an external drive, say — by copying `.env.example` to
`.env`. A shell variable beats the file, and a flag such as `--data-dir` beats both.
**All fine-tuned weights go under `RESULTS_FOLDER`, which grows fast.**

```bash
DATA_FOLDER=/external/felina/data
FEATURE_FOLDER=/external/felina/data/features
RESULTS_FOLDER=/external/felina/results
CHALLENGE_URL=openadmet/cyp-challenge
# HF_TOKEN=...   # faster model downloads
```

## Acknowledgements

`cyp_mech_v1` is ported from the Lizard Wizard Gizzard team's open-code submission
([doctawho42/CYPChallenge](https://github.com/doctawho42/CYPChallenge), MIT, commit `bf018b8`), and
`nn_features` takes the nearest-neighbour label-transfer idea from Jackson Burns'
([JacksonBurns/cyp-challenge](https://github.com/JacksonBurns/cyp-challenge), commit `4e06e9b`).
`THIRD_PARTY_NOTICES.md` lists those, the pretrained weights this project downloads and their licenses,
the published methods implemented here, and the literature behind the pharmacophore block.
