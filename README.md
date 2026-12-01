# Selenocysteine

A framework for faster iteration on small molecule property blind challenges.

Manage datasets with multiple targets natively (isoforms, assays, auxiliary heads), train models on
different splits, cache every representation, fine-tune and ensemble foundation models, pull a Hugging
Face leaderboard and its contestants' method reports, and log every run so any number here can be
reproduced. Adding a dataset, a representation or a model is one file each.

The `main` branch ships no datasets. Each challenge it has been pointed at lives on its own branch,
as a worked example of how to get started:

- **CYP inhibition**: [`example/cyp`](https://github.com/dschlesinger/selenocysteine/tree/example/cyp)
- **PXR induction**: [`example/pxr`](https://github.com/dschlesinger/selenocysteine/tree/example/pxr)
- **ExpansionRx**: [`example/expansionrx`](https://github.com/dschlesinger/selenocysteine/tree/example/expansionrx)

## Setup

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -e .   # installs requirements.txt and registers the CLI entry points
```

## Getting the data

`dataset_defs/` ships **empty**: the framework carries no challenge. A dataset is one file carrying its own
download and parse step, dropped into `src/selenocysteine/data_tools/dataset_defs/` or any package named in
`$DATASET_DEFS`. The `example/cyp`, `example/pxr` and `example/expansionrx` branches each add one
challenge's definitions and are the worked examples to copy. See [docs/ADDING_DATA.md](docs/ADDING_DATA.md).

```bash
se data list                  # every known dataset, status, rows, size, what it trains as
se data fetch NAME            # fetch and derive it (or `all`); --redownload goes back to the source
se data remove NAME           # delete the downloaded files, not the definition
se data alias NAME ALIAS      # short alias, stored in data-alias.csv
```

## Looking at the chemistry

```bash
se data explore test          # Butina clusters, their medoids, and what separates them
                           # plus, where the table has labels, whether neighbours' labels transfer
se data compare train test    # separability, distance, overlap, coverage and the features behind them
```

More in [docs/DATA_EXPLORATION.md](docs/DATA_EXPLORATION.md).

## Training models

`se run` is the main entry point: standardization, splitting, cross-validation, ensembling,
recalibration and export. Representations and models are listed in
[docs/MODELS_AND_DESCRIPTORS.md](docs/MODELS_AND_DESCRIPTORS.md); every flag is in
[docs/RUN.md](docs/RUN.md).

```bash
se run                                          # RDKit descriptors, xgboost
se run --input morgan --models xgboost lightgbm # two models on one representation
se run --input morgan --input rdkit --models xgboost   # morgan vs rdkit, separate tables
se run --input morgan rdkit --models xgboost    # one model given both, hstacked
se run --split butina                           # a different validation split
```

## Foundation models

```bash
se fm list                                          # every model: weights on disk, embedding coverage, fine-tunes
se fm training-runs                                 # every training run: what it was given, its alias, its weights
se fm train --model chemeleon --datasets challenge  # fine-tune on exactly the datasets you list
se fm embed --model unimol                          # embed train+test, cached per molecule
se fm alias results/unimol/best/model_0.pth run7    # name a weights path, usable as unimol[run7]
```

More in [docs/FOUNDATION_MODELS.md](docs/FOUNDATION_MODELS.md).

## The feature cache

Every representation is cached per molecule, so a molecule is featurized once across every split, seed
and model.

```bash
se rep list                   # what is cached, and how complete
se rep embed chemeleon morgan # fill the cache (or `all`)
se rep stats all              # score the embeddings: probe R2, neighbour recall, rank, roughness, shift
```

More in [docs/MODELS_AND_DESCRIPTORS.md](docs/MODELS_AND_DESCRIPTORS.md).

## Ensembling

```bash
se run --input rdkit --input morgan --models xgboost tabpfn --nfolds 3 --ensemble nnls
```

Stackers, filters, deduplication and recalibration: [docs/ENSEMBLING.md](docs/ENSEMBLING.md).

## Plots

```bash
se run --plots train-test heldout-skew --plots-terminal
se plot predictions.csv                     # redraw from a saved export
```

More in [docs/PLOTTING.md](docs/PLOTTING.md).

## Predicting the blinded set

```bash
se run --predict-blind        # one CSV per (model, input) in the run folder
se run --unblinded            # score against released labels once they exist
```

## Leaderboard

Once submissions are live, snapshot the leaderboard and pull every linked method report and repo:

```bash
se leaderboard download
se leaderboard scrape --fetch
```

More in [docs/LEADERBOARD.md](docs/LEADERBOARD.md).

## Logging

Every `se run` and `se fm train` run gets its own folder under `results/runs/` holding its command,
git commit, log, tables and exports.

```bash
se logs list
se logs show RUN_ID
```

More in [docs/LOGGING.md](docs/LOGGING.md).

## Cluster jobs

`.qsub` wrappers in `scripts/` forward every argument to the CLI command they wrap:

```bash
qsub scripts/run.qsub --input rdkit --models tabpfn
qsub scripts/fm.qsub train --model chemeleon --datasets challenge pubchem:CYP1A2
qsub scripts/fm.qsub embed --model unimol
qsub scripts/rep.qsub embed chemeleon monroe
```

## .env

Paths default to this repo. Set them elsewhere — an external drive, say — by copying `.env.example` to
`.env`. A shell variable beats the file, and a flag such as `--data-dir` beats both.
**All fine-tuned weights go under `RESULTS_FOLDER`, which grows fast.**

```bash
DATA_FOLDER=/external/selenocysteine/data
FEATURE_FOLDER=/external/selenocysteine/data/features
RESULTS_FOLDER=/external/selenocysteine/results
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

## A note on test cases

They were removed. Claude deemed them necessary but upon further inspection they were worse than useless.
