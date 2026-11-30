# Foundation models

*Draft.*

`foundation-model` (short: `fm`) gathers everything about the foundation models in one place: what weights
are on disk, what is embedded, what has been fine-tuned, and how to train more.

## Inventory and embedding

```bash
fm avail                                   # every model: pretrained weights on disk (size), train+test embedding coverage, fine-tunes (count, size)
fm finetunes                               # fine-tuned weights on this machine: alias, size, train+test embedding coverage, path
fm finetunes --models unimol chemeleon     # only these models' fine-tunes
fm embed                                   # embed train+test with every pretrained encoder and every fine-tune
fm embed --model unimol                    # Uni-Mol's pretrained encoder and every Uni-Mol fine-tune
fm embed --model unimol --only pretrained  # just the pretrained encoder (--only finetuned: just the fine-tunes)
fm embed --model challenge_0 --dataset tdc_hlm   # one fine-tune (by alias), on another dataset
fm train --model chemeleon --datasets challenge  # see Training, below
```

The models are `chemprop` (no pretrained weights), `chemeleon`, `unimol`, `atom_jepa`, `atom_jepa_bio` and
`monroe` (embedding only, no fine-tuning). Fine-tunes are found in the `fm train` run folders
(`results/runs/<id>__train__model=<model>_.../`) and in the older per-model homes (`results/chemprop/`,
`results/unimol/`, ...). Each gets an alias saved in `foundation-path-alias.csv`, usable as `chemprop[ALIAS]`,
`unimol[ALIAS]` or `atom_jepa[ALIAS]` wherever an input is accepted. When the terminal is too narrow for the weights
path, `fm finetunes` leaves it out and the alias stands in for it (`--paths` always shows it, `--no-paths` never does).
`fm embed --dataset` takes dataset names, aliases or CSV paths (default: the challenge train and test sets) and only
computes molecules that are not cached yet. On SCC, `scripts/foundation_representations.qsub` runs `fm embed` with
any arguments you pass it.

## Training

`foundation-model train` (or `fm train`) trains any supported model on exactly the datasets you list.
Pick the model with `--model`:

| `--model` | What it trains |
|---|---|
| `chemprop` | Chemprop D-MPNN from scratch |
| `chemeleon` | Chemprop started from the CheMeleon foundation weights |
| `unimol` | Uni-Mol fine-tuned (needs `unimol_tools`; uses the GPU if available, `--cpu` to force CPU) |
| `atom_jepa` | Atom-JEPA `molecules` encoder fine-tuned with an MLP head (needs `atom-jepa`; GPU recommended) |
| `atom_jepa_bio` | same, started from the Atom-JEPA-Bio encoder (`molecules` continued on PCBA bioassays) |

```bash
fm train --list-datasets                     # selectable sources
fm train --model chemprop --datasets challenge tdc_hlm pubchem:CYP1A2 bindingdb:CYP1A2,CYP2C8 --loss-function mae
fm train --model chemeleon --datasets challenge pubchem:CYP1A2
fm train --model unimol --datasets challenge pubchem:CYP1A2 --learning-rate 2e-4
# configs x learning rates x seeds: repeat --datasets, add --n-seeds N (or --seeds 0 1 2) and, for unimol, several
# --learning-rate values; one model per combination
fm train --model unimol --n-seeds 3 --learning-rate 1e-2 1e-3 1e-4 \
    --datasets challenge \
    --datasets challenge pubchem:CYP1A2 bindingdb:CYP2C8 \
    --datasets pubchem:CYP1A2 bindingdb:CYP2C8
# pretrain on stability, then train on the ADMET data plus auxiliary heads (chemprop/chemeleon)
fm train --model chemprop --stage tdc_hlm tdc_rlm --stage challenge pubchem:CYP1A2
# same thing, with per-stage settings and an encoder-size sweep
fm train --model chemprop --pretrain tdc_hlm --finetune challenge pubchem:CYP1A2 \
    --stage-epochs 30 50 --stage-freeze-epochs 0 5 --stage-lr-warmup-shape linear cosine \
    --stage-loss mae huber --huber-delta 0.5 --hidden-dims 300 600 --mpn-dropouts 0 0.1
```

`--datasets` takes any name from `fm train --list-datasets` (`challenge`, `pubchem`,
`bindingdb`, `tdi`, `tdc_hlm`, ...), as a bare `NAME` or `NAME:TARGET,TARGET`; heads are named
`{target}-{source}`. Only what you list is trained on: `--datasets challenge` is the
challenge labels alone, `--datasets challenge pubchem` is both, and `--datasets pubchem`
is the auxiliary data alone. Each head keeps its own scale and missing labels are masked in
the loss.

### What "the challenge data is still loaded" means

The scored dataset's table is read on every run (`merge_stage` always merges it in), with its label
columns, because those columns are load-bearing twice over before any training happens:

- **They decide the split.** `assign_splits` holds out only molecules carrying at least one scored label;
  every auxiliary-only molecule is forced to `train`. Drop the scored columns and there is no pinned
  `val` to hold out, and no way to reproduce the split every recorded result is reported against.
- **They are the grade.** The val split is scored against them at the end of the run.

The merge itself is a union, not a filter: in-house sources join on `Molecule_Name` and external ones on
the InChIKey connectivity block, both with a full join, so an auxiliary molecule the challenge has never
seen keeps its row (and is forced to `train`). Rows whose skeleton is in the blind set are dropped
outright. Loading is not training.

**A molecule measured in both places is one row, and that is what keeps the split honest.** The join is on
identity, not on spelling, so an auxiliary measurement of a challenge molecule lands in that molecule's
row rather than beside it. Three things follow:

- It carries a scored label, so it is eligible for `val` like any other challenge molecule.
- If it lands in `val`, **neither** of its labels trains: training rows are `split == "train"` only, so its
  auxiliary label sits out too. The auxiliary data cannot smuggle a validation molecule into training
  under another assay's name.
- If it lands in `train`, both labels train, each through its own head.

Every merge prints the overlap it found, so the size of that intersection is never a guess:

```text
in-house (4905) n pubchem_aid1851 (17143) = 331 shared  [6.75% of in-house, 1.93% of pubchem_aid1851]
``` Which labels enter the loss is decided separately, by whether
`challenge` is in the config:

| `--datasets` | Heads built and trained | Where the gradient comes from | How the scored targets are graded |
|---|---|---|---|
| `challenge ...` | the scored heads, plus any auxiliary ones listed | challenge labels and auxiliary labels | each scored head scores itself |
| auxiliary only (`pubchem:CYP1A2`) | auxiliary heads only — **no scored head exists**, not even a final layer | auxiliary labels only | each scored head is scored by the same-target auxiliary head, printed as `scoring CYP1A2-Direct with CYP1A2-PubChem` |

So with no `challenge` in the config, no challenge label is ever differentiated through: there is no
output unit for it to attach to. `--target-columns` naming a scored head in that case is an error
(`--target-columns lists challenge heads but the config does not include challenge`), and a config that
selects nothing at all is refused rather than silently trained on the challenge.

The challenge labels are still *read* after training, on the pinned val split, to score the run — the
usual use of a validation label. Two consequences worth stating plainly:

- Grading a scored target by an auxiliary head compares predictions made on one assay's scale against
  another assay's labels, so that RMSE carries a cross-assay calibration offset and is a ranking signal,
  not a number comparable with a run that trained the scored head.
- A challenge *molecule* can still appear in the training rows of an auxiliary-only run, when that same
  molecule also carries an auxiliary label: training rows are the pinned-train molecules with at least one
  **selected** label. Its challenge label is not what the model sees; the other assay's measurement of it
  is. Nothing from the pinned val split trains in either case. With several runs, outputs go to
`<output-dir>/<config>/seed<N>` (default `results/chemprop/`, `results/chemprop/chemeleon/`, `results/unimol/`, `results/atom_jepa/` or `results/atom_jepa_bio/`). Shared flags:
`--target-columns`, `--split-strategy`, `--split-seed`, `--epochs`, `--seed`,
`--output-dir`.

`atom_jepa` and `atom_jepa_bio` early-stop whichever datasets are listed: the labelled training
molecules are split by scaffold into a fit set and a holdout (`--holdout-frac`, default 0.1),
training stops after `--patience` epochs (default 5) without a better holdout masked MAE, and the best
epoch's weights are kept. The pinned challenge val split is only scored, never used to pick the epoch.
Other flags: `--learning-rate` (swept like seeds), `--head-lr-mult`, `--batch-size`, `--workers`
(conformer generation). Each run writes `encoder.pt` (an `atom_jepa[...]` / `atom_jepa_bio[...]` input)
and `head.pt` under `<config>/lr_<lr>_seed_<N>/`.

Chemprop training options (`src/models/chemprop_ext.py` patches them into
`chemprop train`; `fm train` runs chemprop through it):

| Flag | Effect |
|---|---|
| `--pretrain A B [--pretrain C] --finetune X Y` | Pretrain stages, then the evaluated final stage (shorthand for repeated `--stage`) |
| `--stage-epochs`, `--stage-warmup-epochs`, `--stage-max-lr`, `--stage-lr-warmup-shape`, `--stage-lr-decay`, `--stage-freeze-epochs`, `--stage-loss` | Per-stage values, one per stage or one for all |
| `--loss-function huber --huber-delta D` | Huber loss; `D` in pIC50 units |
| `--label-noise S`, `--label-shrink A` | Training-only target smoothing: Gaussian jitter, or pull toward the batch mean per head |
| `--lr-warmup-shape linear\|cosine\|exp\|none`, `--lr-decay exp\|cosine\|linear\|constant` | Learning-rate schedule shape (chemprop's `--warmup-epochs`, `--init-lr`, `--max-lr`, `--final-lr` still apply) |
| `--freeze-epochs N` | Keep the message-passing encoder frozen for the first `N` epochs |
| `--mpn-dropout P`, `--ffn-dropout P` | Dropout in message passing / the prediction head separately |
| `--hidden-dims`, `--depths`, `--mpn-dropouts` | Encoder-size sweep: every combination trains, times seeds. Later stages inherit the first stage's encoder size |

Checkpoints trained with Huber need `models.chemprop_losses` importable to load.
Censored losses (`--loss-function bounded-mse`) need `<`/`>` in the label CSV;
none of our datasets carry that yet.

`--split-strategy` defaults to `scaffold`, the pinned split every recorded result
is reported against. `blind_histogram` instead makes the held-out slices match the
blind set's nearest-neighbour similarity distribution — 75% novel scaffolds rather
than 100% — which scores lower and is **not** comparable to the pinned numbers. It is a diagnostic for
how much the pinned split understates performance, not a reporting axis. In the
three-model comparison that produced the 0.013 figure (average shift -0.0134, range
-0.0095 to -0.0204) the model ranking did not change.

Chemprop-based models pass unknown flags (`--batch-size`, `--accelerator`,
`--task-weights`, ...) through to `chemprop train`. `--input NAME [NAME ...]` adds
any registered representation (see [MODELS_AND_DESCRIPTORS.md](MODELS_AND_DESCRIPTORS.md)) as extra molecule features for
every stage: it is computed per molecule, cached in `data/features/`, and passed to
chemprop as `--descriptors-path` (non-finite values become 0 with a warning; chemprop
scales them by default, `--no-descriptor-scaling` turns that off). To train on a ready table
instead, `--data-path <table.csv> --target-columns <heads>`.
On SCC, `scripts/train_model.qsub` forwards its arguments to `foundation-model train`. To add a
model, write a `Backend` in `src/models/training/` and register it in `BACKENDS`.
