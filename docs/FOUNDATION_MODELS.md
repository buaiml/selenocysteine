# Foundation models

*Draft.*

`se fm` (short: `se fm`) gathers everything about the foundation models in one place: what weights
are on disk, what is embedded, what has been fine-tuned, and how to train more.

## Listing, aliasing, embedding

```bash
se fm list                                    # every model: pretrained weights on disk (size), train+test embedding coverage, fine-tunes
se fm training-runs                           # every training run: model, data, parameters, alias, status, weights path
se fm training-runs --models unimol chemeleon # only these models' runs
se fm training-runs --paths -n 10             # the newest 10, weights paths always shown
se fm alias results/unimol/best/model_0.pth run7   # name a weights path, usable as unimol[run7]
se fm embed                                   # embed train+test with every pretrained encoder and every fine-tune
se fm embed --model unimol                    # Uni-Mol's pretrained encoder and every Uni-Mol fine-tune
se fm embed --model unimol --only pretrained  # just the pretrained encoder (--only finetuned: just the fine-tunes)
se fm embed --model challenge_0 --dataset tdc_hlm   # one fine-tune (by alias), on another dataset
se fm train --model chemeleon --datasets challenge  # see Training, below
```

The models are `chemprop` (no pretrained weights), `chemeleon`, `unimol`, `atom_jepa`, `atom_jepa_bio`,
`chemberta` and `monroe` (embedding only, no fine-tuning). Fine-tunes are found in the `se fm train` run folders
(`results/runs/<id>__train__model=<model>_.../`) and in the older per-model homes (`results/chemprop/`,
`results/unimol/`, ...). Each gets an alias saved in `foundation-path-alias.csv`, usable as `chemprop[ALIAS]`,
`unimol[ALIAS]` or `atom_jepa[ALIAS]` wherever an input is accepted. When the terminal is too narrow for the weights
path, `se fm training-runs` leaves it out and the alias stands in for it (`--paths` always shows it). A path that never
got an alias takes one with `se fm alias PATH NAME`.
`se fm embed --dataset` takes dataset names, aliases or CSV paths (default: the challenge train and test sets) and only
computes molecules that are not cached yet. On SCC, `scripts/fm.qsub` forwards every argument to `se fm`, so one script
covers `train` and `embed` alike.

## Training

`se fm train` trains any supported model on exactly the datasets you list.
Pick the model with `--model`:

| `--model` | What it trains |
|---|---|
| `chemprop` | Chemprop D-MPNN from scratch |
| `chemeleon` | Chemprop started from the CheMeleon foundation weights |
| `unimol` | Uni-Mol fine-tuned (needs `unimol_tools`; uses the GPU if available, `--cpu` to force CPU) |
| `atom_jepa` | Atom-JEPA `molecules` encoder fine-tuned with an MLP head (needs `atom-jepa`; GPU recommended) |
| `atom_jepa_bio` | same, started from the Atom-JEPA-Bio encoder (`molecules` continued on PCBA bioassays) |
| `chemberta` | ChemBERTa-2 (`DeepChem/ChemBERTa-77M-MLM`) fine-tuned with an MLP head on the mean-pooled token states (needs `transformers`) |

```bash
se fm train --list-datasets                     # selectable sources
se fm train --model chemprop --datasets challenge tdc_hlm pubchem:CYP1A2 bindingdb:CYP1A2,CYP2C8 --loss-function mae
se fm train --model chemeleon --datasets challenge pubchem:CYP1A2
se fm train --model unimol --datasets challenge pubchem:CYP1A2 --learning-rate 2e-4
# configs x learning rates x seeds: repeat --datasets, add --n-seeds N (or --seeds 0 1 2) and, for unimol, several
# --learning-rate values; one model per combination
se fm train --model unimol --n-seeds 3 --learning-rate 1e-2 1e-3 1e-4 \
    --datasets challenge \
    --datasets challenge pubchem:CYP1A2 bindingdb:CYP2C8 \
    --datasets pubchem:CYP1A2 bindingdb:CYP2C8
# pretrain on stability, then train on the ADMET data plus auxiliary heads (chemprop/chemeleon)
se fm train --model chemprop --stage tdc_hlm tdc_rlm --stage challenge pubchem:CYP1A2
# same thing, with per-stage settings and an encoder-size sweep
se fm train --model chemprop --pretrain tdc_hlm --finetune challenge pubchem:CYP1A2 \
    --stage-epochs 30 50 --stage-freeze-epochs 0 5 --stage-lr-warmup-shape linear cosine \
    --stage-loss mae huber --huber-delta 0.5 --hidden-dims 300 600 --mpn-dropouts 0 0.1
```

`--datasets` takes any name from `se fm train --list-datasets` (`challenge`, `pubchem`,
`bindingdb`, `tdi`, `tdc_hlm`, ...), as a bare `NAME` or `NAME:TARGET,TARGET`; heads are named
`{target}-{source}`. Only what you list is trained on: `--datasets challenge` is the
challenge labels alone, `--datasets challenge pubchem` is both, and `--datasets pubchem`
is the auxiliary data alone. Each head keeps its own scale and missing labels are masked in
the loss.

### The challenge data, and what it is doing there

It is always loaded, and listing it is what decides whether it trains:

- **`--datasets challenge ...`** — the challenge labels train.
- **auxiliary only** — no challenge head is built, so no challenge label ever reaches the model. Each
  scored target is instead graded by the same-target auxiliary head (`scoring CYP1A2-Direct with
  CYP1A2-PubChem`), which is a ranking signal on another assay's scale, not a comparable score.

It is loaded either way for the split and the grade. The rule is one line:

> A molecule with a challenge label can be held out. A molecule without one always trains.

So auxiliary-only molecules train, challenge molecules are split (scaffold by default, ~80/10/10), and
a molecule in both is one row that follows the challenge side. Held out means held out: a val molecule's
auxiliary label does not train either. Molecules in the blind set are dropped.

With several runs, outputs go to
`<output-dir>/<config>/seed<N>` (default `results/chemprop/`, `results/chemprop/chemeleon/`, `results/unimol/`, `results/atom_jepa/`, `results/atom_jepa_bio/` or `results/chemberta/`). Shared flags:
`--target-columns`, `--split-strategy`, `--split-seed`, `--epochs`, `--seed`,
`--output-dir`.

`atom_jepa`, `atom_jepa_bio` and `chemberta` early-stop whichever datasets are listed: the labelled training
molecules are split by scaffold into a fit set and a holdout (`--holdout-frac`, default 0.1),
training stops after `--patience` epochs (default 5) without a better holdout masked MAE, and the best
epoch's weights are kept. The pinned challenge val split is only scored, never used to pick the epoch.
Other flags: `--learning-rate` (swept like seeds), `--head-lr-mult`, `--batch-size`, and `--workers`
(conformer generation, Atom-JEPA only; ChemBERTa-2 reads SMILES directly and needs no conformers). Each
run writes `encoder.pt` (an `atom_jepa[...]` / `atom_jepa_bio[...]` / `chemberta[...]` input) and
`head.pt` under `<config>/lr_<lr>_seed_<N>/`. ChemBERTa-2's `encoder.pt` holds the encoder state dict and
the hub id it started from, so the architecture is rebuilt from the hub and only the weights come from the
file; its default learning rate is 3e-5, the usual scale for fine-tuning a pretrained transformer.

### Starting from existing weights

`--init PATH` starts a run from weights already on disk instead of the backend's own default, so a run
can continue another one rather than beginning again:

```bash
se fm train --model chemeleon --datasets challenge single_conc --epochs 60   # run A
se fm alias results/runs/0007__train__.../model_0/best.pt runA
se fm train --model chemeleon --datasets challenge --init runA --epochs 20   # continue A on the scored heads
```

It takes a path or an alias recorded with `se fm alias`, and what it points at depends on the backend:
a chemprop checkpoint for `--model chemprop`/`chemeleon`, an `encoder.pt` for `--model atom_jepa`/
`atom_jepa_bio`/`chemberta`, and a finished run **directory** for `--model unimol` (Uni-Mol saves a folder, not a
single file). A path that is neither an existing file nor a known alias is an error naming the aliases
that do exist, and the wrong kind of path for the backend is an error too, rather than a confusing
failure inside the trainer.

For chemprop-based models `--init` replaces what `--from-foundation` would supply — the CheMeleon
weights for `--model chemeleon`, nothing for `--model chemprop` — and passing both is an error. It is
the one-stage equivalent of `--stage`/`--pretrain`: those chain stages inside a single invocation and
hand the previous stage's encoder to the next, while `--init` picks up weights from a run that has
already finished, possibly on another machine.

### Reconstruction heads, and training on unlabelled molecules

A representation is normally an input: `--input mordred` hands it to chemprop as `--descriptors-path`.
`--reconstruct-rep` does the opposite — it makes that representation's columns into extra regression
heads the model has to predict from the graph alone.

```bash
# the blinded molecules join the train split and train the Mordred heads only
se fm train --model chemeleon --datasets challenge single_conc \
    --unlabelled-datasets test --reconstruct-rep mordred \
    --reconstruct-dims 48 --reconstruct-weight 0.2
```

A descriptor is computable for a molecule with no label, so molecules named by `--unlabelled-datasets`
(any dataset declaring no training source — `se fm train --list-datasets` names them) still produce
gradient. They enter the train split with every label head null, the masked loss leaves those heads
alone, and the encoder sees that chemistry. Nothing leaks: the targets are a deterministic function of
the SMILES, and no measurement of theirs is read.

The two flags name different things, and the difference is what each contributes:

| | `--datasets` | `--unlabelled-datasets` |
|---|---|---|
| what it contributes | heads *and* molecules | molecules only |
| the dataset declares | one or more training sources | no training source |
| where its rows land | the pinned split (train/val/test) | always train |
| scored | the challenge heads are | never |
| needs `--reconstruct-rep` | no | yes — otherwise its rows have no target and are dropped |

### The blind-set leak filter

Every merge ends by dropping training rows whose InChIKey connectivity block appears in the blind test
set (`  dropping N row(s) whose skeleton is in the blind test set`). It exists because auxiliary data
leaks: a public source like ChEMBL or PubChem, or an in-house table covering more molecules than the
scored split, can carry a measurement of a blind molecule, and training on it would score that molecule
against its own label. Matching on the connectivity block rather than the exact structure means a salt,
a charge state or a stereoisomer of a blind molecule is caught too.

`--unlabelled-datasets` molecules are added **after** that filter, deliberately: they usually *are* the
blind set, so the filter would remove precisely the rows being added. That is sound because they arrive
with every label null — the filter guards against importing a blind molecule's *label*, and these rows
carry none. Only their structure is used, for targets computed from the SMILES.

Columns are filtered to the finite, non-constant ones, ranked by variance, cut to `--reconstruct-dims`
(default 48; `0` keeps all) and z-scored, so a reconstruction residual is the size of a pIC50 residual.
`--reconstruct-weight` (default 0.2) then sets their task weight while label heads stay at 1.0; it is
emitted as chemprop's `--task-weights`, and passing your own `--task-weights` overrides it. Heads are
named `Rec000-<rep>`, `Rec001-<rep>`, ....

Both flags need per-head task weights, so they work on `--model chemprop` and `--model chemeleon`;
the other backends reject them rather than silently weight a descriptor head like a label. A
representation cannot be both `--input` and `--reconstruct-rep` in one run — that would make the heads
trivial — and `--reconstruct-rep` builds its heads from the merged table, so it has no meaning with
`--data-path`.

Chemprop training options (`src/selenocysteine/models/chemprop_ext.py` patches them into
`chemprop train`; `se fm train` runs chemprop through it):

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
than 100% — which is **not** comparable to the pinned numbers. It is a diagnostic for how much the
pinned split understates performance, not a reporting axis. Its effect here has not been measured:
the shift it causes was measured with `se run` on feature models, and nothing says a
fine-tuned encoder moves by the same amount.

Chemprop-based models pass unknown flags (`--batch-size`, `--accelerator`,
`--task-weights`, ...) through to `chemprop train`. `--input NAME [NAME ...]` adds
any registered representation (see [MODELS_AND_DESCRIPTORS.md](MODELS_AND_DESCRIPTORS.md)) as extra molecule features for
every stage: it is computed per molecule, cached in `data/features/`, and passed to
chemprop as `--descriptors-path` (non-finite values become 0 with a warning; chemprop
scales them by default, `--no-descriptor-scaling` turns that off). To train on a ready table
instead, `--data-path <table.csv> --target-columns <heads>`.
On SCC, `scripts/fm.qsub` forwards its arguments to `se fm train`. To add a
model, write a `Backend` in `src/selenocysteine/models/training/` and register it in `BACKENDS`.
