# Adding a dataset

*Draft.*

**`src/selenocysteine/data_tools/dataset_defs/` ships empty.** The framework carries no challenge, so the
first thing a new challenge needs is its datasets. Worked examples to copy from, one challenge per branch:
**`example/cyp`** (CYP inhibition), **`example/pxr`** (PXR induction) and **`example/expansionrx`**
(ExpansionRx).

A dataset is one module exporting a `DatasetSpec` named `SPEC`, holding everything it needs: its source URL,
its `fetch` step, an optional `derive` step, the files each writes, and the training heads the result offers
(`--datasets NAME:TARGET`). Adding one means adding that module and changing nothing else —
`datasets.registry()` discovers it, `se data list` shows it, and `--datasets` accepts it.

Layout:

| Shape | When |
|---|---|
| one module (`train.py`) | a simple dataset |
| a directory holding its own code next to the spec | the dataset brings its own crawling or reshaping |
| a package with no `SPEC` of its own | a group of related datasets; discovery recurses |

## Keeping the definitions outside this repository

`$DATASET_DEFS` names further packages to search, comma-separated, so a challenge's definitions can live in
their own repository and still be discovered:

```bash
DATASET_DEFS=my_challenge.datasets se data list
```

Each name is imported, so it has to be on the import path. A name that will not import is an error naming
it, rather than a silently shorter dataset list. The test suite uses this hook itself
(`tests/fixture_defs/`), which is the smallest working example of a challenge.

## The spec

`src/selenocysteine/data_tools/dataset_spec.py` is the reference; it has three halves.

**Obtaining.** `fetch` pulls raw data from the source; `derive` (optional) builds the model-ready table
from what fetch wrote. Both take the data directory and write under it. `fetched` and `derived` list what
each writes — that is what `se data list` reports and `se data remove` deletes. `directories` names extra
directories fetch fills, removed whole by `se data remove`.

**Training.** `sources` declares the heads the resulting file offers, keyed by the name `--datasets
NAME:TARGET` selects. A dataset may declare none (nothing to train on, like the blinded test split), one,
or several from one file (`family_heads.csv` yields both `chembl` and `bindingdb`). A `Source` carries:

| Field | Meaning |
|---|---|
| `kind` | `inhouse` (keyed on `Molecule_Name`) or `external` (joined on the InChIKey connectivity block) |
| `heads` | `(regex with one group, name template)` pairs — `(r"^(.+)_pIC50_TDI_condition$", "{}-TDI")` turns `CYP2D6_pIC50_TDI_condition` into the head `CYP2D6-TDI` |
| `prepare` | optional reshape of the loaded frame |
| `task` | `regression`, or `classification` for 0/1 labels |
| `log10p1` | label spans orders of magnitude: train on `log10(x + 1)` |
| `filename` | file to read, relative to the data directory; defaults to the dataset's primary file |

**Evaluation.** `scored=True` marks the one dataset a challenge is scored on.

## Fetch, derive, and re-running

Fetching reuses raw files already on disk; `--redownload` goes back to the source. The derive step runs
either way, so changing a reshape and re-running `se data fetch NAME` rebuilds the model-ready table without
touching the network. That matters most for `p450_family`, whose fetch crawls UniProt, ChEMBL and
BindingDB for hundreds of proteins, and for `pubchem_aid1851`, whose raw table is ~24 MB.

## The scored dataset

One dataset declares `scored=True`: the challenge being evaluated. It carries the target columns, the
molecule and identifier column names, the suffix trimmed off a target for display, and the name of the
dataset holding its blinded molecules. `data_tools.datasets.challenge()` returns it, and every evaluator
reads the scored columns from there rather than holding its own copy, so the target list exists in exactly
one place (currently the scored dataset module).

Switching challenge is a new scored dataset module plus `CHALLENGE_DATASET` naming it:

```bash
CHALLENGE_DATASET=pxr_train run --input morgan
```

Unset, the single dataset declaring `scored=True` is used; declaring two without setting the variable is
an error that names both.

Auxiliary heads follow the same machinery: `pubchem_aid1851` yields per-isoform heads; `p450_family`
(ChEMBL + BindingDB, Pfam PF00067) yields one `{gene}_{readout}_{source}` head per protein per source
(IC50 only by default, so `{gene}_pIC50_{source}`).

Identity keys and the standardization applied before featurization are in
[RUN.md](RUN.md#structural-identity), since every CLI that featurizes shares them.
