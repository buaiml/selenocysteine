# Adding a dataset

*Draft.*

Each dataset lives under `src/data_tools/dataset_defs/` and holds everything it needs: its source URL, its
`fetch` step, an optional `derive` step, the files each writes, and the training heads the result offers
(`--datasets NAME:TARGET`). Adding a dataset means adding a module there and changing nothing else —
`data_tools.datasets.registry()` discovers it, `data list` shows it, and `--datasets` accepts it.

Layout:

| Shape | When |
|---|---|
| one module (`train.py`) | a simple dataset |
| a directory holding its own code next to the spec (`pubchem_aid1851/`, `p450_family/`) | the dataset brings its own crawling or reshaping |
| a package that just groups related modules (`metabolism/`) | several related datasets |

## The spec

`src/data_tools/dataset_spec.py` is the reference; it has three halves.

**Obtaining.** `fetch` pulls raw data from the source; `derive` (optional) builds the model-ready table
from what fetch wrote. Both take the data directory and write under it. `fetched` and `derived` list what
each writes — that is what `data list` reports and `data remove` deletes. `directories` names extra
directories fetch fills, removed whole by `data remove`.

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
either way, so changing a reshape and re-running `data fetch NAME` rebuilds the model-ready table without
touching the network. That matters most for `p450_family`, whose fetch crawls UniProt, ChEMBL and
BindingDB for hundreds of proteins, and for `pubchem_aid1851`, whose raw table is ~24 MB.

## The scored dataset

One dataset declares `scored=True`: the challenge being evaluated. It carries the target columns, the
molecule and identifier column names, the suffix trimmed off a target for display, and the name of the
dataset holding its blinded molecules. `data_tools.datasets.challenge()` returns it, and every evaluator
reads the scored columns from there rather than holding its own copy, so the target list exists in exactly
one place (currently `src/data_tools/dataset_defs/train.py`).

Switching challenge is a new scored dataset module plus `CHALLENGE_DATASET` naming it:

```bash
CHALLENGE_DATASET=pxr_train evaluate-models --input morgan
```

Unset, the single dataset declaring `scored=True` is used; declaring two without setting the variable is
an error that names both.

Auxiliary heads follow the same machinery: `pubchem_aid1851` yields per-isoform heads; `p450_family`
(ChEMBL + BindingDB, Pfam PF00067) yields one `{gene}_{readout}_{source}` head per protein per source
(IC50 only by default, so `{gene}_pIC50_{source}`).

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
