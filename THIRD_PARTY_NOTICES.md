# Third-party notices

## OpenADMET CYP Inhibition Blind Challenge submissions

Everything in this section comes from other entrants in the OpenADMET CYP Inhibition Blind Challenge,
whose code and method reports were published through the leaderboard Space `openadmet/cyp-challenge`.
Two blocks are ported code; the rest are ideas taken from written method reports.

### Jackson Burns — `nn_features`

- Source: https://github.com/JacksonBurns/cyp-challenge (commit `4e06e9b72b5000ddedb299fb8c99481688d2e198`)
- Used in: `src/representations/nn_features.py` (ported from `src/run_regression.py`, the
  `nn_block` function and the similarity build and cross-validation wiring around it)
- What was taken: the idea and shape of a nearest-neighbour label-transfer block appended to
  the tabular feature matrix — binarized fingerprints compared by Tanimoto through a dense
  `d = A @ B.T; sim = d / (ca + cb - d)` matmul rather than a neighbour index, `np.argpartition`
  for the top k, per-isoform columns computed over only that isoform's labelled rows, a
  similarity-squared weighting of the neighbour labels, and the candidate pool restricted to
  labelled rows outside the fold being evaluated with the query's own row blanked.
- Changes:
  - Bug fix: the original slices `[:, :5]` and `[:, 0]` off an unsorted `np.argpartition`
    result, so its `maxsim` is the maximum over an arbitrary 5 of the top 10 and its
    "top-5 weighted mean" is over an arbitrary 5 of the 10 nearest. The partitioned block is
    now sorted before it is sliced.
  - Feature definition: the three columns (`maxsim`, `wavg`, `avg10`) are replaced by three
    different ones — a similarity-weighted mean of each neighbour's *residual* against a base
    model's out-of-fold prediction, the weighted dispersion of those residuals, and a support
    count, measured against a baseline fitted out of fold inside the candidate pool.
  - Retrieval space: ECFP4/Tanimoto is no longer the default. On the CYP direct-inhibition
    training set, a 1-NN label transferred across scaffold folds rank-correlates 0.081 with
    the truth under ECFP4 (negative on one of the four isoforms) against 0.258 under RDKit
    descriptor cosine, so the space became an option and defaults to `rdkit`. That
    measurement is specific to that dataset and does not establish anything about another.
  - Outcome: on the CYP direct-inhibition training set the block measured as worth nothing.
    Against a LightGBM on RDKit descriptors over 5 scaffold folds it is indistinguishable
    from the same block built on permuted pool labels, and worse than simply averaging two
    seeds of the base model. (Scored with this repo's point-estimate ST-RAE, not the
    challenge's interval-aware metric; no other assay has been measured.) The original
    author never ablated this block either; this port now has, and the answer was null. It is kept opt-in, for the fold-aware plumbing and the recorded
    negative result rather than for the columns. See the README for the table.
  - Caching: the original recomputes a full dense similarity matrix on every import. It is now
    persisted under `<feature cache>/nn_features`, keyed by a hash of the exact molecule set
    and the retrieval space and metric, so a stale cache can never be silently reused.
  - Leakage control: the original excludes the evaluation fold and blanks the query's own row
    by positional index, which a salt, tautomer or stereoisomer twin canonicalizing to another
    SMILES walks straight past at Tanimoto ~1.0. Candidates sharing an InChIKey connectivity
    block with the query are now blanked too, as is anything at or above a configurable
    near-identity similarity, and the counts of both are logged.
  - Interface: adapted to a new `SupervisedRepresentation` interface that cannot be computed
    without being handed the fold's candidate pool, and is excluded from the SMILES-keyed
    feature cache that would otherwise serve one fold's rows to every other fold.

The repository carries no license file at that commit, and no license statement in its README
or source, so no license text is reproduced here. It was taken to be MIT-licensed on the basis
of the brief that requested this port; that should be confirmed with the author before this
code is redistributed.

### Lizard Wizard Gizzard — `cyp_mech_v1`

- Source: https://github.com/doctawho42/CYPChallenge (commit `bf018b8311c5e7804674384aa5cc16b6c93db94b`)
- Used in: `src/representations/cyp_mech.py` (ported from `src/feats.py` and `src/pka.py`)
- What was taken: the functional-group SMARTS, the rule-based pKa class table and
  inductive-penalty weights, the dimorphite basic-site selection, and the definition
  and grouping of the 30 mechanistic columns.
- Changes: adapted to the `Representation` interface; invalid SMILES give NaN rows;
  dimorphite-dl 2.x API. Output verified identical to the original `mech_block` plus
  `dimorphite_charge` on a test panel.

The `CYPChallenge` license text follows.

---

MIT License

Copyright (c) 2026 the CYPChallenge contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### Method ideas from other entrants' reports

Taken from published method reports, as ideas rather than code. No code was copied, so no license
applies, but the ideas are theirs.

- `src/data_tools/standardization.py`, `advanced` mode — the RDKit `Cleanup` → `FragmentParent` →
  `Uncharger` standardization chain, from the method reports of **Preservea** and **OstarkovSN**.
- `src/data_tools/standardization.py`, `tautomer` mode — tautomer canonicalization before
  featurization, from the method reports of **elliotsmithlover3000**, **HBI** (used for blind-set
  exclusion) and **Shorku** (lowest-energy form).

## Pretrained model weights

Each of these is a third-party pretrained checkpoint downloaded at runtime and used as a fixed feature
extractor (and, for some, as the starting point for fine-tuning). No weights are redistributed by this
repository; each is fetched from its author's release.

### Atom-JEPA

- Source: https://huggingface.co/atom-jepa/atom-jepa (weights, CC-BY-4.0); code
  https://github.com/khelverskovp/atom-jepa (the `atom-jepa` package itself is MIT)
- Used in: `src/representations/atom_jepa.py`, and as a fine-tuning start point via
  `fm train --model atom_jepa[_bio]` (`src/models/training/atom_jepa.py`)
- What was taken: the pretrained `molecules` and `bio` encoder weights, used as fixed feature
  extractors through the `atom-jepa` package. Paper: "Atom-JEPA: Joint-Embedding Predictive
  Architecture for 3D Atomistic Systems" (arXiv:2610.08400).

### ChemBERTa-2

- Source: https://huggingface.co/DeepChem/ChemBERTa-77M-MLM (weights, MIT); code
  https://github.com/seyonechithrananda/bert-loves-chemistry (MIT)
- Used in: `src/representations/chemberta.py`, and as a fine-tuning start point via
  `fm train --model chemberta` (`src/models/training/chemberta.py`)
- What was taken: the pretrained masked-language-modelling checkpoint trained on 77M PubChem SMILES,
  loaded through `transformers` as a fixed feature extractor (mean-pooled final hidden states) and as a
  fine-tuning start point. Paper: Ahmad et al., "ChemBERTa-2: Towards Chemical Foundation Models"
  (arXiv:2209.01712).
- Changes: wrapped in the `Representation` interface, batched with a progress bar, invalid SMILES give an
  all-NaN row, the MLM head and the pooler are dropped, and fine-tuned encoders are saved as a state dict
  beside the hub id they started from.

### CheMeleon

- Source: https://github.com/JacksonBurns/chemeleon (MIT), weights from Zenodo record
  https://zenodo.org/records/15460715 (`chemeleon_mp.pt`, "CheMeleon Foundation Model", Jackson Burns, MIT)
- Used in: `src/representations/chemeleon.py`, and as a fine-tuning start point via
  `fm train --model chemeleon` (`src/models/foundation_model.py`)
- What was taken: the pretrained message-passing checkpoint, and the procedure for loading it as a
  fingerprint-only chemprop `MPNN` (reconstruct `BondMessagePassing` from the checkpoint's
  `hyper_parameters`, load its `state_dict`, attach an unused `RegressionFFN`) adapted from the
  author's `chemeleon_fingerprint.py`.
- Changes: wrapped in the `Representation` interface, batched with a progress bar, invalid SMILES give
  an all-NaN row, and the checkpoint is cached under `CHEMPROP_HOME`.

This is a separate artifact from the `nn_features` port credited at the top of this file, which comes
from the same author's challenge entry, credited at the top of this file.

### Monroe

- Source: https://github.com/blazejba/Monroe (MIT), weights and config pinned at commit
  `de075eabe98e4adbbedbc86ca9e877f4bfd9b629`
- Used in: `src/representations/monroe.py`; the package is a pinned dependency in `requirements.txt`
- What was taken: the released checkpoint (`checkpoint/weights.pt`, `checkpoint/config.json`), used as a
  fixed encoder for 720-dim graph embeddings. Paper: Monroe, NeurIPS 2026 (arXiv:2608.18982).
- Changes: downloaded on first use with the published SHA-256 and byte count checked, cached under
  `MONROE_HOME`, conformer failures give an all-NaN row rather than a 2D-layout embedding.

### Uni-Mol

- Source: https://github.com/deepmodeling/Uni-Mol (MIT), used through the `unimol_tools` package
- Used in: `src/representations/unimol.py`, `src/models/training/unimol.py`
- What was taken: the pretrained Uni-Mol v2 encoder weights (310m), used both as a fixed feature
  extractor (CLS embedding) and as the initialization for fine-tuning. Paper: Zhou et al., "Uni-Mol:
  A Universal 3D Molecular Representation Learning Framework", ICLR 2023.

### TabPFN

- Source: https://github.com/PriorLabs/TabPFN (Apache-2.0), Copyright (c) Prior Labs GmbH
- Used in: `src/models/TabPFN.py`
- What was taken: the pretrained tabular foundation model, used as a regressor with no gradient
  training. Paper: Hollmann et al., "Accurate predictions on small data with a tabular foundation
  model", Nature (2025).
- **The weights are not covered by the repository's Apache-2.0 license.** Prior Labs distributes them
  under their own terms (the Hugging Face model cards carry `license: other`). Confirm those terms
  before redistributing weights or using them in a product.

## Methods implemented from published work

Code written here, but implementing someone else's published method. No license applies; the citation
is the obligation.

| Module | Method | Citation |
| --- | --- | --- |
| `src/models/caruana.py` | Greedy forward ensemble selection with replacement, including the bagged variant over random candidate subsets | Caruana, Niculescu-Mizil, Crew, Ksikes, "Ensemble selection from libraries of models", ICML 2004 |
| `src/models/recalibrate.py` | Affine recalibration of regression predictions fitted out of fold | Platt 1999; Guo et al. 2017; Steyerberg et al. 2010, Epidemiology 21:128; Kuleshov et al. 2018 (cited in the module docstring) |
| `src/models/nn_support.py` | Nearest-neighbour similarity as a per-molecule error predictor, and James-Stein shrinkage toward a prior | Sheridan et al. 2004, JCIM 44:1912 (cited in the module docstring) |
| `src/representations/cyp_xtb.py` | GFN2-xTB semi-empirical descriptors, computed through `tblite` | Bannwarth, Ehlert, Grimme, "GFN2-xTB", J Chem Theory Comput 2019, 15, 1652 |
| `src/representations/mordred.py` | The convention of encoding missing, error and string descriptor values as zero | Adapted from DeepChem's `MordredDescriptors` featurizer (MIT), https://github.com/deepchem/deepchem |
| `src/models/dimred.py` | UMAP dimensionality reduction, through `umap-learn` | McInnes, Healy, Melville, "UMAP", arXiv:1802.03426 |

## Literature behind the CYP pharmacophore block

Every motif in `src/representations/cyp_pharmacophore.py` carries a literature `source` in the table
itself, and `motif-report` refuses to emit a motif without one. The sources, collected:

- Monk et al. 2020, Biochim Biophys Acta Proteins Proteom — azole heme coordination
- Mohamed et al. 2023, J Inorg Biochem — imidazole/pyridine ligands of ferric heme-thiolate
- Perrin et al. 2009, Metallomics — accessibility of the coordinating nitrogen
- Podgorski et al. 2020, Biochemistry — pyridinyl crystal structures
- Paine et al. 2003, J Biol Chem — basic nitrogen in CYP2D6 ligands
- Mirzaei et al. 2021, Chem Res Toxicol — mechanism-based inactivation review
- Mao 2025, J Pharm Anal — CYP3A4 mechanism-based and quasi-irreversible inactivation alerts
- Dang et al. 2017, Chem Res Toxicol — conditional furan/thiophene alerts
- Sansen et al. 2007, J Biol Chem — CYP1A2's compact planar cavity
- Wester et al. 2004, J Biol Chem — CYP2C9 Arg-108 and anionic ligands
- Yano et al. 2004, J Biol Chem — CYP3A4's large substrate-binding cavity
- Kiani et al. 2019, Computation — descriptor importance across five isoforms
- Steyn et al. 2020, Mol Pharm — lipophilicity across 397 clinical substrate-inhibitor pairs
- Hutzler et al. 2003 — the Asp301 charge pair may not be the primary 2D6 binding interaction

Five columns are flagged in the table as `EXTRAPOLATION, not directly sourced` (thiazole/oxazole,
pyrimidine, the aliphatic-amine grouping, TPSA and fraction Csp3). Those are this project's
extensions of the cited papers, not findings in them, and are labelled as such wherever they appear.

## Libraries

Ordinary dependencies, used through their public APIs and not modified or vendored. Listed because
the project relies on them directly for its scientific results; the full dependency set is in
`requirements.txt`.

| Library | License | Used for |
| --- | --- | --- |
| RDKit | BSD-3-Clause | Molecules, fingerprints, descriptors, scaffolds, Butina clustering, standardization |
| chemprop | MIT | D-MPNN models; `src/models/chemprop_ext.py` runs its CLI in-process and registers a custom loss into its registry |
| scikit-learn | BSD-3-Clause | Ridge/ElasticNet/RidgeCV, kNN, PLS, preprocessing |
| XGBoost | Apache-2.0 | Gradient-boosted trees |
| LightGBM | MIT | Gradient-boosted trees |
| SciPy, NumPy | BSD-3-Clause | NNLS and numerics |
| polars | MIT | Dataframes |
| PyTorch | BSD-3-Clause | Tensors, GPU execution |
| torch-geometric | MIT | Graph batching for Monroe |
| transformers | Apache-2.0 | Loading and fine-tuning the ChemBERTa-2 encoder and its SMILES tokenizer |
| mordredcommunity | BSD-3-Clause | 2D Mordred descriptors (Moriwaki et al., J Cheminform 2018, 10:4) |
| dimorphite-dl | Apache-2.0 | Protonation-state enumeration (Ropp et al., J Cheminform 2019, 11:14) |
| tblite | **LGPL-3.0** | GFN2-xTB single points; note the copyleft terms before distributing a linked binary |
| umap-learn | BSD-3-Clause | UMAP reduction |
| plotext | MIT | Terminal plots |
| rich | MIT | Console output |
| tqdm | MPL-2.0 and MIT | Progress bars |
| huggingface_hub | Apache-2.0 | Fetching released weights and datasets |
| matplotlib | matplotlib license (PSF-based) | Figures |
