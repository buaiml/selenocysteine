# Third-party notices

## Jackson Burns, CYP Challenge submission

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

## Lizard Wizard Gizzard, CYP Challenge submission

- Source: https://github.com/doctawho42/CYPChallenge (commit `bf018b8311c5e7804674384aa5cc16b6c93db94b`)
- Used in: `src/representations/cyp_mech.py` (ported from `src/feats.py` and `src/pka.py`)
- What was taken: the functional-group SMARTS, the rule-based pKa class table and
  inductive-penalty weights, the dimorphite basic-site selection, and the definition
  and grouping of the 30 mechanistic columns.
- Changes: adapted to the `Representation` interface; invalid SMILES give NaN rows;
  dimorphite-dl 2.x API. Output verified identical to the original `mech_block` plus
  `dimorphite_charge` on a test panel.

The original license text follows.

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

## Atom-JEPA

- Source: https://huggingface.co/atom-jepa/atom-jepa (code: https://github.com/khelverskovp/atom-jepa), license CC-BY-4.0
- Used in: `src/representations/atom_jepa.py`
- What was taken: the pretrained `molecules` and `bio` encoder weights, used as fixed feature extractors through the
  `atom-jepa` package. Paper: "Atom-JEPA: Joint-Embedding Predictive Architecture for 3D Atomistic Systems" (arXiv 2610.08400).
