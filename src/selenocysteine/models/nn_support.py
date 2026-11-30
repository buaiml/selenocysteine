"""Nearest-neighbour structural support, and the prediction shrinkage it drives.

A model is most likely to be confidently wrong about a molecule that sits far from anything it was
trained on, and the challenge metric punishes exactly that. This module measures how well each
molecule is *supported* by the training pool — how close its nearest training neighbours are — and
shrinks poorly supported predictions toward a prior:

    p' = prior + alpha(support) * (p - prior)

`alpha` is a continuous function of the support statistic, rising from a floor at no support to 1 at
full support, so a well-supported molecule keeps its prediction untouched and an unsupported one
falls back on the prior. This is the James-Stein / empirical-Bayes move (shrink an unreliable
estimate toward the pooled mean), with the reliability read off the applicability domain rather than
estimated from the model. Sheridan et al. 2004 (JCIM 44:1912) established nearest-neighbour
similarity as a predictor of per-molecule error, and the shrinkage is what to *do* with that number.

Read this before using it
-------------------------
**On the CYP challenge data the premise does not hold, and the flag is off by default for that reason.**
Spearman correlation between a molecule's fold-excluded nearest-neighbour similarity and its
out-of-fold absolute error, over four isoforms and two models on two feature sets, runs from -0.156
to +0.115 — centred on zero and the *wrong sign* on half the cells. Neighbourhood disagreement (the
similarity-weighted spread of the neighbours' labels) is no better, at -0.115 to +0.031. The one
statistic that does correlate, at -0.32 to -0.74, is the read-across residual |y - read-across|, and
it uses the molecule's own label: it is a diagnostic of which labels sit off their neighbourhood, not
something computable for a molecule you are about to predict. Its label-free surrogate, the gap
between the model's prediction and the read-across, carries almost none of it for a model that
already averages locally. The README has the full table.

A quantile-calibrated flag (`--nn-support-flag-fraction`, which shrinks only the least-supported X%
rather than everything below a fixed similarity) confirms this rather than rescuing it: over three
seeds and four isoforms, flagging the worst-supported fifth beats flagging a *random* fifth by
+0.004 ST-RAE with an sd of 0.006, and loses outright on two cells of twelve.

The last candidate was `gap`, the distance between the model's own prediction and the
similarity-weighted mean of its neighbours' labels, which beat the random control on 8 of 12
out-of-fold cells. It was given a clean test on five scaffold-disjoint held-out blocks and died
there: an arm that simply flags the 20% of molecules whose predictions sit furthest from the prior,
using no neighbour information at all, recovers three quarters of its effect (+0.0066 against
+0.0090), and the difference is 1.4 standard errors. `gap` is a proxy for prediction extremity, and
shrinking extreme predictions harder is what an affine recalibration does in one parameter.

Everything here is therefore built so the *fit* can conclude "do nothing": the curve is chosen on
out-of-fold predictions against the real metric, the identity map is in the search space, and a run
is scored unshrunk beside shrunk. Two controls run on every call — support permuted across molecules
(`oof_after_shuffled`) and the fitted alpha values permuted (`oof_after_random`, which for a
thresholded flag is "shrink a random X% by the same amount"). The honest use of this module on this
dataset is to measure against both, and to leave the flag off.

Why continuous, and not the "5 neighbours above Tanimoto 0.9" rule it started as: on the CYP data
that rule flags 100% of every split (there are zero train pairs at 0.9 for CYP1A2 and CYP2C9, and
only 3-4 for CYP2D6 and CYP3A4), so it degenerates into one global shrink applied to everything,
which is a worse-parameterised affine recalibration. `mode="threshold"` keeps it available for
comparison, but `ramp` is the default.

A threshold can still be made to discriminate, by calibrating it as a *quantile* of the support
distribution rather than fixing it at a similarity: `solve_cutoff(values, 0.2)` returns the cutoff
that flags the least-supported fifth, whatever units the statistic is in. On the CYP data that comes
out at Tanimoto 0.27-0.31, not 0.9. It does not work on the `count` statistic, whose value is the
same constant for every molecule here, and so has no quantile to cut at — the cleanest statement of
why the original rule was degenerate rather than merely badly placed.

How it relates to its neighbours in this folder:

    recalibrate.py    one affine map fitted on out-of-fold predictions, the same for every molecule.
    center_spread.py  moment matching onto a supplied mean and spread, the same for every molecule.
    nn_support.py     a *per-molecule* shrinkage, with its strength fitted on out-of-fold predictions.

All three are post-hoc transforms of a finished prediction set, and all three are scored next to the
untransformed predictions so the tables show what each one bought.

Cost and scale
--------------
Similarity is a dense NumPy matmul, ``d = A @ B.T; sim = d / (ca + cb - d)``, chunked over queries.
At challenge scale (~5.7k molecules against a ~4.9k pool) that is a 28M-entry product, about a
second and ~10 MB per chunk. It stays viable to roughly 50k x 50k (2.5G entries, ~10 GB of float32
traffic if done in one shot, minutes when chunked). Past that, switch to an inverted index over set
bits or an approximate neighbour index (FAISS, ChemFP); the rest of this module only ever sees the
truncated neighbour lists, so nothing above `_top_neighbours` would change.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Literal, Sequence

import numpy as np

from selenocysteine.data_tools.paths import FEATURE_DIR

#: Bumped whenever the stored arrays change meaning, so an old artifact can never be read as a new one.
CACHE_VERSION = 1

#: Default folder for the neighbour artifact, beside the feature cache it is the analogue of.
CACHE_DIR = FEATURE_DIR / "nn_support"

#: Similarities at or above this are treated as the same structure even when the identity keys differ,
#: the second line of defence behind the key-based exclusion.
NEAR_IDENTITY = 0.999

#: How deep each molecule's neighbour list is cached. Generously larger than any k a run will ask for,
#: because a fold's pool is a *subset* of the cached candidates: with ~26-48% of training rows labelled
#: for a given target and a fold held out, roughly a fifth of a cached list survives the filter.
DEFAULT_TOP_N = 128

#: Neighbours averaged into the support statistic, and the count the threshold rule compares.
DEFAULT_K = 5

#: Similarity a neighbour must clear to be *counted* by the `count` statistic, and the cutoff the
#: "fewer than k neighbours above this" rule is reported against. This is a per-neighbour threshold,
#: not the step the threshold mode takes; that is `DEFAULT_CUTOFF`.
DEFAULT_THRESHOLD = 0.9

#: The support value the threshold mode steps at: below it a molecule is shrunk, above it left alone.
#:
#: 0.25 rather than 0.9 because the two numbers are not the same kind of thing. 0.9 was a per-neighbour
#: similarity inside the rule "5 neighbours above Tanimoto 0.9", and on the CYP data no molecule has any
#: such neighbour, so the rule flags 100% of every split and the flag is a constant. This is a cutoff on
#: the support statistic itself, whose CYP median is about 0.30 (top-5 mean ECFP4 Tanimoto), so 0.25
#: sits just below the middle of the distribution and flags a minority of molecules in every split.
#:
#: It is calibrated for `topk_mean`, which is a similarity in [0, 1]. The label-based statistics are
#: oriented as *minus* a spread or a gap and so are negative, where 0.25 flags nothing; they need their
#: own cutoff or `--nn-support-flag-fraction`. `degenerate_flag` warns when a cutoff flags almost all or
#: almost none of a split, which is the failure that made the original rule useless.
DEFAULT_CUTOFF = 0.25

SupportStatistic = Literal["topk_mean", "count", "spread", "gap"]
#: Support statistics, all oriented so higher means more trustworthy. See `support()`.
STATISTICS: tuple[str, ...] = ("topk_mean", "count", "spread", "gap")

ShrinkageMode = Literal["ramp", "logistic", "threshold"]
MODES: tuple[str, ...] = ("ramp", "logistic", "threshold")

#: Objectives the shape parameters can be fitted against, lower being better for each.
OBJECTIVES: tuple[str, ...] = ("st-rae", "mae", "rmse")


# --- similarity spaces ------------------------------------------------------------------------------


@dataclass(frozen=True)
class SimilaritySpace:
    """One neighbourhood metric: how to turn SMILES into vectors, and how to compare them.

    `metric` is `tanimoto` (for the binary fingerprints Tanimoto is defined on) or `cosine` (for a
    dense learned embedding, where Tanimoto is meaningless). `params` is hashed into the cache key,
    so changing a fingerprint radius or bit count invalidates the artifact rather than being
    silently reused.
    """

    name: str
    metric: Literal["tanimoto", "cosine"]
    params: dict[str, object]
    build: Callable[[Sequence[str]], np.ndarray]


def _morgan(radius: int, n_bits: int, features: bool) -> Callable[[Sequence[str]], np.ndarray]:
    """A builder returning the (n, n_bits) binarized Morgan fingerprint matrix, zeros for unparsable SMILES."""

    def build(smiles: Sequence[str]) -> np.ndarray:
        from rdkit import Chem, RDLogger  # type: ignore[import]
        from rdkit.Chem import rdFingerprintGenerator  # type: ignore[import]

        RDLogger.DisableLog("rdApp.*")
        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=n_bits, atomInvariantsGenerator=(
                rdFingerprintGenerator.GetMorganFeatureAtomInvGen() if features else None
            ),
        )
        out = np.zeros((len(smiles), n_bits), dtype=np.float32)
        for row, smi in enumerate(smiles):
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is not None:
                out[row] = np.asarray(generator.GetFingerprint(mol), dtype=np.float32)
        return out

    return build


def _registry_binary(input_name: str) -> Callable[[Sequence[str]], np.ndarray]:
    """A builder binarizing one of `data_tools.inputs`' registered representations (MACCS, Avalon, ...)."""

    def build(smiles: Sequence[str]) -> np.ndarray:
        import polars as pl

        from selenocysteine.data_tools.inputs import INPUT_REGISTRY

        features = INPUT_REGISTRY[input_name](pl.DataFrame({"SMILES": list(smiles)}))
        return (np.nan_to_num(np.asarray(features, dtype=np.float32)) > 0).astype(np.float32)

    return build


def _registry_dense(input_name: str) -> Callable[[Sequence[str]], np.ndarray]:
    """A builder taking one of `data_tools.inputs`' representations as a dense vector, for cosine.

    Each column is standardized to zero mean and unit variance over the molecule set first. Without
    that, a descriptor block is dominated by whichever features happen to be largest — molecular
    weight and TPSA run to the hundreds while a fraction runs 0 to 1 — and the cosine measures those
    two descriptors rather than the molecule. Constant columns are dropped, having no direction.
    """

    def build(smiles: Sequence[str]) -> np.ndarray:
        import polars as pl

        from selenocysteine.data_tools.inputs import featurize

        raw = np.nan_to_num(
            np.asarray(featurize(pl.DataFrame({"SMILES": list(smiles)}), input_name), dtype=np.float64),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        spread = raw.std(axis=0)
        kept = raw[:, spread > 0.0]
        if not kept.size:
            return np.zeros((len(smiles), 1), dtype=np.float32)
        return ((kept - kept.mean(axis=0)) / spread[spread > 0.0]).astype(np.float32)

    return build


#: The named similarity spaces. `ecfp4` is the default because it is what the reference work used, which
#: keeps our support numbers comparable to theirs; it is not necessarily the right neighbourhood metric
#: for CYP binding, which is why this is a registry and not a constant.
SPACES: dict[str, SimilaritySpace] = {
    "ecfp4": SimilaritySpace("ecfp4", "tanimoto", {"radius": 2, "bits": 2048}, _morgan(2, 2048, False)),
    "ecfp6": SimilaritySpace("ecfp6", "tanimoto", {"radius": 3, "bits": 2048}, _morgan(3, 2048, False)),
    "fcfp4": SimilaritySpace("fcfp4", "tanimoto", {"radius": 2, "bits": 2048, "features": True}, _morgan(2, 2048, True)),
    "maccs": SimilaritySpace("maccs", "tanimoto", {"keys": 167}, _registry_binary("maccs")),
    "avalon": SimilaritySpace("avalon", "tanimoto", {"bits": 512}, _registry_binary("avalon")),
}

DEFAULT_SPACE = "ecfp4"

#: Prefix for taking any registered representation as a dense embedding compared by cosine, e.g.
#: `embed:chemeleon`. Learned embeddings are not set-valued, so Tanimoto does not apply to them.
_EMBED_PREFIX = "embed:"


def resolve_space(spec: str) -> SimilaritySpace:
    """The similarity space a `--nn-similarity` value names.

    A bare name selects one of `SPACES`; `embed:NAME` takes any representation registered in
    `data_tools.inputs` as a dense vector compared by cosine. Raises ValueError naming the choices.
    """
    spec = spec.strip()
    if spec.startswith(_EMBED_PREFIX):
        name = spec[len(_EMBED_PREFIX):]
        from selenocysteine.data_tools.inputs import is_known_input

        if not is_known_input(name):
            raise ValueError(f"--nn-similarity {spec!r}: {name!r} is not a known input representation")
        return SimilaritySpace(spec, "cosine", {"input": name}, _registry_dense(name))
    if spec not in SPACES:
        raise ValueError(
            f"--nn-similarity {spec!r} is not a known similarity space; "
            f"choose from {', '.join(SPACES)} or embed:<representation>"
        )
    return SPACES[spec]


# --- identity keys ----------------------------------------------------------------------------------

IdentityScheme = Literal["connectivity", "stereo"]


def identity_keys(smiles: Sequence[str], scheme: IdentityScheme = "connectivity") -> list[str | None]:
    """Structure-identity keys for the leakage exclusion, one per SMILES (None when RDKit cannot parse it).

    `connectivity`, the default, is the InChIKey's first block, which `data_tools.standardize` already
    takes after stripping the largest fragment. One step covers every case that matters here: the
    InChI itself normalizes charge states and mobile-hydrogen tautomers, the fragment step removes
    counter-ions, and the first block is invariant to stereochemistry. A canonical-SMILES key is
    strictly weaker — it separates stereoisomers, tautomers and charge states the block treats as one
    structure — and a separate tautomer-canonicalization pre-pass buys nothing the block does not
    already give, at several minutes per molecule set.

    Dropping stereoisomers is deliberate, not incidental. ECFP4 is computed without chirality, so a
    stereoisomer of the query has an *identical* fingerprint and would score a flawless 1.0 while
    carrying a label that can be wildly different (quinidine and quinine differ by 2.56 log units on
    CYP2D6). Counting it as support would claim "fully supported" exactly where the label is least
    predictable. `stereo` keys on the full InChIKey instead, for a similarity space that does see
    chirality.
    """
    from selenocysteine.data_tools.standardize import connectivity_key, stereo_key

    key = connectivity_key if scheme == "connectivity" else stereo_key
    return [key(s) for s in smiles]


# --- neighbour search -------------------------------------------------------------------------------


def _similarity_block(queries: np.ndarray, pool: np.ndarray, metric: str) -> np.ndarray:
    """The (n_queries, n_pool) similarity block for one chunk of queries."""
    product = queries @ pool.T
    if metric == "cosine":
        norms = np.linalg.norm(queries, axis=1)[:, None] * np.linalg.norm(pool, axis=1)[None, :]
        return np.divide(product, norms, out=np.zeros_like(product), where=norms > 0.0)
    counts = queries.sum(axis=1)[:, None] + pool.sum(axis=1)[None, :] - product
    return np.divide(product, counts, out=np.zeros_like(product), where=counts > 0.0)


def _top_neighbours(
    vectors: np.ndarray,
    pool_rows: np.ndarray,
    keys: Sequence[str | None],
    top_n: int,
    metric: str,
    near_identity: float,
    chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Each row's top-`top_n` neighbours among `pool_rows`, with self, twins and near-identities removed.

    Returns (similarities, neighbour row ids, exclusion counts). Both arrays are
    (n_rows, top_n); a row with fewer surviving candidates is padded with similarity 0 and id -1.
    `pool_rows` indexes into `vectors`, and the returned ids are positions *within* `pool_rows`.

    Three exclusions, counted separately:
      self            the query's own row in the pool.
      twin            another pool row sharing the query's identity key: a salt, tautomer or (under
                      the connectivity scheme) stereoisomer that canonicalizes to a different SMILES.
      near-identity   similarity at or above `near_identity` without a shared key, which catches the
                      structures the key scheme missed.
    """
    pool_vectors = vectors[pool_rows]
    by_key: dict[str, list[int]] = {}
    for position, row in enumerate(pool_rows.tolist()):
        key = keys[row]
        if key is not None:
            by_key.setdefault(key, []).append(position)
    width = min(top_n, len(pool_rows))
    sims = np.zeros((len(vectors), top_n), dtype=np.float32)
    ids = np.full((len(vectors), top_n), -1, dtype=np.int32)
    counts = {"self": 0, "twin": 0, "near_identity": 0}
    pool_position = {row: position for position, row in enumerate(pool_rows.tolist())}
    for start in range(0, len(vectors), chunk):
        block = _similarity_block(vectors[start:start + chunk], pool_vectors, metric)
        for offset in range(len(block)):
            row = start + offset
            key = keys[row]
            for position in by_key.get(key, ()) if key is not None else ():
                counts["self" if pool_position.get(row) == position else "twin"] += 1
                block[offset, position] = -1.0
            if pool_position.get(row) is not None and key is None:  # unparsable: only self can be removed
                counts["self"] += 1
                block[offset, pool_position[row]] = -1.0
            near = block[offset] >= near_identity
            counts["near_identity"] += int(near.sum())
            block[offset, near] = -1.0
        order = np.argsort(-block, axis=1, kind="stable")[:, :width]
        taken = np.take_along_axis(block, order, axis=1)
        keep = taken > 0.0
        sims[start:start + len(block), :width] = np.where(keep, taken, 0.0)
        ids[start:start + len(block), :width] = np.where(keep, order, -1)
    return sims, ids, counts


# --- the cached artifact ----------------------------------------------------------------------------


@dataclass(frozen=True)
class NeighbourCache:
    """Every molecule's truncated neighbour list against the candidate pool, computed once.

    `molecules` is the deduplicated, standardized molecule set the cache covers; every split indexes
    into it by *node id*. `pool_rows` are the node ids a prediction could be supported by (the rows of
    the training table), and `neighbour_ids` holds positions within `pool_rows`, so a run narrows the
    pool to one fold and one target by masking rather than recomputing anything.

    What is deliberately *not* stored is fold ids. A fold assignment depends on the run's seed, fold
    count and split type, so caching it would make the artifact run-specific — the opposite of the
    point. Node ids are the stable primitive; `support()` takes the run's own fold mask over them.
    """

    key: str
    molecules: list[str]            # standardized SMILES, one per node
    keys: list[str | None]          # identity key per node
    pool_rows: np.ndarray           # node ids forming the candidate pool, ascending
    neighbour_sims: np.ndarray      # (n_nodes, top_n) float32, descending, 0-padded
    neighbour_ids: np.ndarray       # (n_nodes, top_n) int32 positions into pool_rows, -1 padded
    space: str
    identity: str
    top_n: int
    near_identity: float
    exclusions: dict[str, int]

    @property
    def pool_mask_template(self) -> np.ndarray:
        """An all-False mask over pool positions, for a caller to fill in."""
        return np.zeros(len(self.pool_rows), dtype=bool)

    def node_ids(self, smiles: Iterable[str], standardization: str | None = None) -> np.ndarray:
        """Node id per SMILES, standardized the same way the cache was. -1 for a molecule it does not cover."""
        from selenocysteine.data_tools.standardization import standardize_many

        index = {s: i for i, s in enumerate(self.molecules)}
        return np.array(
            [index.get(s, -1) for s in standardize_many(list(smiles), standardization)], dtype=np.int64
        )


def cache_key(
    molecules: Sequence[str],
    pool_rows: Sequence[int],
    space: SimilaritySpace,
    identity: str,
    top_n: int,
    near_identity: float,
) -> str:
    """A hash of everything the stored neighbour lists depend on.

    The molecule set, which of it is the candidate pool, the similarity space and its parameters, the
    identity scheme, the list depth and the near-identity cutoff all go in, so a cache built for a
    different dataset, a different fingerprint or a shallower list can never be silently reused. To
    invalidate deliberately, delete the `.npz` (and its `.json` sidecar) under the cache folder, or
    just change anything here and let the miss rebuild it.
    """
    digest = hashlib.sha256()
    digest.update(json.dumps({
        "version": CACHE_VERSION,
        "space": space.name,
        "metric": space.metric,
        "params": space.params,
        "identity": identity,
        "top_n": top_n,
        "near_identity": near_identity,
        "pool": list(pool_rows),
    }, sort_keys=True).encode())
    for smiles in molecules:
        digest.update(b"\x00")
        digest.update(smiles.encode())
    return digest.hexdigest()[:16]


def build_cache(
    molecules: Sequence[str],
    pool_rows: Sequence[int],
    *,
    space: SimilaritySpace,
    identity: IdentityScheme = "connectivity",
    top_n: int = DEFAULT_TOP_N,
    near_identity: float = NEAR_IDENTITY,
) -> NeighbourCache:
    """Compute every node's neighbour list against `pool_rows`. `molecules` must already be standardized."""
    pool = np.asarray(sorted(set(int(r) for r in pool_rows)), dtype=np.int64)
    keys = identity_keys(molecules, identity)
    vectors = space.build(molecules)
    sims, ids, exclusions = _top_neighbours(
        vectors, pool, keys, top_n, space.metric, near_identity,
    )
    return NeighbourCache(
        key=cache_key(molecules, pool.tolist(), space, identity, top_n, near_identity),
        molecules=list(molecules),
        keys=keys,
        pool_rows=pool,
        neighbour_sims=sims,
        neighbour_ids=ids,
        space=space.name,
        identity=identity,
        top_n=top_n,
        near_identity=near_identity,
        exclusions=exclusions,
    )


def _paths(cache_dir: Path, key: str) -> tuple[Path, Path]:
    return cache_dir / f"{key}.npz", cache_dir / f"{key}.json"


def save_cache(cache: NeighbourCache, cache_dir: Path = CACHE_DIR) -> Path:
    """Write the artifact as `<key>.npz` plus a readable `<key>.json` sidecar. Returns the .npz path."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path, meta_path = _paths(cache_dir, cache.key)
    np.savez_compressed(
        npz_path,
        pool_rows=cache.pool_rows,
        neighbour_sims=cache.neighbour_sims,
        neighbour_ids=cache.neighbour_ids,
        molecules=np.array(cache.molecules, dtype=object),
        keys=np.array([k if k is not None else "" for k in cache.keys], dtype=object),
        allow_pickle=True,
    )
    meta_path.write_text(json.dumps({
        "version": CACHE_VERSION, "key": cache.key, "space": cache.space, "identity": cache.identity,
        "top_n": cache.top_n, "near_identity": cache.near_identity, "n_molecules": len(cache.molecules),
        "n_pool": len(cache.pool_rows), "exclusions": cache.exclusions,
    }, indent=2) + "\n")
    return npz_path


def load_cache(key: str, cache_dir: Path = CACHE_DIR) -> NeighbourCache | None:
    """Read a previously saved artifact, or None when it is absent or written by an older version."""
    npz_path, meta_path = _paths(cache_dir, key)
    if not npz_path.is_file() or not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get("version") != CACHE_VERSION or meta.get("key") != key:
        return None
    with np.load(npz_path, allow_pickle=True) as stored:
        return NeighbourCache(
            key=key,
            molecules=[str(s) for s in stored["molecules"]],
            keys=[str(s) or None for s in stored["keys"]],
            pool_rows=stored["pool_rows"],
            neighbour_sims=stored["neighbour_sims"],
            neighbour_ids=stored["neighbour_ids"],
            space=meta["space"],
            identity=meta["identity"],
            top_n=meta["top_n"],
            near_identity=meta["near_identity"],
            exclusions=meta.get("exclusions", {}),
        )


def load_or_build(
    molecules: Sequence[str],
    pool_rows: Sequence[int],
    *,
    space: SimilaritySpace,
    identity: IdentityScheme = "connectivity",
    top_n: int = DEFAULT_TOP_N,
    near_identity: float = NEAR_IDENTITY,
    cache_dir: Path = CACHE_DIR,
    rebuild: bool = False,
) -> tuple[NeighbourCache, bool]:
    """The cached neighbour lists for this molecule set, computing and saving them on a miss.

    Returns (cache, built), `built` saying whether this call did the work. Called once per run, before
    any model is fitted; every fold and every model afterwards reads the same artifact.
    """
    key = cache_key(molecules, sorted(set(int(r) for r in pool_rows)), space, identity, top_n, near_identity)
    if not rebuild:
        cached = load_cache(key, cache_dir)
        if cached is not None:
            return cached, False
    cache = build_cache(
        molecules, pool_rows, space=space, identity=identity, top_n=top_n, near_identity=near_identity,
    )
    save_cache(cache, cache_dir)
    return cache, True


# --- support -----------------------------------------------------------------------------------------


def _surviving(cache: NeighbourCache, nodes: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each node's cached list with the candidates `allowed` rejects zeroed: (similarities, pool positions)."""
    ids = cache.neighbour_ids[nodes]
    sims = cache.neighbour_sims[nodes].astype(float)
    usable = (ids >= 0) & allowed[np.clip(ids, 0, None)]
    return np.where(usable, sims, 0.0), np.where(usable, ids, 0)


def neighbourhood(
    cache: NeighbourCache, nodes: np.ndarray, allowed: np.ndarray, k: int = DEFAULT_K,
) -> tuple[np.ndarray, np.ndarray]:
    """The k best surviving neighbours of each node: (similarities, pool positions), both (n, k).

    Padding rows carry similarity 0, so they contribute nothing to any weighted statistic built on top.
    """
    sims, ids = _surviving(cache, nodes, allowed)
    order = np.argsort(-sims, axis=1)[:, :k]
    return np.take_along_axis(sims, order, axis=1), np.take_along_axis(ids, order, axis=1)


def read_across(
    weights: np.ndarray, positions: np.ndarray, pool_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The similarity-weighted mean and standard deviation of the neighbourhood's values.

    `weights`/`positions` come from `neighbourhood`, `pool_values` holds one value per pool position
    (a label, or an interval width). A molecule with no surviving neighbours gets (0, 0).
    """
    values = np.where(weights > 0.0, pool_values[positions], 0.0)
    total = weights.sum(axis=1)
    mean = np.divide((weights * values).sum(axis=1), total, out=np.zeros_like(total), where=total > 0.0)
    variance = np.divide(
        (weights * (values - mean[:, None]) ** 2).sum(axis=1), total,
        out=np.zeros_like(total), where=total > 0.0,
    )
    return mean, np.sqrt(variance)


def support(
    cache: NeighbourCache,
    nodes: np.ndarray,
    allowed: np.ndarray,
    *,
    k: int = DEFAULT_K,
    statistic: SupportStatistic = "topk_mean",
    threshold: float = DEFAULT_THRESHOLD,
    pool_labels: np.ndarray | None = None,
    predictions: np.ndarray | None = None,
) -> np.ndarray:
    """The support statistic for each of `nodes`, measured against the pool positions `allowed` keeps.

    `nodes` are node ids (from `NeighbourCache.node_ids`) and `allowed` is a boolean mask over
    `cache.pool_rows` — for an out-of-fold prediction, the rows the model actually fitted on. This is a
    filter over the cached lists, never a recomputation, which is what makes per-fold support cheap.

    Every statistic is oriented so that *higher means more trustworthy*, which is the direction
    `Shape.alpha` rises in. Two families:

      distance to the neighbourhood (label-free, computable for a blind molecule)
        topk_mean   mean of the k highest surviving similarities, zero-padded when fewer than k
                    survive, so a molecule with two close neighbours scores below one with five.
                    `k=1` is plain nearest-neighbour similarity.
        count       how many surviving neighbours clear `threshold`; the threshold mode compares this
                    against k. The one statistic not already a support score — it is a count.

      disagreement within the neighbourhood (needs `pool_labels`)
        spread      minus the similarity-weighted standard deviation of the k neighbours' labels. A
                    neighbourhood that contradicts itself is an activity cliff.
        gap         minus the distance from the model's own prediction to the neighbourhood's
                    similarity-weighted label mean, so it also needs `predictions`.

    On the CYP challenge data none of them predicts out-of-fold error; see the README. The choice is exposed
    because that is a statement about that dataset, measurable again on the next one, not a law.
    """
    nodes = np.asarray(nodes, dtype=np.int64)
    out = np.zeros(len(nodes), dtype=float)
    known = nodes >= 0
    if not known.any():
        return out
    if statistic == "count":
        sims, _ = _surviving(cache, nodes[known], allowed)
        out[known] = (sims >= threshold).sum(axis=1)
        return out
    weights, positions = neighbourhood(cache, nodes[known], allowed, k)
    if statistic == "topk_mean":
        out[known] = weights.sum(axis=1) / k
        return out
    if pool_labels is None:
        raise ValueError(f"the {statistic!r} support statistic needs the pool's labels")
    mean, deviation = read_across(weights, positions, np.asarray(pool_labels, dtype=float))
    if statistic == "spread":
        out[known] = -deviation
        return out
    if statistic == "gap":
        if predictions is None:
            raise ValueError("the 'gap' support statistic needs the predictions it measures against")
        out[known] = -np.abs(np.asarray(predictions, dtype=float)[known] - mean)
        return out
    raise ValueError(f"unknown support statistic {statistic!r}; choose from {', '.join(STATISTICS)}")


def interval_attenuation(
    cache: NeighbourCache,
    nodes: np.ndarray,
    allowed: np.ndarray,
    pool_widths: np.ndarray,
    scale: float,
    k: int = DEFAULT_K,
) -> np.ndarray:
    """`exp(-mean neighbour interval width / scale)`: how much to damp alpha when the neighbours are mushy.

    This is the *multiplicative* use of the label confidence intervals, not a per-neighbour weighting.
    Weighting the neighbours themselves by inverse interval width was measured by another entrant to
    hurt when correctly implemented; damping the whole correction when the retrieved labels are wide
    is the safer relative, and leaves a confident neighbourhood untouched. Off unless a scale is given.
    """
    nodes = np.asarray(nodes, dtype=np.int64)
    out = np.ones(len(nodes), dtype=float)
    known = nodes >= 0
    if not known.any() or scale <= 0.0:
        return out
    weights, positions = neighbourhood(cache, nodes[known], allowed, k)
    mean, _ = read_across(weights, positions, np.asarray(pool_widths, dtype=float))
    out[known] = np.exp(-mean / scale)
    return out


def nearest(
    cache: NeighbourCache, nodes: np.ndarray, allowed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Each node's single nearest available neighbour: (similarity, that neighbour's node id).

    The node id is -1 where nothing survived the pool mask or the molecule is not in the cache. This
    is what a per-molecule report quotes so a flagged row can be checked by eye.
    """
    nodes = np.asarray(nodes, dtype=np.int64)
    similarity = np.zeros(len(nodes), dtype=float)
    neighbour = np.full(len(nodes), -1, dtype=np.int64)
    known = nodes >= 0
    if not known.any():
        return similarity, neighbour
    sims, positions = neighbourhood(cache, nodes[known], allowed, 1)
    best = sims[:, 0]
    similarity[known] = best
    found = best > 0.0
    chosen = np.where(found, cache.pool_rows[positions[:, 0]], -1)
    neighbour[np.flatnonzero(known)] = chosen
    return similarity, neighbour


def matched_support(
    cache: NeighbourCache,
    nodes: np.ndarray,
    allowed_per_fold: Sequence[np.ndarray],
    **kwargs,
) -> np.ndarray:
    """Support averaged over each fold's pool, for molecules predicted from the *whole* training set.

    An out-of-fold support value is measured against a pool with one fold removed; a validation or
    blind molecule is predicted by models that between them saw everything, so its support against
    the full pool is systematically higher. Fitting alpha's knees on the first distribution and
    applying them to the second shrinks too little exactly where the run is being scored.

    The fix is to sample the two the same way: measure the validation and blind molecules against
    each fold's pool in turn and average, which puts them on the out-of-fold scale. It costs one
    cheap filter per fold and no new neighbour search. `--nn-pool-matching full` turns it off and
    measures against everything, which is the larger and more optimistic number.
    """
    values = [support(cache, nodes, allowed, **kwargs) for allowed in allowed_per_fold]
    return np.mean(np.stack(values), axis=0) if values else np.zeros(len(nodes))


def shallow_rows(
    cache: NeighbourCache, nodes: np.ndarray, allowed: np.ndarray, k: int = DEFAULT_K,
) -> int:
    """How many of `nodes` have fewer than k surviving neighbours in their cached list.

    A non-zero count means the cached lists are too shallow for this pool and the support statistic is
    being padded with zeros it should not be; the fix is a larger `--nn-support-top-n`.
    """
    nodes = np.asarray(nodes, dtype=np.int64)
    known = nodes[nodes >= 0]
    if not len(known):
        return 0
    ids = cache.neighbour_ids[known]
    usable = (ids >= 0) & allowed[np.clip(ids, 0, None)]
    return int((usable.sum(axis=1) < k).sum())


# --- shrinkage ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Shape:
    """The shrinkage curve: `alpha` as a function of the support statistic.

    `floor` is how much of the prediction survives at no support at all (0 means fall all the way back
    on the prior, 1 means never shrink). `lo`/`hi` are the ramp's ends, `mid`/`width` the logistic's
    centre and scale, and `cutoff` the support value the threshold mode steps at: a molecule scoring
    below it is shrunk to `floor`, everything else is left alone.

    `cutoff` is a value of whatever statistic is in use, not a similarity. With `count` it is a
    neighbour count (the original "5 neighbours above Tanimoto 0.9" rule is `cutoff=5` on that
    statistic); with `topk_mean` or `spread` it is a value of that statistic, which is what
    `solve_cutoff` fills in from a target flagged fraction.
    """

    mode: ShrinkageMode = "ramp"
    floor: float = 0.0
    lo: float = 0.0
    hi: float = 1.0
    mid: float = 0.5
    width: float = 0.1
    cutoff: float = float(DEFAULT_K)

    def alpha(self, values: np.ndarray) -> np.ndarray:
        """The retained fraction for each support value, in [floor, 1]."""
        values = np.asarray(values, dtype=float)
        if self.mode == "threshold":
            return np.where(values >= self.cutoff, 1.0, self.floor)
        if self.mode == "logistic":
            width = max(self.width, 1e-9)
            rising = 1.0 / (1.0 + np.exp(-(values - self.mid) / width))
        else:
            span = self.hi - self.lo
            if span <= 0.0:  # degenerate ramp: a step at the knee
                rising = (values >= self.hi).astype(float)
            else:
                rising = np.clip((values - self.lo) / span, 0.0, 1.0)
        return self.floor + (1.0 - self.floor) * rising

    def describe(self) -> str:
        """A one-line rendering of the fitted curve for the run log."""
        if self.mode == "threshold":
            return f"threshold(support>={self.cutoff:.4g}, floor={self.floor:.2f})"
        if self.mode == "logistic":
            return f"logistic(mid={self.mid:.3f}, width={self.width:.3f}, floor={self.floor:.2f})"
        return f"ramp(lo={self.lo:.3f}, hi={self.hi:.3f}, floor={self.floor:.2f})"


def shrink(predictions: np.ndarray, prior: float, alpha: np.ndarray) -> np.ndarray:
    """`prior + alpha * (prediction - prior)`, per molecule."""
    predictions = np.asarray(predictions, dtype=float)
    return prior + np.asarray(alpha, dtype=float) * (predictions - prior)


def objective(name: str, actual: np.ndarray, predicted: np.ndarray) -> float:
    """One of `OBJECTIVES`, lower being better. ST-RAE is the evaluator's own relative absolute error."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if name == "rmse":
        return float(np.sqrt(np.mean((actual - predicted) ** 2)))
    error = float(np.abs(actual - predicted).sum())
    if name == "mae":
        return error / max(len(actual), 1)
    deviation = float(np.abs(actual - actual.mean()).sum())
    return error / deviation if deviation > 0.0 else float("nan")


def solve_cutoff(values: np.ndarray, fraction: float) -> float:
    """The support value below which `fraction` of `values` sits: the threshold, calibrated by quantile.

    A fixed similarity threshold is a statement about chemistry, and on a set with no near-duplicates
    it is a statement that comes out the same for every molecule — "5 neighbours above Tanimoto 0.9"
    flags 100% of the CYP data, which is a constant, not a flag. Asking instead for "the least
    supported 20%" always produces a flag that discriminates, whatever the support distribution turns
    out to look like, which is the precondition for the flag carrying any information at all.

    What it does not do is make the flag *informative*; it only makes it non-degenerate. Whether the
    worst-supported fifth is a better fifth to shrink than a random fifth is a separate question, and
    the `oof_after_random` control in `shrink_predictions` is what answers it.
    """
    values = np.asarray(values, dtype=float)
    if not len(values):
        return float("-inf")
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"the flagged fraction must be strictly between 0 and 1, got {fraction}")
    return float(np.quantile(values, fraction))


#: A flag this one-sided is not discriminating between molecules, whatever it claims to measure.
DEGENERATE_FRACTION = 0.01


def degenerate_flag(values: np.ndarray, cutoff: float, label: str) -> str | None:
    """A warning when `cutoff` flags almost every molecule in `values`, or almost none.

    This is the check that would have caught the original "5 neighbours above Tanimoto 0.9" rule on
    sight: it flagged 100% of every split, so every molecule got the same treatment and the flag was a
    constant wearing a threshold's clothes. A fixed cutoff is a property of the molecule rather than
    of the cohort, which is what makes it the better default — but it is also what lets it land
    entirely off the end of a statistic's range without anything going visibly wrong.
    """
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    flagged = float((values < cutoff).mean())
    if DEGENERATE_FRACTION <= flagged <= 1.0 - DEGENERATE_FRACTION:
        return None
    return (
        f"[nn-support] a cutoff of {cutoff:.4g} flags {100 * flagged:.1f}% of {label}, so it is not "
        f"telling molecules apart (the statistic runs {values.min():.4g} to {values.max():.4g}, median "
        f"{np.median(values):.4g}). Pick a cutoff inside that range, or use --nn-support-flag-fraction "
        "to solve for one"
    )


def _grid(mode: ShrinkageMode, values: np.ndarray, cutoff: float) -> list[Shape]:
    """The shapes a fit searches over, with the support distribution setting the scale of the knobs."""
    floors = [round(0.1 * step, 2) for step in range(11)]
    if mode == "threshold":
        # The cutoff is given, not searched: either the rule's neighbour count or a solved quantile.
        # Only how hard a flagged molecule is shrunk is fitted.
        return [Shape(mode=mode, floor=f, cutoff=cutoff) for f in floors]
    if mode == "logistic":
        mids = np.quantile(values, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9]) if len(values) else np.zeros(6)
        spread = float(np.std(values)) if len(values) else 1.0
        widths = [max(spread * scale, 1e-6) for scale in (0.1, 0.25, 0.5, 1.0)]
        return [
            Shape(mode=mode, floor=f, mid=float(m), width=w)
            for f in floors for m in np.unique(mids) for w in widths
        ]
    lows = np.quantile(values, [0.0, 0.05, 0.1, 0.25, 0.5]) if len(values) else np.zeros(5)
    highs = np.quantile(values, [0.5, 0.75, 0.9, 1.0]) if len(values) else np.ones(4)
    return [
        Shape(mode=mode, floor=f, lo=float(lo), hi=float(hi))
        for f in floors for lo in np.unique(lows) for hi in np.unique(highs) if hi > lo
    ]


def fit_shape(
    values: np.ndarray,
    predictions: np.ndarray,
    actual: np.ndarray,
    *,
    mode: ShrinkageMode = "ramp",
    metric: str = "st-rae",
    cutoff: float = float(DEFAULT_K),
) -> tuple[Shape, float, float]:
    """The shrinkage curve minimising `metric` on held-out predictions.

    Returns (shape, score before, score after). A grid search, not a gradient fit: the objective is a
    piecewise-flat function of the knee positions (they only matter where molecules sit), and the grid
    is a few hundred points evaluated in O(n) each, so the whole fit costs less than one model fit.

    The caller is responsible for the honesty of the rows passed in. `shrinkage()` fits each fold's
    curve on the *other* folds, as `recalibrate.recalibrate` does, so cross-validation metrics are
    never scored on the rows that chose the curve.
    """
    baseline = objective(metric, actual, predictions)
    prior = float(np.mean(actual)) if len(actual) else 0.0
    best, best_score = Shape(mode=mode, floor=1.0, cutoff=cutoff), baseline
    for shape in _grid(mode, values, cutoff):
        score = objective(metric, actual, shrink(predictions, prior, shape.alpha(values)))
        if np.isfinite(score) and score < best_score:
            best, best_score = shape, score
    return best, baseline, best_score


def _randomised(
    predictions: dict[int, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    applied: dict[int, tuple[np.ndarray, float]],
    metric: str,
    seed: int = 0,
) -> float:
    """Score the fitted shrinkage with its alpha values permuted across molecules, fold by fold.

    `applied` holds, per fold, the alpha each molecule actually received and the prior it was shrunk
    toward. Permuting alpha within the fold keeps the multiset of adjustments exactly as fitted — the
    same number of molecules shrunk, each by the same amount — and changes only which molecule gets
    which. The gap between this and the real score is the whole of what the support statistic bought.
    """
    rng = np.random.default_rng(seed)
    scored = np.empty(len(y))
    for fold, prediction in predictions.items():
        fold_alpha, fold_prior = applied[fold]
        scored[folds == fold] = shrink(prediction, fold_prior, rng.permutation(fold_alpha))
    return objective(metric, y, scored)


def shrink_predictions(
    out: dict,
    y: np.ndarray,
    folds: np.ndarray,
    oof_support: np.ndarray,
    val_support: np.ndarray,
    blind_support: np.ndarray | None,
    *,
    mode: ShrinkageMode = "ramp",
    metric: str = "st-rae",
    cutoff: float = float(DEFAULT_K),
    shape: Shape | None = None,
    attenuation: dict[str, np.ndarray] | None = None,
) -> tuple[dict, Shape, dict[str, float]]:
    """Shrink one prediction set ({"val", "blind", "holdout"}) toward the training mean by support.

    The curve is fitted on every fold's held-out predictions and applied to the validation and blind
    rows, with the pooled training mean as the prior. Each fold's own held-out predictions are shrunk
    with a curve fitted on the *other* folds and a prior taken from the other folds' labels, so
    cross-validation metrics on the result are not scored on the rows that chose the curve — the
    protocol `recalibrate.recalibrate` uses for its affine map. Pass `shape` to apply a fixed curve
    instead of fitting one.

    `oof_support` must already be fold-honest: row i's support measured against a pool with row i's
    own fold removed. `attenuation` optionally supplies a per-molecule multiplier on alpha for each of
    "oof", "val" and "blind" (see `interval_attenuation`). Returns the shrunk set, the curve applied
    to val/blind, and a small report.
    """
    damp = attenuation or {}

    def alpha(curve: Shape, values: np.ndarray, split: str, rows: np.ndarray | None = None) -> np.ndarray:
        factor = damp.get(split)
        scaled = curve.alpha(values)
        return scaled if factor is None else scaled * (factor if rows is None else factor[rows])

    def held_out(values: np.ndarray) -> float:
        """Score the per-fold protocol on `values`, each fold shrunk by a curve fitted without it."""
        scored = np.empty(len(y))
        for fold, prediction in out["holdout"].items():
            rest = folds != fold
            curve, _, _ = fit_shape(
                values[rest], pooled[rest], y[rest], mode=mode, metric=metric, cutoff=cutoff,
            )
            fold_mean = float(np.mean(y[rest])) if rest.any() else float(np.mean(y))
            scored[folds == fold] = shrink(
                prediction, fold_mean, alpha(curve, values[folds == fold], "oof", folds == fold),
            )
        return objective(metric, y, scored)

    pooled = np.empty(len(y))
    for k, pred in out["holdout"].items():
        pooled[folds == k] = pred
    prior = float(np.mean(y)) if len(y) else 0.0
    if shape is None:
        fitted, before, after = fit_shape(
            oof_support, pooled, y, mode=mode, metric=metric, cutoff=cutoff,
        )
    else:
        fitted = shape
        before = objective(metric, y, pooled)
        after = objective(metric, y, shrink(pooled, prior, alpha(shape, oof_support, "oof")))
    holdout = {}
    applied: dict[int, tuple[np.ndarray, float]] = {}  # fold -> (alpha actually applied, that fold's prior)
    for k, pred in out["holdout"].items():
        rest = folds != k
        fold_shape = shape
        if fold_shape is None:
            fold_shape, _, _ = fit_shape(
                oof_support[rest], pooled[rest], y[rest], mode=mode, metric=metric, cutoff=cutoff,
            )
        fold_prior = float(np.mean(y[rest])) if rest.any() else prior
        fold_alpha = alpha(fold_shape, oof_support[folds == k], "oof", folds == k)
        applied[k] = (fold_alpha, fold_prior)
        holdout[k] = shrink(pred, fold_prior, fold_alpha)
    val_alpha = alpha(fitted, val_support, "val")
    blind_alpha = (
        None if out["blind"] is None or blind_support is None else alpha(fitted, blind_support, "blind")
    )
    shrunk = {
        "val": shrink(out["val"], prior, val_alpha),
        "blind": None if blind_alpha is None else shrink(out["blind"], prior, blind_alpha),
        "holdout": holdout,
    }
    honest = np.empty(len(y))
    oof_alpha = np.empty(len(y))
    for k, pred in holdout.items():
        honest[folds == k] = pred
        oof_alpha[folds == k] = applied[k][0]
    report = {
        "prior": prior,
        "oof_before": before,
        # Scored on the per-fold curves, each fitted without the fold it is applied to. The in-sample
        # number is always better and always flatters: a few hundred grid points fitted on the same
        # rows they are scored on buy about half a percent on pure noise, which is the whole of what a
        # null result looks like from the inside.
        "oof_after": objective(metric, y, honest),
        "oof_after_in_sample": after,
        # The control, run on every call rather than behind a flag, because without it the headline
        # number cannot be read. Shrinking a noisy unbiased prediction toward the mean lowers absolute
        # error *whatever* decides which molecules get shrunk — that is James-Stein, not applicability
        # domain. Permuting the support values across molecules keeps the amount of shrinkage the fit
        # chooses and destroys the pairing, so whatever the control also scores was never about the
        # chemistry. Only `oof_after` beating `oof_after_shuffled` is evidence for this flag.
        "oof_after_shuffled": held_out(shuffled(oof_support, 0)),
        # The sharper control, and the one that matters once a flag actually discriminates. It takes
        # the alpha each fold's own fitted curve assigned and permutes *that* across the fold's
        # molecules. The number of molecules shrunk and the amount each is shrunk by are held exactly
        # as fitted; only which molecules receive it is randomised. Where the mode is `threshold`
        # this is precisely "shrink a randomly chosen X% by the same amount". If `oof_after` does not
        # beat this, the support statistic is not picking better molecules than a coin would.
        "oof_after_random": _randomised(out["holdout"], y, folds, applied, metric),
        # The alpha each molecule actually received, per split, so a per-molecule report can say what
        # was done to it rather than only how many rows were touched.
        "alpha": {"train": oof_alpha, "validation": val_alpha, "test": blind_alpha},
        "raw": {"train": pooled, "validation": out["val"], "test": out["blind"]},
        "mean_alpha": float(np.mean(alpha(fitted, oof_support, "oof"))) if len(oof_support) else 1.0,
        "flagged_fraction": (
            float(np.mean(alpha(fitted, oof_support, "oof") <= fitted.floor + 1e-9))
            if len(oof_support) else 0.0
        ),
    }
    return shrunk, fitted, report


# --- reporting -----------------------------------------------------------------------------------------


def distribution(values: np.ndarray) -> dict[str, float]:
    """Min, quantiles and mean of a support distribution, for the per-split report."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {k: float("nan") for k in ("min", "q05", "q25", "median", "q75", "max", "mean")}
    quantiles = np.quantile(values, [0.05, 0.25, 0.5, 0.75])
    return {
        "min": float(values.min()), "q05": float(quantiles[0]), "q25": float(quantiles[1]),
        "median": float(quantiles[2]), "q75": float(quantiles[3]), "max": float(values.max()),
        "mean": float(values.mean()),
    }


def premise_check(values: np.ndarray, predictions: np.ndarray, actual: np.ndarray) -> float:
    """Spearman rho between a support statistic and absolute out-of-fold error: the premise, measured.

    The flag is only worth switching on where this is solidly negative — more support, less error. A
    value near zero says the statistic does not know which molecules the model gets wrong, and no
    shaping of alpha can recover information that is not in the input. A *positive* value says it is
    pointing the wrong way, and shrinking on it would move the confident predictions that happen to
    be right. Reported per target, before anything is shrunk.
    """
    from scipy import stats

    values = np.asarray(values, dtype=float)
    error = np.abs(np.asarray(actual, dtype=float) - np.asarray(predictions, dtype=float))
    if len(values) < 3 or values.std() == 0.0 or error.std() == 0.0:
        return float("nan")
    return float(stats.spearmanr(values, error).statistic)


def shuffled(values: np.ndarray, seed: int) -> np.ndarray:
    """`values` permuted across molecules: the control that separates support from a global shrink.

    If shuffled support buys as much as the real thing, nothing has been learned about *which*
    molecules to distrust, and the gain is only the average amount of shrinkage — which an affine
    recalibration delivers more directly and with one parameter fewer.
    """
    permuted = np.array(values, dtype=float, copy=True)
    np.random.default_rng(seed).shuffle(permuted)
    return permuted


#: Columns of the per-split support report, written by `--nn-support-report`.
REPORT_COLUMNS = (
    "target", "split", "n", "cutoff", "flagged", "flagged_pct", "unsupported_rule", "unsupported_rule_pct",
    "min", "q05", "q25", "median", "q75", "max", "mean",
)


def report_rows(
    blocks: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    shapes: dict[str, Shape],
    rule_count: int = DEFAULT_K,
) -> list[dict[str, object]]:
    """One row per (target, split) of support statistics, flag counts and the raw-rule count.

    `blocks` maps (target, split) to (support statistic, neighbour count at the rule's threshold);
    `shapes` gives each target's fitted curve, which decides what counts as flagged: a molecule whose
    alpha sits at the floor, i.e. one the curve shrinks as hard as it shrinks anything. `rule_count`
    is the literal "fewer than k neighbours above the threshold" rule, reported beside it in every
    mode, because that is the question that was asked even where the fitted curve answers another.

    `cutoff` is the curve's own step in threshold mode (so a quantile-calibrated run shows what the
    flagged fraction came out to in units of the statistic) and blank otherwise.
    """
    rows: list[dict[str, object]] = []
    for (target, split), (values, counts) in blocks.items():
        curve = shapes.get(target, Shape())
        alpha = curve.alpha(values)
        flagged = int((alpha <= curve.floor + 1e-9).sum())
        rule = int((counts < rule_count).sum())
        rows.append({
            "target": target, "split": split, "n": len(values),
            "cutoff": curve.cutoff if curve.mode == "threshold" else "",
            "flagged": flagged, "flagged_pct": 100.0 * flagged / max(len(values), 1),
            "unsupported_rule": rule, "unsupported_rule_pct": 100.0 * rule / max(len(values), 1),
            **distribution(values),
        })
    return rows


#: Columns of the per-molecule report, written beside the summary. One row per scored molecule per
#: (target, model, input): the summary says how many were flagged, this says which, and why.
#:
#: `support` is the statistic the run shrinks on and `cutoff` what it was compared against, so
#: `flagged` is reproducible from the row. `nn_similarity` and `nn_id` are the single nearest training
#: neighbour that was actually available to this molecule — its own fold's pool for a training row,
#: the whole training split for a validation or blind one — which is what makes a flagged row
#: checkable by hand: "flagged, nearest neighbour is X at 0.19" is a claim someone can look at.
MOLECULE_COLUMNS = (
    "molecule", "smiles", "target", "split", "model", "input",
    "support", "cutoff", "flagged", "alpha", "nn_similarity", "nn_id",
    "y_true", "prediction_raw", "prediction_shrunk",
)


def write_report(path: Path, rows: list[dict[str, object]], columns: Sequence[str] = REPORT_COLUMNS) -> None:
    """Write a support report as a CSV with `columns` (the per-split summary by default)."""
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def add_arguments(parser, run_dir_sentinel=None) -> None:
    """Add the `--nn-*` flags to an argparse parser, so every CLI spells them the same way.

    `run_dir_sentinel` is the caller's "write this into the run folder" marker, which becomes the
    default destination for the support reports.
    """
    parser.add_argument(
        "--nn-uncertainty-scaling",
        action="store_true",
        help="Shrink each prediction toward the per-target training mean by how well the molecule is "
        "supported by its nearest training neighbours: p' = prior + alpha(support) * (p - prior). The "
        "shrunk predictions are what the run exports, and each model is also scored unshrunk for "
        "comparison. Requires --nfolds: the curve is fitted on out-of-fold predictions",
    )
    parser.add_argument(
        "--nn-support-statistic",
        default="topk_mean",
        choices=list(STATISTICS),
        help="What is measured, all oriented so higher means more trustworthy: 'topk_mean' (default) is the "
        "mean of the k nearest training neighbours' similarities and 'count' how many clear "
        "--nn-support-threshold, both label-free; 'spread' is minus the similarity-weighted standard "
        "deviation of those neighbours' labels and 'gap' minus the distance from the prediction to their "
        "weighted mean, both of which read the neighbourhood's labels. None of them predicts out-of-fold "
        "error on the CYP challenge data; see the README",
    )
    parser.add_argument(
        "--nn-pool-matching",
        default="matched",
        choices=["matched", "full"],
        help="How validation and blind support are measured against the training pool. 'matched' (default) "
        "averages over each fold's pool, putting them on the same scale as the out-of-fold values the curve "
        "was fitted on; 'full' measures against the whole training set, which reads systematically higher and "
        "makes the fitted shrinkage too weak at prediction time",
    )
    parser.add_argument(
        "--nn-interval-attenuation",
        type=float,
        default=None,
        metavar="SCALE",
        help="Multiply alpha by exp(-mean neighbour confidence-interval width / SCALE), damping the whole "
        "correction where the retrieved labels are mushy. Off by default, and deliberately not a per-neighbour "
        "inverse-width weighting, which another entrant measured to hurt",
    )
    parser.add_argument(
        "--nn-support-mode",
        default="ramp",
        choices=list(MODES),
        help="Shape of alpha(support): 'ramp' (default) rises linearly from a floor at --nn-shrinkage-range's "
        "low end to 1 at its high end; 'logistic' is the same rise as a smooth sigmoid; 'threshold' steps at a "
        "single cutoff, shrinking everything below it to the floor and leaving the rest untouched. The "
        "threshold's step is --nn-support-cutoff, or a quantile solved from --nn-support-flag-fraction",
    )
    parser.add_argument(
        "--nn-support-k",
        type=int,
        default=DEFAULT_K,
        help=f"Neighbours averaged into the support statistic, and the count the threshold rule needs (default: {DEFAULT_K})",
    )
    parser.add_argument(
        "--nn-support-threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Similarity a *neighbour* must clear to be counted by the 'count' statistic, and the cutoff the "
        f"'fewer than k neighbours above this' rule is reported against (default: {DEFAULT_THRESHOLD}). This is "
        f"not the step the threshold mode takes; that is --nn-support-cutoff",
    )
    parser.add_argument(
        "--nn-support-cutoff",
        type=float,
        default=DEFAULT_CUTOFF,
        metavar="SUPPORT",
        help=f"The support value the threshold mode steps at: a molecule below it is shrunk to the floor, one "
        f"above it is left alone (default: {DEFAULT_CUTOFF}). Unlike --nn-support-flag-fraction this does not "
        f"depend on the blind set, so the same rule applies to every split and the flag is a property of the "
        f"molecule rather than of the cohort it arrived in. {DEFAULT_CUTOFF} suits 'topk_mean', whose median on "
        f"the CYP challenge data is about 0.30, so the number is dataset-specific; the label-based statistics "
        f"are negative-valued and need their own cutoff",
    )
    parser.add_argument(
        "--nn-support-flag-fraction",
        type=float,
        default=None,
        metavar="FRACTION",
        help="Solve the threshold mode's cutoff as a quantile instead of taking --nn-support-cutoff: 0.2 flags "
        "the least-supported 20%% of --nn-support-flag-population. Useful for a statistic whose scale you do not "
        "know in advance, but the cutoff then depends on whichever molecules that population holds, so the same "
        "molecule can be flagged or not depending on what arrived with it. Requires --nn-support-mode threshold",
    )
    parser.add_argument(
        "--nn-support-flag-population",
        default="test",
        choices=["test", "pooled"],
        help="Which molecules the flagged fraction is a fraction *of*: 'test' (default) takes the quantile over "
        "the blind set alone, which is what the flag is applied to at prediction time but makes the cutoff depend "
        "on the blind molecules; 'pooled' takes it over the training, validation and blind molecules together, "
        "which keeps the blind set out of the calibration. 'test' needs --predict-blind",
    )
    parser.add_argument(
        "--nn-similarity",
        default=DEFAULT_SPACE,
        metavar="SPACE",
        help=f"Neighbourhood metric: {', '.join(SPACES)} (Tanimoto on binarized fingerprints), or "
        f"embed:<representation> for cosine over any registered input (default: {DEFAULT_SPACE}, which is "
        "what the reference work used)",
    )
    parser.add_argument(
        "--nn-identity",
        default="connectivity",
        choices=["connectivity", "stereo"],
        help="Structure-identity key excluded from a molecule's own support: 'connectivity' (default) is the "
        "InChIKey's first block, which collapses salts, charge states, tautomers and stereoisomers onto one key "
        "(ECFP4 cannot tell stereoisomers apart, so a twin would score 1.0 while carrying a different label); "
        "'stereo' is the full InChIKey, for a similarity space that does see chirality",
    )
    parser.add_argument(
        "--nn-support-top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help=f"How deep each molecule's cached neighbour list is (default: {DEFAULT_TOP_N}). It must stay well "
        "above --nn-support-k, because a fold's pool is a subset of the cached candidates",
    )
    parser.add_argument(
        "--nn-shrinkage-floor",
        type=float,
        default=None,
        metavar="ALPHA",
        help="Fraction of the prediction kept at no support at all. Left unset it is fitted on out-of-fold "
        "predictions; 0 means an unsupported molecule falls all the way back on the prior",
    )
    parser.add_argument(
        "--nn-shrinkage-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("LO", "HI"),
        help="Support values the ramp rises between (or, for 'logistic', its centre and width). Left unset "
        "both ends are fitted on out-of-fold predictions, which is the point of the flag",
    )
    parser.add_argument(
        "--nn-support-objective",
        default="st-rae",
        choices=list(OBJECTIVES),
        help="Metric the shrinkage curve is fitted against (default: st-rae, the evaluator's relative absolute error)",
    )
    parser.add_argument(
        "--nn-support-shuffle",
        action="store_true",
        help="Control: permute the support values across molecules before shrinking. If this scores as well as "
        "the real thing, the gain is a global shrink and not applicability-domain information",
    )
    parser.add_argument(
        "--nn-support-report",
        type=Path,
        default=run_dir_sentinel,
        metavar="CSV",
        help="Where the support reports are written. With --nn-uncertainty-scaling they go to the run folder "
        "by default, as nn_support.csv (the per-split distribution and flag counts) and "
        "nn_support_molecules.csv beside it (one row per scored molecule: its support, the cutoff, whether it "
        "was flagged, the alpha applied, its nearest available training neighbour, and the raw and shrunk "
        "prediction). Pass a path to write them elsewhere, or --no-nn-support-report to write neither",
    )
    parser.add_argument(
        "--no-nn-support-report",
        action="store_const",
        const=None,
        dest="nn_support_report",
        help="Do not write the support reports, even with --nn-uncertainty-scaling on",
    )
    parser.add_argument(
        "--nn-support-cache-dir",
        type=Path,
        default=CACHE_DIR,
        help=f"Folder holding the cached neighbour lists (default: {CACHE_DIR})",
    )
    parser.add_argument(
        "--nn-support-rebuild",
        action="store_true",
        help="Recompute the neighbour cache even when an artifact for this molecule set already exists",
    )


def cutoff_from_args(args, population: np.ndarray) -> float:
    """The threshold mode's step: the fixed `--nn-support-cutoff`, or one solved from a flagged fraction.

    The fixed cutoff is the default, and the reason is that it does not depend on the blind set. A
    quantile is a property of whichever cohort it was taken over, so the same molecule is flagged or
    not depending on what arrived alongside it — which is why a cutoff calibrated to flag a fifth of
    this blind set flags a third to a half of the training rows. A fixed number applies one rule to
    every split and makes the flag a property of the molecule.

    `population` is only consulted when `--nn-support-flag-fraction` asks for the quantile path.
    """
    if args.nn_support_flag_fraction is None:
        return float(args.nn_support_cutoff)
    return solve_cutoff(population, args.nn_support_flag_fraction)


def shape_from_args(args, cutoff: float) -> Shape | None:
    """The fixed curve the flags pin down, or None when any knob is left to the out-of-fold fit.

    The cutoff is never fitted — it is either the rule's neighbour count or a solved quantile — so it
    is passed in and carried onto whatever shape comes back. Only `floor` and, for the continuous
    modes, the knee positions can be left to the fit.
    """
    if args.nn_support_mode == "threshold":
        if args.nn_shrinkage_floor is None:
            return None
        return Shape(mode="threshold", floor=args.nn_shrinkage_floor, cutoff=cutoff)
    if args.nn_shrinkage_floor is None or args.nn_shrinkage_range is None:
        return None
    lo, hi = args.nn_shrinkage_range
    if args.nn_support_mode == "logistic":
        return Shape(mode="logistic", floor=args.nn_shrinkage_floor, mid=lo, width=hi, cutoff=cutoff)
    return Shape(mode="ramp", floor=args.nn_shrinkage_floor, lo=lo, hi=hi, cutoff=cutoff)
