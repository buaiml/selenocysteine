"""Nearest-neighbour read-across features: what a molecule's closest labelled neighbours
got *wrong*, relative to a base model.

Selected as `nn_features` (or `nn_features[key=value,...]`) wherever an input name is
accepted. Unlike every other representation here these columns are built from the
training *labels*, so this is a :class:`SupervisedRepresentation`: it must be given the
fold's candidate pool and is never served from the SMILES-keyed feature cache. See
THIRD_PARTY_NOTICES.md for what was taken from Jackson Burns' challenge entry.

Three columns per scored target, in the spec's target order:

  nn_resid    similarity^power weighted mean of each neighbour's *residual*, its label
              minus the base model's own out-of-fold prediction for it. A plain label
              mean is what a tabular model can mostly already infer from the structural
              features it has; the residual is the part the base model is demonstrably
              missing, so it is the only part worth handing back.
  nn_disp     weighted standard deviation of those same residuals: how much the
              neighbourhood disagrees with itself, i.e. how far to trust nn_resid.
  nn_support  how many candidates sit at or above `support_threshold` similarity. Local
              density, and the applicability-domain gate for the two columns above.

The retrieval space is `space`, which names any registered unsupervised input, with
Tanimoto for binary fingerprints and cosine over z-scored columns for everything else.
It defaults to `rdkit`, not the ECFP4 the original used.

That default comes from the read-across tables of `se data explore`, which on the CYP direct-inhibition
training set puts a 1-NN transferred label at 0.258 rank correlation with the truth under
RDKit descriptor cosine against 0.081 under ECFP4/Tanimoto, negative on one isoform.

**On that dataset the block itself measured as worth nothing, and the `rdkit` default
measured as the worst of the two spaces tried.** Against a LightGBM on RDKit descriptors,
5-fold scaffold CV, macro ST-RAE over the four CYP isoforms: base 0.8447,
+nn[space=rdkit] 0.8531, +nn[space=morgan] 0.8394 -- and the same block built on
*permuted* pool labels scores 0.8459 and 0.8473, statistically indistinguishable from the
real thing. Simply averaging two seeds of the base model (0.8421) beats every nn arm. The
columns behave as noise whether or not their labels are real.

Those are CYP numbers, against this repo's point-estimate ST-RAE rather than the
interval-aware metric the challenge scores on, and no other assay has been measured at
all. Treat both the null and the `rdkit` default as findings about one dataset.

Note what that does to the diagnostic: ECFP4 had the *worst* transfer correlation and the
*best* ablation, RDKit the reverse. A high transfer rho in a space whose axes the base
model already consumes does not survive being handed back to that model, so
the read-across table is a cheap way to rule a space out, not a way to rule one in. Ablate
before believing anything here, on any dataset.

Leakage control, in three layers:

  fold          the candidate pool is whatever the caller passes, which is the labelled
                rows outside the evaluation fold. The whole fold is excluded, not just
                the query. The base model's predictions for the pool are out-of-fold
                within the pool, so the residuals are not fitted values either.
  identity      every candidate sharing a structure-identity key with the query is
                blanked. The default key is the InChIKey connectivity block, which
                treats salts, stereoisomers, charge states and mobile-H tautomers of one
                skeleton as one structure, so a twin spelled differently cannot hand the
                query its own residual at similarity ~1.0.
  near-identity any candidate at or above `near_identity` similarity is blanked too,
                which catches twins the identity key misses.

Options, as `nn_features[space=rdkit,k=10,...]`:

  space             retrieval space: any registered input name (default `rdkit`)
  metric            `auto` (Tanimoto for 0/1 matrices, cosine otherwise), `tanimoto`
                    or `cosine`
  k                 neighbours behind both weighted statistics (default 10)
  power             similarity exponent in the weights (default 2.0)
  identity          `block` (InChIKey connectivity block, the default), `inchikey`
                    (full InChIKey, which keeps stereoisomers apart) or `none`
                    (positional self-exclusion only, which is what the original did)
  near_identity     similarity at or above which a candidate is blanked (default 0.999)
  support_threshold similarity the nn_support column counts above (default 0.5)
"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, Iterable, Sequence

import numpy as np
import polars as pl

from selenocysteine.representations.base import SupervisedRepresentation, Supervision

_SPEC = re.compile(r"^nn_features(?:\[(.*)\])?$")
_COLUMNS = ("nn_resid", "nn_disp", "nn_support")
_IDENTITY_STRATEGIES = ("none", "inchikey", "block")
_METRICS = ("auto", "tanimoto", "cosine")
# A blanked candidate must lose every comparison and never reach a mean, so it is -inf
# rather than Burns' -1.0: np.isfinite then separates "blanked" from merely "dissimilar".
_BLANK = -np.inf
_SIM_CACHE_VERSION = 2
# The similarity matrix is dense float32 and quadratic in the molecule count. Above this
# it is computed but not written out; see the report for where dense stops paying.
_MAX_SIM_CACHE_BYTES = 2 * 1024**3


@dataclass(frozen=True)
class NNOptions:
    """Everything that changes the emitted numbers, and therefore the cache key."""

    space: str = "rdkit"
    metric: str = "auto"
    k: int = 10
    power: float = 2.0
    identity: str = "block"
    near_identity: float = 0.999
    support_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"nn_features: k must be >= 1, got {self.k}")
        if self.power < 0:
            raise ValueError(f"nn_features: power must be >= 0, got {self.power}")
        if self.identity not in _IDENTITY_STRATEGIES:
            raise ValueError(f"nn_features: identity must be one of {_IDENTITY_STRATEGIES}, got {self.identity!r}")
        if self.metric not in _METRICS:
            raise ValueError(f"nn_features: metric must be one of {_METRICS}, got {self.metric!r}")
        if not 0.0 < self.near_identity <= 1.0:
            raise ValueError(f"nn_features: near_identity must be in (0, 1], got {self.near_identity}")


_PARSERS = {
    "space": str.strip, "metric": str.strip, "k": int, "power": float,
    "identity": str.strip, "near_identity": float, "support_threshold": float,
}


def parse_spec(name: str) -> NNOptions | None:
    """Return the options of an `nn_features` or `nn_features[key=value,...]` input name, or None.

    Raises ValueError, naming the offending key, for a spec that is recognisably
    `nn_features[...]` but carries an unknown or unparsable option: a typo must fail
    loudly rather than silently falling back to the defaults.
    """
    match = _SPEC.match(name)
    if match is None:
        return None
    body = (match.group(1) or "").strip()
    if not body:
        return NNOptions()
    values: dict[str, object] = {}
    for item in body.split(","):
        key, sep, raw = item.partition("=")
        key = key.strip()
        if not sep or key not in _PARSERS:
            raise ValueError(f"nn_features: unknown option {item.strip()!r}; choose from {sorted(_PARSERS)}")
        values[key] = _PARSERS[key](raw)
    return NNOptions(**values)  # type: ignore[arg-type]


def _space_features(universe: Sequence[str], options: NNOptions, cache_dir: Path | None) -> np.ndarray:
    """The retrieval space's feature matrix, through the ordinary SMILES-keyed feature cache.

    Imported here rather than at module scope because `data_tools.inputs` imports this
    module to register it; by call time the cycle is closed. The SMILES arriving here are
    already standardized, so the mode is pinned to `none` to keep them as they are while
    still sharing cache rows with the normal path. Without a cache directory the space is
    computed directly rather than defaulting to the project one: a caller that asked for
    no cache gets no cache, and no stray feature files.
    """
    from selenocysteine.data_tools.inputs import INPUT_REGISTRY, featurize

    frame = pl.DataFrame({"SMILES": list(universe)})
    if cache_dir is None:
        if options.space not in INPUT_REGISTRY:
            raise ValueError(f"nn_features: space {options.space!r} needs a cache directory to be built")
        return np.asarray(INPUT_REGISTRY[options.space](frame), dtype=np.float64)
    return np.asarray(
        featurize(frame, [options.space], cache_dir, standardization="none"), dtype=np.float64,
    )


def _similarity(features: np.ndarray, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the all-pairs similarity of a feature matrix and a mask of its usable rows.

    `auto` reads a 0/1 matrix as a fingerprint and uses Tanimoto, and anything else as a
    vector space and uses cosine over z-scored columns, so a descriptor block is compared
    on shape rather than on whichever column happens to have the largest units.
    """
    valid = np.isfinite(features).all(axis=1)
    values = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    if metric == "auto":
        binary = bool(np.isin(values[valid], (0.0, 1.0)).all()) if valid.any() else False
        metric = "tanimoto" if binary else "cosine"
    if metric == "tanimoto":
        bits = (values > 0).astype(np.float32)
        intersection = bits @ bits.T
        counts = bits.sum(axis=1)
        matrix = intersection / np.maximum(counts[:, None] + counts[None, :] - intersection, 1e-9)
    else:
        centred = values - values.mean(axis=0)
        centred /= np.maximum(centred.std(axis=0), 1e-9)
        centred /= np.maximum(np.linalg.norm(centred, axis=1, keepdims=True), 1e-9)
        matrix = centred @ centred.T
    return matrix.astype(np.float32), valid


def _sim_cache_key(universe: Sequence[str], options: NNOptions) -> str:
    """Hash the exact molecule set and the retrieval-space parameters behind a similarity matrix."""
    digest = hashlib.sha256()
    digest.update(json.dumps(
        {"version": _SIM_CACHE_VERSION, "space": options.space, "metric": options.metric}, sort_keys=True,
    ).encode("utf-8"))
    for smi in universe:
        digest.update(b"\0")
        digest.update(smi.encode("utf-8"))
    return digest.hexdigest()[:32]


def similarity_matrix(
    universe: Sequence[str], options: NNOptions, cache_dir: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the all-pairs similarity matrix over `universe` and a mask of usable molecules.

    Persisted under `<cache_dir>/nn_features` keyed by a hash of the exact molecule set
    *and* the retrieval space and metric, so changing either misses rather than silently
    reusing stale rows. It is dense float32 and quadratic: 5k molecules is ~92 MB, 25k is
    ~2.5 GB, which is where this stops being the right data structure. Over
    `_MAX_SIM_CACHE_BYTES` it is computed but not written.
    """
    key = _sim_cache_key(universe, options)
    folder = None if cache_dir is None else Path(cache_dir) / "nn_features"
    path = None if folder is None else folder / f"sim_{key}.npy"
    valid_path = None if folder is None else folder / f"sim_{key}.valid.npy"
    if path is not None and path.is_file() and valid_path.is_file():
        matrix, valid = np.load(str(path)), np.load(str(valid_path))
        if matrix.shape == (len(universe), len(universe)) and valid.shape == (len(universe),):
            print(f"[nn_features] {options.space} similarity from cache ({len(universe)} molecules, {path.name})")
            return matrix, valid
        print(f"[nn_features] ignoring {path.name}: it is {matrix.shape}, not {(len(universe), len(universe))}")

    matrix, valid = _similarity(_space_features(universe, options, cache_dir), options.metric)
    if path is not None:
        if matrix.nbytes > _MAX_SIM_CACHE_BYTES:
            print(f"[nn_features] not caching a {matrix.nbytes / 1024**3:.1f} GB matrix for {len(universe)} molecules")
        else:
            folder.mkdir(parents=True, exist_ok=True)
            np.save(str(path), matrix)
            np.save(str(valid_path), valid)
            (folder / f"sim_{key}.json").write_text(json.dumps(
                {"version": _SIM_CACHE_VERSION, "n_molecules": len(universe), **asdict(options)},
                indent=2, sort_keys=True,
            ))
            print(f"[nn_features] cached a {len(universe)}x{len(universe)} {options.space} matrix to {path}")
    return matrix, valid


def identity_keys(smiles: Sequence[str], strategy: str) -> list[str | None]:
    """Return a structure-identity key per molecule, or None where RDKit could not build one.

    `block` is the InChIKey's connectivity block, the same key this project already uses
    to keep related molecules inside one fold: it treats salt forms, stereoisomers,
    charge states and mobile-H tautomers of one skeleton as the same structure, which is
    what makes it the right blanking key. It does miss aliphatic keto/enol pairs, which
    InChI does not normalize; on this dataset there are none. `inchikey` is the full key,
    which keeps stereoisomers apart. Which of the two is right is a judgement call and not
    a universal one: enantiomers can be near-identical or wildly different in the same
    assay (quinidine and quinine share a block and differ by 2.56 log units on CYP2D6), so
    collapsing them removes a twin on one dataset and a real data point on another. `none`
    returns all None, leaving only the positional self-exclusion the original relied on.
    """
    if strategy == "none":
        return [None] * len(smiles)
    if strategy not in _IDENTITY_STRATEGIES:
        raise ValueError(f"nn_features: identity must be one of {_IDENTITY_STRATEGIES}, got {strategy!r}")
    from selenocysteine.data_tools.standardize import connectivity_keys, stereo_keys

    return connectivity_keys(smiles) if strategy == "block" else stereo_keys(smiles)


def _blank_twins(
    similarity: np.ndarray,
    query_index: np.ndarray,
    candidate_index: np.ndarray,
    keys: Sequence[str | None],
    near_identity: float,
) -> tuple[int, int]:
    """Blank, in place, every candidate that is the query itself or a twin of it.

    `query_index` and `candidate_index` are positions in the shared molecule universe,
    which is deduplicated, so a query and a pool row spelling the same molecule are the
    same position and the self-match falls out of an index comparison. `keys` is that
    universe's identity keys. Returns (self-matches, twins) blanked, counted separately
    so the twin number says whether the identity strategy earned its keep.
    """
    by_position = {position: j for j, position in enumerate(candidate_index)}
    by_key: dict[str, list[int]] = {}
    for j, position in enumerate(candidate_index):
        key = keys[position]
        if key is not None:
            by_key.setdefault(key, []).append(j)

    selves = twins = 0
    for i, position in enumerate(query_index):
        own = by_position.get(position)
        if own is not None and np.isfinite(similarity[i, own]):
            selves += 1
            similarity[i, own] = _BLANK
        key = keys[position]
        columns = by_key.get(key) if key is not None else None
        if columns:
            twins += int(np.isfinite(similarity[i, columns]).sum())
            similarity[i, columns] = _BLANK
    similarity[similarity >= near_identity] = _BLANK
    return selves, twins


def _top_k(similarity: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the indices and similarities of the k best candidates per row, sorted descending.

    `np.argpartition` alone leaves the selected block in arbitrary order, so slicing a
    "top 1" or "top 5" off it means an arbitrary member of the top k. Sorting the
    gathered block is what makes the emitted columns mean what they are named.
    """
    k = min(k, similarity.shape[1])
    partition = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
    rows = np.arange(similarity.shape[0])[:, None]
    gathered = similarity[rows, partition]
    order = np.argsort(-gathered, axis=1, kind="stable")
    return np.take_along_axis(partition, order, axis=1), np.take_along_axis(gathered, order, axis=1)


class NeighbourLabelFeatures(SupervisedRepresentation):
    """Similarity-weighted neighbour residuals against a base model's out-of-fold predictions.

    Queries whose structure the retrieval space cannot describe, and targets with no
    usable candidate left after blanking, produce NaN; the callers' `zero_nonfinite_features`
    turns those into zeros with a warning, which is the same "no neighbour information"
    the columns would otherwise carry.
    """

    name: ClassVar[str] = "nn_features"

    def __init__(self, options: NNOptions | None = None, cache_dir: Path | None = None) -> None:
        self.options = options or NNOptions()
        self.cache_dir = cache_dir
        # (query, candidate) pairs blanked by the last transform, split by what caught them.
        self.blanked = {"self": 0, "twin": 0}

    def feature_names(self, targets: Sequence[str]) -> list[str]:
        """Return three column names per target, in target order."""
        return [f"{target}_{column}" for target in targets for column in _COLUMNS]

    def transform(self, smiles: pl.Series, supervision: Supervision) -> np.ndarray:
        """Return a (n_molecules, 3 * n_targets) float64 array for the given candidate pool."""
        options = self.options
        queries = list(smiles)
        pool_smiles = supervision.pool["SMILES"].to_list()
        universe = sorted(set(supervision.universe) | set(queries) | set(pool_smiles))
        position = {smi: i for i, smi in enumerate(universe)}

        out = np.full((len(queries), len(_COLUMNS) * len(supervision.targets)), np.nan)
        if len(queries) == 0 or len(pool_smiles) == 0:
            return out

        matrix, usable = similarity_matrix(universe, options, self.cache_dir)
        keys = identity_keys(universe, options.identity)
        query_rows = np.array([position[s] for s in queries], dtype=int)
        pool_rows = np.array([position[s] for s in pool_smiles], dtype=int)

        self.blanked = {"self": 0, "twin": 0}
        for index, target in enumerate(supervision.targets):
            labels = supervision.pool[target].to_numpy().astype(np.float64)
            residuals = self._residuals(labels, supervision, index)
            labelled = np.flatnonzero(np.isfinite(residuals) & usable[pool_rows])
            if labelled.size == 0:
                continue
            candidate_rows = pool_rows[labelled]
            block = self._target_block(
                matrix[np.ix_(query_rows, candidate_rows)].astype(np.float64),
                query_rows, candidate_rows, keys, residuals[labelled],
            )
            block[~usable[query_rows]] = np.nan
            out[:, index * len(_COLUMNS):(index + 1) * len(_COLUMNS)] = block
        print(
            f"[nn_features] blanked {self.blanked['self']} self-matches and {self.blanked['twin']} "
            f"identity twins ({options.identity}) over {len(queries)} queries x {len(supervision.targets)} targets"
        )
        return out

    @staticmethod
    def _residuals(labels: np.ndarray, supervision: Supervision, index: int) -> np.ndarray:
        """Each candidate's label minus the base model's out-of-fold prediction for it.

        Without a baseline the reference is the pool's own mean, which makes the columns
        a centred read-across: still leak-free, but carrying only what a plain label mean
        carries. The nested baseline is the point of the construction, so callers that
        can supply one should.
        """
        baseline = supervision.baseline
        if baseline is None:
            observed = labels[np.isfinite(labels)]
            return labels - (observed.mean() if observed.size else 0.0)
        return labels - np.asarray(baseline, dtype=np.float64)[:, index]

    def _target_block(
        self,
        similarity: np.ndarray,
        query_index: np.ndarray,
        candidate_index: np.ndarray,
        keys: Sequence[str | None],
        residuals: np.ndarray,
    ) -> np.ndarray:
        """The three columns for one target, given its candidates' similarities and residuals."""
        options = self.options
        selves, twins = _blank_twins(similarity, query_index, candidate_index, keys, options.near_identity)
        self.blanked["self"] += selves
        self.blanked["twin"] += twins

        support = (similarity >= options.support_threshold).sum(axis=1).astype(np.float64)
        order, gathered = _top_k(similarity, options.k)
        weights = np.where(np.isfinite(gathered), np.clip(gathered, 0.0, None) ** options.power, 0.0)
        total = weights.sum(axis=1)
        values = residuals[order]

        mean = np.full(len(weights), np.nan)
        spread = np.full(len(weights), np.nan)
        ok = total > 0.0
        mean[ok] = (weights * values)[ok].sum(axis=1) / total[ok]
        deviation = values - mean[:, None]
        spread[ok] = np.sqrt((weights * deviation**2)[ok].sum(axis=1) / total[ok])
        return np.column_stack([mean, spread, support])


def count_twins(smiles: Iterable[str], strategy: str = "block") -> dict:
    """Report how many molecules of a set share a structure-identity key with another.

    Used to check whether the identity-key blanking is doing anything on real data.
    """
    values = list(smiles)
    keys = identity_keys(values, strategy)
    groups: dict[str, list[int]] = {}
    for i, key in enumerate(keys):
        if key is not None:
            groups.setdefault(key, []).append(i)
    twinned = {k: rows for k, rows in groups.items() if len(rows) > 1}
    return {
        "molecules": len(values),
        "unkeyed": sum(1 for k in keys if k is None),
        "groups": len(twinned),
        "molecules_in_groups": sum(len(rows) for rows in twinned.values()),
        "largest_group": max((len(rows) for rows in twinned.values()), default=0),
    }
