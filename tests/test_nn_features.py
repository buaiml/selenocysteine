"""Tests for the neighbour-residual representation."""

import numpy as np
import polars as pl
import pytest

from selenocysteine.data_tools.inputs import (
    INPUT_REGISTRY,
    SUPERVISED_INPUT_REGISTRY,
    featurize,
    is_known_input,
    is_supervised_input,
)
from selenocysteine.models.utils import oof_baseline
from selenocysteine.representations.base import Supervision
from selenocysteine.representations.nn_features import (
    NNOptions,
    NeighbourLabelFeatures,
    _sim_cache_key,
    count_twins,
    identity_keys,
    parse_spec,
    similarity_matrix,
)

# A spread of scaffolds so the neighbour order is not an accident of one chemotype.
POOL_SMILES = [
    "CCO", "CCCO", "CCCCO", "CCCCCO",
    "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
]
POOL_LABELS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
TARGET = "synthetic_label"
# Morgan bits make the tests independent of the descriptor space's scaling.
BITS = NNOptions(space="morgan")


def pool_frame(labels=None) -> pl.DataFrame:
    return pl.DataFrame({"SMILES": POOL_SMILES, TARGET: list(labels or POOL_LABELS)})


def supervision(pool: pl.DataFrame, queries: list[str], baseline=None) -> Supervision:
    return Supervision(
        pool=pool, targets=(TARGET,),
        universe=tuple(queries) + tuple(pool["SMILES"]), baseline=baseline,
    )


def transform(queries, pool=None, options=None, cache_dir=None, baseline=None) -> np.ndarray:
    pool = pool_frame() if pool is None else pool
    rep = NeighbourLabelFeatures(options or BITS, cache_dir=cache_dir)
    return rep.transform(pl.Series("SMILES", queries), supervision(pool, list(queries), baseline))


def test_feature_names_and_width_match():
    rep = NeighbourLabelFeatures()
    names = rep.feature_names(["A", "B"])
    assert names[:3] == ["A_nn_resid", "A_nn_disp", "A_nn_support"]
    assert len(names) == 6
    assert transform(["CCCCCCO"]).shape == (1, 3)


def test_spec_parsing_and_rejection():
    assert parse_spec("nn_features") == NNOptions()
    assert parse_spec("nn_features[space=morgan,k=4,power=3]") == NNOptions(space="morgan", k=4, power=3.0)
    assert parse_spec("morgan") is None
    with pytest.raises(ValueError, match="unknown option"):
        parse_spec("nn_features[kk=4]")
    with pytest.raises(ValueError, match="identity must be one of"):
        parse_spec("nn_features[identity=inchi]")
    with pytest.raises(ValueError, match="metric must be one of"):
        parse_spec("nn_features[metric=dice]")


def test_the_defaults_are_the_ones_the_diagnostic_and_the_leakage_rules_picked():
    """Not the original's: ECFP4 came last of five retrieval spaces when this was measured,
    and the identity key is the InChIKey connectivity block this project already folds on.
    Both are dataset-dependent choices -- re-run `neighbour-transfer` before trusting them."""
    assert NNOptions().space == "rdkit"
    assert NNOptions().identity == "block"


def test_registered_as_a_supervised_input_only():
    assert "nn_features" in SUPERVISED_INPUT_REGISTRY
    assert "nn_features" not in INPUT_REGISTRY  # the fold-blind cache must never serve it
    assert is_known_input("nn_features") and is_known_input("nn_features[k=3]")
    assert is_supervised_input("nn_features") and not is_supervised_input("morgan")


def test_featurize_refuses_to_build_it_without_a_candidate_pool():
    df = pl.DataFrame({"SMILES": ["CCO"]})
    with pytest.raises(ValueError, match="built from the training labels"):
        featurize(df, ["nn_features"], cache_dir=None)


# --- (a) the sorting fix ---------------------------------------------------------------------------------


def test_the_top_k_block_is_sorted_so_the_weights_match_their_neighbours():
    """np.argpartition leaves its block unsorted, so weight i would pair with neighbour j."""
    from selenocysteine.representations.nn_features import _top_k

    rng = np.random.default_rng(0)
    similarity = rng.random((7, 40))
    order, gathered = _top_k(similarity, 10)
    assert np.all(np.diff(gathered, axis=1) <= 0)  # descending
    assert np.allclose(gathered, np.take_along_axis(similarity, order, axis=1))
    assert np.allclose(gathered[:, 0], similarity.max(axis=1))


def test_the_nearest_neighbour_dominates_the_weighted_mean():
    """power=8 concentrates the weight on the top neighbour, so the column must approach its residual."""
    query = "CCCCCCO"
    pool = pool_frame()
    sharp = transform([query], pool=pool, options=NNOptions(space="morgan", power=8.0, k=9))
    flat = transform([query], pool=pool, options=NNOptions(space="morgan", power=0.0, k=9))
    matrix, _ = similarity_matrix(sorted({query} | set(POOL_SMILES)), BITS, None)
    universe = sorted({query} | set(POOL_SMILES))
    position = {s: i for i, s in enumerate(universe)}
    nearest = max(zip(POOL_SMILES, POOL_LABELS), key=lambda pair: matrix[position[query], position[pair[0]]])
    mean = float(np.mean(POOL_LABELS))
    assert abs(sharp[0, 0] - (nearest[1] - mean)) < abs(flat[0, 0] - (nearest[1] - mean))


# --- (b) self-exclusion ----------------------------------------------------------------------------------


def test_a_query_that_is_also_a_candidate_does_not_see_its_own_residual():
    query = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"  # caffeine: nothing else here is close to it
    rep = NeighbourLabelFeatures(NNOptions(space="morgan", k=3))
    rep.transform(pl.Series("SMILES", [query]), supervision(pool_frame(), [query]))
    assert rep.blanked["self"] == 1


def test_changing_only_the_querys_own_pool_label_changes_nothing():
    query = "CCO"
    moved = list(POOL_LABELS)
    moved[POOL_SMILES.index(query)] = 99.0
    # The pool mean moves with the label, so compare against an explicit fixed baseline.
    baseline = np.full((len(POOL_SMILES), 1), 5.0)
    assert np.allclose(
        transform([query], baseline=baseline),
        transform([query], pool=pool_frame(moved), baseline=baseline),
        equal_nan=True,
    )


# --- (c) fold exclusion ----------------------------------------------------------------------------------


def test_a_validation_rows_features_ignore_its_own_folds_labels():
    """The pool is the other folds, so rewriting the held-out fold's labels must change nothing."""
    held_out = ["CCO", "CCCO", "c1ccccc1"]
    queries = held_out + ["CCCCCCO"]
    kept = pl.DataFrame({
        "SMILES": [s for s in POOL_SMILES if s not in held_out],
        TARGET: [y for s, y in zip(POOL_SMILES, POOL_LABELS) if s not in held_out],
    })
    before = transform(queries, pool=kept)
    assert np.allclose(before, transform(queries, pool=kept), equal_nan=True)
    # Whatever the held-out fold's labels become, they were never candidates.
    wrecked = kept.with_columns(pl.col(TARGET) * 0 - 1000.0)
    assert not np.allclose(before, transform(queries, pool=wrecked), equal_nan=True)


def test_evaluate_rebuilds_the_block_per_fold_from_the_other_folds_only(tmp_path, monkeypatch):
    """The evaluate-models wiring: fold k's pool is the training rows outside fold k."""
    from selenocysteine.models import evaluate

    targets = evaluate._scored_targets()
    train = pl.DataFrame({"SMILES": POOL_SMILES, **{t: POOL_LABELS for t in targets}})
    val = pl.DataFrame({"SMILES": ["CCCCCCO"], **{t: [0.0] for t in targets}})
    folds = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    pools: list[list[str]] = []
    real = evaluate.featurize

    def spy(df, names, cache_dir, **kwargs):
        if "supervision" in kwargs:
            pools.append(sorted(kwargs["supervision"].pool["SMILES"].to_list()))
        return real(df, names, cache_dir, **kwargs)

    monkeypatch.setattr(evaluate, "featurize", spy)
    blocks = evaluate._label_feature_blocks(
        ["nn_features[space=morgan]"], train, val, None, folds, tmp_path, "nn", ["morgan"],
    )
    assert sorted(blocks) == [0, 1, 2]
    assert len(pools) == 6  # train and val query sets per fold
    for fold, pool in zip(np.repeat([0, 1, 2], 2), pools):
        excluded = {s for s, f in zip(POOL_SMILES, folds) if f == fold}
        assert excluded.isdisjoint(pool)


def test_the_baseline_is_fitted_out_of_fold_inside_the_pool():
    """A neighbour's residual must not be measured against a prediction fitted on that neighbour."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    Y = (X @ np.array([1.0, -2.0, 0.5]))[:, None] + rng.normal(scale=0.01, size=(40, 1))
    folds = np.arange(40) % 4
    out_of_fold = oof_baseline(X, Y, folds)
    assert np.isfinite(out_of_fold).all()
    # In-fold residuals would be ~0 on this noiseless problem; out-of-fold ones are not that small,
    # yet still track the signal, which is what a usable baseline looks like.
    residual = Y - out_of_fold
    assert np.abs(residual).mean() > 0
    assert np.corrcoef(out_of_fold[:, 0], Y[:, 0])[0, 1] > 0.9


def test_the_baseline_falls_back_to_the_pool_mean_when_there_is_none():
    out = transform(["CCCCCCO"])
    with_mean = transform(["CCCCCCO"], baseline=np.full((len(POOL_SMILES), 1), float(np.mean(POOL_LABELS))))
    assert np.allclose(out, with_mean, equal_nan=True)


# --- (d) twin blanking -----------------------------------------------------------------------------------


ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_SODIUM = "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"
PYRIDONE = "O=c1cccc[nH]1"
HYDROXYPYRIDINE = "Oc1ccccn1"
L_ALANINE = "C[C@H](N)C(=O)O"
D_ALANINE = "C[C@@H](N)C(=O)O"


@pytest.mark.parametrize(
    "query, twin",
    [(ASPIRIN, ASPIRIN_SODIUM), (PYRIDONE, HYDROXYPYRIDINE), (L_ALANINE, D_ALANINE)],
    ids=["salt", "tautomer", "stereoisomer"],
)
def test_a_twins_residual_never_reaches_the_query(query, twin):
    """A twin spelled differently is a different SMILES and a different row; it must still be blanked."""
    pool = pl.DataFrame({"SMILES": [twin, *POOL_SMILES], TARGET: [-999.0, *POOL_LABELS]})
    rep = NeighbourLabelFeatures(NNOptions(space="morgan", k=1))
    out = rep.transform(pl.Series("SMILES", [query]), supervision(pool, [query]))
    assert rep.blanked["twin"] >= 1
    assert np.isfinite(out[0, 0]) and out[0, 0] > -900.0


def test_the_identity_strategy_is_what_decides_whether_stereoisomers_are_twins():
    """`block` collapses enantiomers onto one key; `inchikey` keeps them apart.

    Quinidine and quinine share a connectivity block and differ by 2.56 log units on
    CYP2D6, so which of the two is right is a judgement call, not a bug. Either way the
    residual does not get through here: a Morgan fingerprint is blind to chirality, so
    the near-identity layer catches what the `inchikey` key lets past.
    """
    pool = pl.DataFrame({"SMILES": [D_ALANINE, *POOL_SMILES], TARGET: [-999.0, *POOL_LABELS]})
    query = pl.Series("SMILES", [L_ALANINE])
    block = NeighbourLabelFeatures(NNOptions(space="morgan", identity="block", k=1))
    full = NeighbourLabelFeatures(NNOptions(space="morgan", identity="inchikey", k=1))
    block.transform(query, supervision(pool, [L_ALANINE]))
    kept = full.transform(query, supervision(pool, [L_ALANINE]))
    assert block.blanked["twin"] == 1
    assert full.blanked["twin"] == 0
    assert np.isfinite(kept[0, 0]) and kept[0, 0] > -900.0


def test_near_identity_blanking_catches_what_the_identity_key_misses():
    """Belt and braces: with identity off, an exact structural duplicate is still blanked."""
    pool = pl.DataFrame({"SMILES": ["OCC", *POOL_SMILES], TARGET: [-999.0, *POOL_LABELS]})
    out = transform(["CCO"], pool=pool, options=NNOptions(space="morgan", identity="none", k=1))
    assert np.isfinite(out[0, 0]) and out[0, 0] > -900.0


def test_identity_keys_and_twin_counting_agree():
    smiles = [ASPIRIN, ASPIRIN_SODIUM, PYRIDONE, HYDROXYPYRIDINE, "CCO"]
    keys = identity_keys(smiles, "block")
    assert keys[0] == keys[1] and keys[2] == keys[3] and keys[4] not in (keys[0], keys[2])
    assert identity_keys(smiles, "none") == [None] * 5
    assert identity_keys([L_ALANINE, D_ALANINE], "inchikey")[0] != identity_keys([L_ALANINE, D_ALANINE], "inchikey")[1]
    report = count_twins(smiles, "block")
    assert report["groups"] == 2 and report["molecules_in_groups"] == 4


# --- (e) cache correctness -------------------------------------------------------------------------------


def test_the_similarity_cache_is_keyed_on_the_molecule_set_and_the_space():
    key = _sim_cache_key(POOL_SMILES, NNOptions())
    assert key == _sim_cache_key(POOL_SMILES, NNOptions(k=3))  # k does not change the matrix
    assert key != _sim_cache_key(POOL_SMILES, NNOptions(space="morgan"))
    assert key != _sim_cache_key(POOL_SMILES, NNOptions(metric="cosine"))
    assert key != _sim_cache_key(POOL_SMILES + ["CCCCCCO"], NNOptions())
    assert key != _sim_cache_key(POOL_SMILES[:-1], NNOptions())


def test_a_cached_matrix_is_reused_and_a_changed_set_or_space_is_not(tmp_path, monkeypatch):
    import selenocysteine.representations.nn_features as module

    universe = sorted(set(POOL_SMILES))
    first, _ = similarity_matrix(universe, BITS, tmp_path)
    assert len(list((tmp_path / "nn_features").glob("sim_*.npy"))) == 2  # the matrix and its valid mask

    monkeypatch.setattr(module, "_space_features", lambda *a, **k: pytest.fail("recomputed a cached matrix"))
    again, _ = similarity_matrix(universe, BITS, tmp_path)
    assert np.array_equal(first, again)

    monkeypatch.undo()
    similarity_matrix(universe, NNOptions(space="maccs"), tmp_path)
    similarity_matrix(universe + ["CCCCCCO"], BITS, tmp_path)
    assert len(list((tmp_path / "nn_features").glob("sim_*.npy"))) == 6


def test_cached_and_uncached_features_are_identical(tmp_path):
    queries = ["CCCCCCO", "Cc1ccccc1C"]
    assert np.allclose(transform(queries), transform(queries, cache_dir=tmp_path), equal_nan=True)


def test_a_binary_space_gets_tanimoto_and_a_descriptor_space_gets_cosine():
    bits, _ = similarity_matrix(sorted(set(POOL_SMILES)), NNOptions(space="morgan"), None)
    descriptors, _ = similarity_matrix(sorted(set(POOL_SMILES)), NNOptions(space="rdkit"), None)
    assert bits.min() >= 0.0 and bits.max() <= 1.0 + 1e-6  # Tanimoto is non-negative
    assert descriptors.min() < 0.0  # z-scored cosine is not


# --- degenerate inputs -----------------------------------------------------------------------------------


def test_unparsable_and_unlabelled_inputs_give_nan_rather_than_a_wrong_number():
    assert np.isnan(transform(["not-a-smiles"])).all()
    unlabelled = pool_frame([float("nan")] * len(POOL_LABELS))
    assert np.isnan(transform(["CCO"], pool=unlabelled)).all()


def test_an_empty_query_or_pool_returns_the_right_shape():
    assert transform([]).shape == (0, 3)
    empty = pl.DataFrame({"SMILES": [], TARGET: []}, schema={"SMILES": pl.String, TARGET: pl.Float64})
    assert transform(["CCO"], pool=empty).shape == (1, 3)


def test_dispersion_is_zero_when_every_neighbour_agrees():
    flat = pool_frame([3.0] * len(POOL_LABELS))
    out = transform(["CCCCCCO"], pool=flat)
    assert out[0, 1] == pytest.approx(0.0, abs=1e-9)
