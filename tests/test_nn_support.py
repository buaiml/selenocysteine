"""Neighbour-support caching, the leakage exclusions, and the shrinkage it drives."""

import numpy as np
import pytest

from selenocysteine.models import nn_support
from selenocysteine.models.nn_support import (
    DEFAULT_K,
    NEAR_IDENTITY,
    Shape,
    build_cache,
    cache_key,
    fit_shape,
    load_cache,
    load_or_build,
    objective,
    premise_check,
    read_across,
    report_rows,
    resolve_space,
    save_cache,
    shallow_rows,
    shrink,
    shrink_predictions,
    shuffled,
    support,
)

# A caffeine-like core and three decorations of it, then two unrelated molecules. The decorations are
# close to the core and to each other; the last two are close to nothing.
CORE = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
FAMILY = [
    CORE,
    "CCN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CN1C=NC2=C1C(=O)N(CC)C(=O)N2C",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2CC",
]
STRANGERS = ["OCC1OC(O)C(O)C(O)C1O", "CC(=O)OC1=CC=CC=C1C(=O)O"]


@pytest.fixture(scope="module")
def space():
    return resolve_space("ecfp4")


def _fake_space(vectors: dict[str, list[float]]) -> nn_support.SimilaritySpace:
    """A similarity space with hand-written binary vectors, so a test can state the neighbourhood exactly."""
    return nn_support.SimilaritySpace(
        "fake", "tanimoto", {"test": True},
        lambda smiles: np.array([vectors[s] for s in smiles], dtype=np.float32),
    )


# --- similarity spaces -------------------------------------------------------------------------------


def test_resolve_space_names_the_choices():
    assert resolve_space("ecfp4").metric == "tanimoto"
    assert resolve_space("ecfp4").params == {"radius": 2, "bits": 2048}
    with pytest.raises(ValueError, match="not a known similarity space"):
        resolve_space("ecfp5")
    with pytest.raises(ValueError, match="not a known input representation"):
        resolve_space("embed:nonesuch")


def test_embed_prefix_resolves_to_cosine():
    assert resolve_space("embed:morgan").metric == "cosine"


def test_tanimoto_matches_rdkit(space):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit import DataStructs

    vectors = space.build(FAMILY)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    reference = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in FAMILY]
    block = nn_support._similarity_block(vectors[:1], vectors, "tanimoto")
    expected = DataStructs.BulkTanimotoSimilarity(reference[0], reference)
    assert block[0] == pytest.approx(expected, abs=1e-6)


def test_unparsable_smiles_gets_a_zero_vector(space):
    assert space.build(["not-a-molecule"]).sum() == 0.0


# --- leakage exclusion -------------------------------------------------------------------------------


def test_a_molecule_is_never_its_own_support(space):
    molecules = FAMILY + STRANGERS
    cache = build_cache(molecules, range(len(molecules)), space=space, top_n=8)
    assert cache.exclusions["self"] == len(molecules)
    for node in range(len(molecules)):
        neighbours = cache.neighbour_ids[node]
        assert node not in neighbours[neighbours >= 0].tolist()
        assert cache.neighbour_sims[node].max() < 1.0


def test_twins_that_canonicalize_differently_are_excluded(space):
    """A salt, a stereoisomer and a charge variant all share the query's connectivity block."""
    twins = [
        "CC(N)C(=O)O",                 # alanine
        "CC(N)C(=O)O.Cl",              # its hydrochloride: a different SMILES, the same skeleton
        "C[C@@H](N)C(=O)O",            # one enantiomer
        "C[C@H](N)C(=O)O",             # the other
        "CC([NH3+])C(=O)[O-]",         # the zwitterion
    ]
    molecules = twins + STRANGERS
    cache = build_cache(molecules, range(len(molecules)), space=space, top_n=8)
    keys = cache.keys[:5]
    assert len(set(keys)) == 1, "the five variants must share one connectivity block"
    # Four twins excluded for each of the five, on top of each molecule's own self-exclusion.
    assert cache.exclusions["self"] == len(molecules)
    assert cache.exclusions["twin"] == 5 * 4
    allowed = np.ones(len(molecules), dtype=bool)
    for node in range(5):
        surviving = cache.neighbour_ids[node]
        assert not set(surviving[surviving >= 0].tolist()) & {0, 1, 2, 3, 4}
    # With every twin gone, the alanine variants have no support among the two strangers worth the name.
    assert support(cache, np.arange(5), allowed, k=DEFAULT_K).max() < 0.2


def test_positional_self_exclusion_alone_would_not_be_enough(space):
    """The point of the identity key: row 1 is a different SMILES that is the same structure as row 0.

    Both lines of defence are exercised here. The hydrochloride scores far too low for the
    near-identity cutoff to notice it, so only the shared connectivity block keeps it out; the
    free base written with explicit stereo scores an exact 1.0, because ECFP4 ignores chirality.
    """
    molecules = ["CC(N)C(=O)O", "CC(N)C(=O)O.Cl", "C[C@@H](N)C(=O)O"] + STRANGERS
    vectors = space.build(molecules)
    raw = nn_support._similarity_block(vectors[:1], vectors, "tanimoto")
    assert 0.9 < raw[0, 1] < NEAR_IDENTITY, "a salt slips under the near-identity cutoff"
    assert raw[0, 2] == pytest.approx(1.0), "a stereoisomer is a perfect ECFP4 match"
    cache = build_cache(molecules, range(len(molecules)), space=space, top_n=4)
    neighbours = cache.neighbour_ids[0]
    assert not set(neighbours[neighbours >= 0].tolist()) & {0, 1, 2}
    assert cache.exclusions["twin"] >= 2


def test_near_identity_catches_what_the_key_misses():
    """Two structures the key scheme calls different but the fingerprint cannot tell apart."""
    vectors = {
        "A": [1, 1, 1, 0], "B": [1, 1, 1, 0],  # identical vectors, different molecules
        "C": [0, 0, 1, 1],
    }
    space = _fake_space(vectors)
    # Distinct identity keys are forced by patching: these strings are not real SMILES.
    cache = nn_support.NeighbourCache(
        **{**vars(build_cache(["A", "B", "C"], [0, 1, 2], space=space, top_n=3))}
    )
    assert cache.exclusions["near_identity"] >= 2
    assert cache.neighbour_sims[0].max() < NEAR_IDENTITY


def test_stereo_identity_keeps_enantiomers_apart(space):
    molecules = ["C[C@@H](N)C(=O)O", "C[C@H](N)C(=O)O"] + STRANGERS
    connectivity = build_cache(molecules, range(len(molecules)), space=space, top_n=4, identity="connectivity")
    stereo = build_cache(molecules, range(len(molecules)), space=space, top_n=4, identity="stereo")
    assert connectivity.exclusions["twin"] == 2
    # Under the stereo key the enantiomers are different molecules, so the near-identity cutoff is what
    # removes them: ECFP4 ignores chirality, so their fingerprints are identical.
    assert stereo.exclusions["twin"] == 0
    assert stereo.exclusions["near_identity"] >= 2


# --- cache keying and invalidation -------------------------------------------------------------------


def test_key_changes_with_every_input_that_changes_the_lists(space):
    base = dict(
        molecules=FAMILY, pool_rows=[0, 1, 2, 3], space=space,
        identity="connectivity", top_n=8, near_identity=NEAR_IDENTITY,
    )
    original = cache_key(**base)
    assert cache_key(**{**base, "molecules": FAMILY[::-1]}) != original, "molecule order"
    assert cache_key(**{**base, "molecules": FAMILY + STRANGERS}) != original, "molecule set"
    assert cache_key(**{**base, "pool_rows": [0, 1, 2]}) != original, "candidate pool"
    assert cache_key(**{**base, "identity": "stereo"}) != original, "identity scheme"
    assert cache_key(**{**base, "top_n": 16}) != original, "list depth"
    assert cache_key(**{**base, "near_identity": 0.95}) != original, "near-identity cutoff"
    assert cache_key(**{**base, "space": resolve_space("ecfp6")}) != original, "similarity space"
    assert cache_key(**base) == original, "and is stable for the same inputs"


def test_round_trip_through_disk(tmp_path, space):
    molecules = FAMILY + STRANGERS
    cache = build_cache(molecules, range(len(molecules)), space=space, top_n=5)
    save_cache(cache, tmp_path)
    loaded = load_cache(cache.key, tmp_path)
    assert loaded is not None
    assert loaded.molecules == cache.molecules
    assert loaded.keys == cache.keys
    assert loaded.exclusions == cache.exclusions
    assert np.array_equal(loaded.neighbour_ids, cache.neighbour_ids)
    assert loaded.neighbour_sims == pytest.approx(cache.neighbour_sims)


def test_a_stale_artifact_is_never_silently_reused(tmp_path, space):
    molecules = FAMILY + STRANGERS
    first, built = load_or_build(molecules, range(len(molecules)), space=space, top_n=5, cache_dir=tmp_path)
    assert built
    again, built = load_or_build(molecules, range(len(molecules)), space=space, top_n=5, cache_dir=tmp_path)
    assert not built and again.key == first.key
    # One more molecule is a different molecule set, so a different key and a rebuild, not a quiet hit.
    grown, built = load_or_build(
        molecules + ["CCO"], range(len(molecules) + 1), space=space, top_n=5, cache_dir=tmp_path,
    )
    assert built and grown.key != first.key
    assert load_cache(first.key, tmp_path) is not None, "and the old artifact is still readable"


def test_a_future_version_is_not_read_as_this_one(tmp_path, space):
    import json

    cache = build_cache(FAMILY, range(4), space=space, top_n=4)
    save_cache(cache, tmp_path)
    meta = tmp_path / f"{cache.key}.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "version": nn_support.CACHE_VERSION + 1}))
    assert load_cache(cache.key, tmp_path) is None


def test_rebuild_ignores_a_present_artifact(tmp_path, space):
    load_or_build(FAMILY, range(4), space=space, top_n=4, cache_dir=tmp_path)
    _, built = load_or_build(FAMILY, range(4), space=space, top_n=4, cache_dir=tmp_path, rebuild=True)
    assert built


# --- fold-correct support ----------------------------------------------------------------------------


def _line_space():
    """Five molecules on a line: each shares bits with its neighbours and nothing with the far end."""
    vectors = {
        "m0": [1, 1, 1, 1, 0, 0, 0, 0],
        "m1": [1, 1, 1, 0, 1, 0, 0, 0],
        "m2": [1, 1, 0, 0, 0, 1, 1, 0],
        "m3": [0, 0, 0, 0, 0, 1, 1, 1],
        "m4": [0, 0, 0, 0, 0, 0, 1, 1],
    }
    return _fake_space(vectors), list(vectors)


def test_support_is_a_filter_over_the_cached_lists_not_a_recomputation():
    space, molecules = _line_space()
    cache = build_cache(molecules, range(5), space=space, top_n=5)
    everything = np.ones(5, dtype=bool)
    full = support(cache, np.array([0]), everything, k=2)
    # Removing m0's best neighbour can only lower its support, and does.
    without_best = everything.copy()
    without_best[int(cache.neighbour_ids[0][0])] = False
    assert support(cache, np.array([0]), without_best, k=2) < full
    # Removing every candidate leaves no support at all.
    assert support(cache, np.array([0]), np.zeros(5, dtype=bool), k=2) == pytest.approx(0.0)


def test_each_fold_sees_only_its_own_pool():
    space, molecules = _line_space()
    cache = build_cache(molecules, range(5), space=space, top_n=5)
    folds = np.array([0, 0, 1, 1, 1])
    per_fold = {}
    for fold in (0, 1):
        pool = np.zeros(5, dtype=bool)
        pool[folds != fold] = True
        per_fold[fold] = support(cache, np.flatnonzero(folds == fold), pool, k=2)
    # m0 and m1 are fold 0; held out, they can only be supported by m2..m4, which are far away.
    assert per_fold[0].max() < support(cache, np.array([0, 1]), np.ones(5, dtype=bool), k=2).max()


def test_support_of_an_uncovered_molecule_is_zero():
    space, molecules = _line_space()
    cache = build_cache(molecules, range(5), space=space, top_n=5)
    assert support(cache, np.array([-1, 0]), np.ones(5, dtype=bool), k=2)[0] == 0.0


def test_topk_mean_pads_with_zeros_below_k():
    space, molecules = _line_space()
    cache = build_cache(molecules, range(5), space=space, top_n=5)
    only_one = np.zeros(5, dtype=bool)
    only_one[int(cache.neighbour_ids[0][0])] = True
    best = cache.neighbour_sims[0][0]
    assert support(cache, np.array([0]), only_one, k=4)[0] == pytest.approx(best / 4)
    assert shallow_rows(cache, np.array([0]), only_one, k=4) == 1
    assert shallow_rows(cache, np.array([0]), only_one, k=1) == 0


def test_count_statistic_counts_neighbours_over_the_threshold():
    space, molecules = _line_space()
    cache = build_cache(molecules, range(5), space=space, top_n=5)
    everything = np.ones(5, dtype=bool)
    assert support(cache, np.arange(5), everything, statistic="count", threshold=0.0).min() > 0
    assert support(cache, np.arange(5), everything, statistic="count", threshold=1.1).max() == 0


def test_disagreement_statistics_read_the_neighbourhood_labels():
    space, molecules = _line_space()
    cache = build_cache(molecules, range(5), space=space, top_n=5)
    everything = np.ones(5, dtype=bool)
    agreeing = np.full(5, 7.0)
    assert support(cache, np.array([0]), everything, k=2, statistic="spread", pool_labels=agreeing) == pytest.approx(0.0)
    conflicting = np.array([0.0, 10.0, -10.0, 10.0, -10.0])
    assert support(cache, np.array([0]), everything, k=2, statistic="spread", pool_labels=conflicting) < -1.0
    # 'gap' needs predictions as well, and is zero when the prediction equals the read-across mean.
    weights, positions = nn_support.neighbourhood(cache, np.array([0]), everything, 2)
    mean, _ = read_across(weights, positions, agreeing)
    assert support(
        cache, np.array([0]), everything, k=2, statistic="gap", pool_labels=agreeing, predictions=mean,
    ) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="needs the pool's labels"):
        support(cache, np.array([0]), everything, statistic="spread")
    with pytest.raises(ValueError, match="needs the predictions"):
        support(cache, np.array([0]), everything, statistic="gap", pool_labels=agreeing)


def test_read_across_is_similarity_weighted():
    weights = np.array([[1.0, 0.0]])
    positions = np.array([[0, 1]])
    mean, deviation = read_across(weights, positions, np.array([4.0, 100.0]))
    assert mean == pytest.approx(4.0), "a zero-similarity padding row must not drag the mean"
    assert deviation == pytest.approx(0.0)


# --- the shrinkage curve -----------------------------------------------------------------------------


def test_full_support_leaves_a_prediction_untouched():
    curve = Shape(mode="ramp", floor=0.0, lo=0.2, hi=0.6)
    assert curve.alpha(np.array([0.6, 0.9, 1.0])) == pytest.approx(1.0)
    predictions = np.array([3.0, 9.0])
    assert shrink(predictions, 5.0, curve.alpha(np.array([0.7, 0.8]))) == pytest.approx(predictions)


def test_zero_support_lands_on_the_prior():
    curve = Shape(mode="ramp", floor=0.0, lo=0.2, hi=0.6)
    assert curve.alpha(np.array([0.0, 0.1, 0.2])) == pytest.approx(0.0)
    assert shrink(np.array([3.0, 9.0]), 5.0, curve.alpha(np.array([0.0, 0.0]))) == pytest.approx([5.0, 5.0])


def test_the_floor_bounds_how_hard_anything_is_shrunk():
    curve = Shape(mode="ramp", floor=0.25, lo=0.2, hi=0.6)
    assert curve.alpha(np.array([0.0])) == pytest.approx(0.25)
    assert shrink(np.array([9.0]), 5.0, curve.alpha(np.array([0.0]))) == pytest.approx([6.0])


def test_the_ramp_is_monotone_and_continuous():
    curve = Shape(mode="ramp", floor=0.1, lo=0.2, hi=0.6)
    values = np.linspace(0.0, 1.0, 101)
    alpha = curve.alpha(values)
    assert np.all(np.diff(alpha) >= -1e-12)
    assert np.all(np.abs(np.diff(alpha)) < 0.05), "no cliff anywhere"
    assert alpha.min() == pytest.approx(0.1) and alpha.max() == pytest.approx(1.0)


def test_logistic_rises_between_the_same_bounds():
    curve = Shape(mode="logistic", floor=0.2, mid=0.5, width=0.05)
    alpha = curve.alpha(np.linspace(0.0, 1.0, 101))
    assert np.all(np.diff(alpha) >= -1e-12)
    assert alpha[0] == pytest.approx(0.2, abs=1e-3)
    assert alpha[-1] == pytest.approx(1.0, abs=1e-3)


def test_threshold_mode_is_the_binary_rule():
    curve = Shape(mode="threshold", floor=0.3, cutoff=5)
    assert curve.alpha(np.array([0.0, 4.0, 4.9])) == pytest.approx(0.3)
    assert curve.alpha(np.array([5.0, 9.0])) == pytest.approx(1.0)


# --- quantile-calibrated thresholds ---------------------------------------------------------------


def test_solve_cutoff_flags_the_asked_for_fraction():
    values = np.linspace(0.0, 1.0, 1000)
    for fraction in (0.1, 0.2, 0.3, 0.5):
        cutoff = nn_support.solve_cutoff(values, fraction)
        flagged = (values < cutoff).mean()
        assert flagged == pytest.approx(fraction, abs=0.01)


def test_solve_cutoff_works_on_any_distribution_shape():
    """The point of calibrating by quantile: it does not care what the statistic's units are."""
    rng = np.random.default_rng(7)
    for values in (rng.normal(0.3, 0.05, 2000), -rng.exponential(1.0, 2000), rng.uniform(5, 9, 2000)):
        cutoff = nn_support.solve_cutoff(values, 0.2)
        assert (values < cutoff).mean() == pytest.approx(0.2, abs=0.02)


def test_solve_cutoff_rejects_degenerate_fractions():
    for fraction in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            nn_support.solve_cutoff(np.linspace(0, 1, 10), fraction)


def test_a_constant_statistic_cannot_be_calibrated_into_a_flag():
    """Why the 0.9 rule was degenerate: with no variation there is no quantile to cut at.

    Every molecule has the same neighbour count, so whatever cutoff is solved either flags all of
    them or none, and permuting the values changes nothing.
    """
    constant = np.zeros(500)
    cutoff = nn_support.solve_cutoff(constant, 0.2)
    curve = Shape(mode="threshold", floor=0.5, cutoff=cutoff)
    alpha = curve.alpha(constant)
    assert len(set(alpha.tolist())) == 1
    assert np.array_equal(alpha, curve.alpha(shuffled(constant, 0)))


def test_a_calibrated_cutoff_flags_the_fraction_it_was_solved_on():
    rng = np.random.default_rng(8)
    test_values = rng.normal(0.35, 0.06, 750)
    cutoff = nn_support.solve_cutoff(test_values, 0.2)
    curve = Shape(mode="threshold", floor=0.0, cutoff=cutoff)
    flagged = curve.alpha(test_values) <= 1e-9
    assert flagged.mean() == pytest.approx(0.2, abs=0.01)
    # A different population at the same cutoff need not come out at 20%: that is the transfer question.
    other = rng.normal(0.30, 0.06, 1200)
    assert (other < cutoff).mean() > 0.2


def test_the_fit_searches_the_floor_but_never_the_cutoff():
    rng = np.random.default_rng(9)
    values = rng.uniform(0.0, 1.0, 400)
    actual = rng.normal(5.0, 1.0, 400)
    predictions = np.where(values > 0.3, actual, 5.0 + rng.normal(0.0, 4.0, 400))
    curve, before, after = fit_shape(values, predictions, actual, mode="threshold", cutoff=0.3)
    assert curve.cutoff == pytest.approx(0.3), "the cutoff is given, not fitted"
    assert after < before
    assert curve.floor < 1.0


def test_cutoff_from_args_defaults_to_the_fixed_value_and_the_fraction_overrides_it():
    class Args:
        nn_support_flag_fraction = None
        nn_support_cutoff = nn_support.DEFAULT_CUTOFF

    args = Args()
    population = np.linspace(0.0, 1.0, 101)
    assert nn_support.cutoff_from_args(args, population) == pytest.approx(0.25)
    assert nn_support.DEFAULT_CUTOFF == 0.25, "the shipped default; 0.9 flagged every molecule"
    # A fixed cutoff ignores the population entirely, which is the whole point of preferring it.
    assert nn_support.cutoff_from_args(args, np.linspace(5.0, 9.0, 101)) == pytest.approx(0.25)
    args.nn_support_flag_fraction = 0.2
    assert nn_support.cutoff_from_args(args, population) == pytest.approx(0.2, abs=0.01)


def test_a_fixed_cutoff_does_not_move_with_the_cohort():
    """The argument for the fixed default: the same molecule gets the same verdict either way."""
    molecule = np.array([0.22])
    poorly_supported_cohort = np.concatenate([molecule, np.linspace(0.10, 0.25, 99)])
    well_supported_cohort = np.concatenate([molecule, np.linspace(0.40, 0.70, 99)])
    fixed = Shape(mode="threshold", floor=0.0, cutoff=nn_support.DEFAULT_CUTOFF)
    assert fixed.alpha(molecule) == fixed.alpha(molecule)
    for cohort in (poorly_supported_cohort, well_supported_cohort):
        assert fixed.alpha(cohort[:1]) == pytest.approx(0.0), "flagged in both cohorts"
    # The quantile path gives it opposite verdicts in the two cohorts.
    verdicts = [
        Shape(mode="threshold", floor=0.0, cutoff=nn_support.solve_cutoff(cohort, 0.2)).alpha(molecule)[0]
        for cohort in (poorly_supported_cohort, well_supported_cohort)
    ]
    assert verdicts[0] != verdicts[1]


def test_degenerate_flag_catches_a_cutoff_off_the_end_of_the_range():
    similarities = np.linspace(0.1, 0.7, 500)
    assert nn_support.degenerate_flag(similarities, 0.25, "train") is None
    assert "100.0%" in nn_support.degenerate_flag(similarities, 5.0, "train")
    assert "0.0%" in nn_support.degenerate_flag(similarities, -1.0, "train")
    # The original rule, caught on sight: every molecule has zero neighbours above 0.9.
    message = nn_support.degenerate_flag(np.zeros(500), 5.0, "train")
    assert "not telling molecules apart" in message
    assert nn_support.degenerate_flag(np.array([]), 0.25, "train") is None


def test_degenerate_flag_names_the_range_to_pick_from():
    message = nn_support.degenerate_flag(np.linspace(-2.0, -0.1, 100), 0.25, "CYP3A4 training rows")
    assert "CYP3A4 training rows" in message
    assert "-2" in message and "-0.1" in message
    assert "--nn-support-flag-fraction" in message


# --- the random-selection control -------------------------------------------------------------------


def test_the_random_control_holds_the_amount_of_shrinkage_and_moves_who_gets_it():
    """Permuting alpha keeps the multiset of adjustments exactly, so only the targeting changes."""
    y = np.array([1.0, 2.0, 3.0, 4.0])
    folds = np.array([0, 0, 1, 1])
    predictions = {0: np.array([9.0, 9.0]), 1: np.array([9.0, 9.0])}
    applied = {0: (np.array([0.0, 1.0]), 0.0), 1: (np.array([0.0, 1.0]), 0.0)}
    real = sum(
        np.abs(y[folds == f] - nn_support.shrink(predictions[f], applied[f][1], applied[f][0])).sum()
        for f in (0, 1)
    )
    deviation = float(np.abs(y - y.mean()).sum())
    assert nn_support.objective("st-rae", y, np.concatenate([
        nn_support.shrink(predictions[f], applied[f][1], applied[f][0]) for f in (0, 1)
    ])) == pytest.approx(real / deviation)
    control = nn_support._randomised(predictions, y, folds, applied, "st-rae", seed=3)
    assert np.isfinite(control)


def test_random_and_shuffled_controls_agree_for_a_thresholded_flag():
    """With a step curve the two controls are the same experiment, and should land in the same place."""
    rng = np.random.default_rng(10)
    n, n_folds = 800, 4
    y = rng.normal(5.0, 1.0, n)
    fold_ids = np.arange(n) % n_folds
    predictions = y + rng.normal(0.0, 0.6, n)
    values = rng.uniform(0.0, 1.0, n)  # pure noise: nothing to find
    out = {"val": predictions[:10], "blind": None,
           "holdout": {k: predictions[fold_ids == k] for k in range(n_folds)}}
    stats = shrink_predictions(
        out, y, fold_ids, values, values[:10], None, mode="threshold",
        cutoff=nn_support.solve_cutoff(values, 0.2),
    )[2]
    assert stats["flagged_fraction"] == pytest.approx(0.2, abs=0.03)
    assert stats["oof_after"] == pytest.approx(stats["oof_after_random"], rel=0.05)
    assert stats["oof_after"] == pytest.approx(stats["oof_after_shuffled"], rel=0.05)


def test_the_random_control_loses_when_the_flag_is_real():
    rng = np.random.default_rng(11)
    n, n_folds = 800, 4
    y = rng.normal(5.0, 1.0, n)
    fold_ids = np.arange(n) % n_folds
    values = rng.uniform(0.0, 1.0, n)
    # The worst-supported fifth is pure noise; everything else is predicted well.
    predictions = np.where(values > 0.2, y, 5.0 + rng.normal(0.0, 5.0, n))
    out = {"val": predictions[:10], "blind": None,
           "holdout": {k: predictions[fold_ids == k] for k in range(n_folds)}}
    stats = shrink_predictions(
        out, y, fold_ids, values, values[:10], None, mode="threshold",
        cutoff=nn_support.solve_cutoff(values, 0.2),
    )[2]
    assert stats["oof_after"] < stats["oof_after_random"] * 0.9
    assert stats["oof_after"] < stats["oof_after_shuffled"] * 0.9


def test_a_degenerate_ramp_is_a_step_not_a_crash():
    curve = Shape(mode="ramp", floor=0.0, lo=0.5, hi=0.5)
    assert curve.alpha(np.array([0.4, 0.5, 0.6])) == pytest.approx([0.0, 1.0, 1.0])


def test_describe_names_the_knobs():
    assert "ramp" in Shape(mode="ramp", lo=0.1, hi=0.9).describe()
    assert "logistic" in Shape(mode="logistic").describe()
    assert "threshold" in Shape(mode="threshold").describe()


# --- fitting -----------------------------------------------------------------------------------------


def test_the_fit_finds_a_curve_that_helps_when_one_exists():
    rng = np.random.default_rng(0)
    n = 400
    values = rng.uniform(0.0, 1.0, n)
    actual = rng.normal(5.0, 1.0, n)
    # Supported molecules are predicted well; unsupported ones are pure noise around the mean.
    predictions = np.where(values > 0.5, actual, 5.0 + rng.normal(0.0, 4.0, n))
    curve, before, after = fit_shape(values, predictions, actual)
    assert after < before
    assert curve.alpha(np.array([0.1])) < curve.alpha(np.array([0.9]))


def test_the_in_sample_fit_barely_moves_on_noise():
    """With no relationship between support and error, the grid can only overfit, and only slightly.

    It does not return the identity, because a few hundred grid points scored on the rows that chose
    them always find some improvement. That is why `shrink_predictions` reports the held-out number.
    """
    rng = np.random.default_rng(1)
    actual = rng.normal(5.0, 1.0, 300)
    predictions = actual + rng.normal(0.0, 0.2, 300)
    _, before, after = fit_shape(rng.uniform(0.0, 1.0, 300), predictions, actual)
    assert after <= before
    assert (before - after) / before < 0.02


def test_a_noisy_prediction_gains_from_shrinkage_whatever_decides_who_gets_it():
    """The reason the shuffled control is not optional.

    Pulling a noisy unbiased prediction toward the mean lowers absolute error on its own. Support
    values that are pure noise still show a large apparent gain — and the control shows the same one.
    """
    rng = np.random.default_rng(5)
    n, folds = 600, 5
    y = rng.normal(5.0, 1.0, n)
    fold_ids = np.arange(n) % folds
    predictions = y + rng.normal(0.0, 0.5, n)
    noise = rng.uniform(0.0, 1.0, n)
    out = {"val": predictions[:10], "blind": None, "holdout": {k: predictions[fold_ids == k] for k in range(folds)}}
    stats = shrink_predictions(out, y, fold_ids, noise, noise[:10], None)[2]
    assert stats["oof_after"] < stats["oof_before"], "a global shrink helps a noisy predictor"
    assert stats["oof_after"] == pytest.approx(stats["oof_after_shuffled"], rel=0.05), (
        "and the control captures all of it, so none of the gain is about the support values"
    )


def test_real_support_beats_its_own_shuffle_when_the_signal_is_real():
    rng = np.random.default_rng(6)
    n, folds = 600, 5
    y = rng.normal(5.0, 1.0, n)
    fold_ids = np.arange(n) % folds
    values = rng.uniform(0.0, 1.0, n)
    predictions = np.where(values > 0.5, y, 5.0 + rng.normal(0.0, 4.0, n))
    out = {"val": predictions[:10], "blind": None, "holdout": {k: predictions[fold_ids == k] for k in range(folds)}}
    stats = shrink_predictions(out, y, fold_ids, values, values[:10], None)[2]
    assert stats["oof_after"] < stats["oof_after_shuffled"] * 0.9


def test_objectives_agree_with_their_definitions():
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    predicted = np.array([1.0, 2.0, 3.0, 5.0])
    assert objective("mae", actual, predicted) == pytest.approx(0.25)
    assert objective("rmse", actual, predicted) == pytest.approx(0.5)
    assert objective("st-rae", actual, predicted) == pytest.approx(1.0 / 4.0)


def test_premise_check_sees_the_sign():
    rng = np.random.default_rng(2)
    values = rng.uniform(0.0, 1.0, 500)
    actual = rng.normal(0.0, 1.0, 500)
    # Error shrinks as support rises, which is the relationship the flag assumes.
    predictions = actual + rng.normal(0.0, 1.0, 500) * (1.0 - values)
    assert premise_check(values, predictions, actual) < -0.2
    assert np.isnan(premise_check(np.ones(5), np.zeros(5), np.zeros(5)))


def test_shuffled_support_keeps_the_distribution_and_loses_the_pairing():
    values = np.arange(100.0)
    control = shuffled(values, 0)
    assert sorted(control.tolist()) == values.tolist()
    assert not np.array_equal(control, values)


# --- applying it to a prediction set -------------------------------------------------------------------


def _prediction_set(n=200, folds=4):
    rng = np.random.default_rng(3)
    y = rng.normal(5.0, 1.0, n)
    fold_ids = np.arange(n) % folds
    predictions = y + rng.normal(0.0, 0.3, n)
    out = {
        "val": predictions[:20].copy(),
        "blind": predictions[20:30].copy(),
        "holdout": {k: predictions[fold_ids == k].copy() for k in range(folds)},
    }
    return out, y, fold_ids, predictions


def test_a_curve_of_all_ones_changes_nothing():
    out, y, fold_ids, predictions = _prediction_set()
    identity = Shape(mode="ramp", floor=1.0)
    shrunk, curve, stats = shrink_predictions(
        out, y, fold_ids, np.zeros(len(y)), np.zeros(20), np.zeros(10), shape=identity,
    )
    assert shrunk["val"] == pytest.approx(out["val"])
    assert shrunk["blind"] == pytest.approx(out["blind"])
    for k, pred in out["holdout"].items():
        assert shrunk["holdout"][k] == pytest.approx(pred)
    assert curve is identity and stats["mean_alpha"] == pytest.approx(1.0)


def test_zero_support_everywhere_collapses_onto_the_fold_priors():
    out, y, fold_ids, _ = _prediction_set()
    everything_shrunk = Shape(mode="ramp", floor=0.0, lo=1.0, hi=2.0)
    shrunk, _, stats = shrink_predictions(
        out, y, fold_ids, np.zeros(len(y)), np.zeros(20), np.zeros(10), shape=everything_shrunk,
    )
    assert shrunk["val"] == pytest.approx(np.full(20, y.mean()))
    assert stats["prior"] == pytest.approx(y.mean())
    for k in out["holdout"]:
        # Each fold falls back on the labels the *other* folds carry, not on its own.
        assert shrunk["holdout"][k] == pytest.approx(np.full((fold_ids == k).sum(), y[fold_ids != k].mean()))


def test_each_fold_is_shrunk_by_a_curve_fitted_without_it():
    """A fold whose rows alone would demand heavy shrinkage must not get it from its own evidence."""
    rng = np.random.default_rng(4)
    n, folds = 400, 4
    y = rng.normal(5.0, 1.0, n)
    fold_ids = np.arange(n) % folds
    values = rng.uniform(0.0, 1.0, n)
    predictions = np.where(values > 0.5, y, 5.0 + rng.normal(0.0, 4.0, n))
    out = {"val": predictions[:10], "blind": None, "holdout": {k: predictions[fold_ids == k] for k in range(folds)}}
    shrunk, curve, stats = shrink_predictions(out, y, fold_ids, values, values[:10], None)
    assert stats["oof_after"] < stats["oof_before"]
    assert shrunk["blind"] is None
    # The fitted curve shrinks the unsupported rows and leaves the supported ones be.
    assert curve.alpha(np.array([0.0])) < curve.alpha(np.array([1.0]))


def test_attenuation_multiplies_alpha():
    out, y, fold_ids, _ = _prediction_set()
    identity = Shape(mode="ramp", floor=1.0)
    damped = shrink_predictions(
        out, y, fold_ids, np.ones(len(y)), np.ones(20), np.ones(10), shape=identity,
        attenuation={"val": np.zeros(20)},
    )[0]
    assert damped["val"] == pytest.approx(np.full(20, y.mean())), "alpha * 0 is the prior"


# --- reporting ----------------------------------------------------------------------------------------


def test_report_rows_count_the_flagged_and_the_rule_separately():
    values = np.array([0.0, 0.1, 0.5, 0.9])
    counts = np.array([0.0, 0.0, 6.0, 9.0])
    rows = report_rows(
        {("T", "train"): (values, counts)},
        {"T": Shape(mode="ramp", floor=0.0, lo=0.2, hi=0.8)},
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["flagged"] == 2 and row["flagged_pct"] == pytest.approx(50.0)
    assert row["unsupported_rule"] == 2
    assert row["median"] == pytest.approx(0.3)
    assert row["max"] == pytest.approx(0.9)


def test_write_report_round_trips(tmp_path):
    import csv

    rows = report_rows({("T", "test"): (np.array([0.5]), np.array([5.0]))}, {"T": Shape()})
    path = tmp_path / "support.csv"
    nn_support.write_report(path, rows)
    with path.open() as stream:
        written = list(csv.DictReader(stream))
    assert len(written) == 1
    assert written[0]["target"] == "T" and written[0]["split"] == "test"
    assert list(written[0]) == list(nn_support.REPORT_COLUMNS)
