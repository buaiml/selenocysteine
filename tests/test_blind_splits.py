"""Histogram-matched and analog-series holdouts."""

import numpy as np
import polars as pl
import pytest

from selenocysteine.data_tools.split_column import (
    _histogram,
    _histogram_cost,
    _median_cost,
    assign_analog_series_splits,
    assign_blindlike_splits,
    blindlike_targets,
)

TARGET = "CYP1A2_pIC50_direct_inhibition"

# Two congeneric series plus singletons, so analog selection has something to find.
_SERIES = (
    [f"c1ccccc1C(=O)N{'C' * n}" for n in range(1, 9)]
    + [f"c1ccc(Cl)cc1S(=O)(=O)N{'C' * n}" for n in range(1, 9)]
    + [f"C{'C' * n}OCCN" for n in range(1, 9)]
)


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    return pl.DataFrame({
        "SMILES": _SERIES,
        TARGET: rng.uniform(3.0, 9.0, len(_SERIES)).tolist(),
    })


def test_histogram_normalises_and_sums_to_one():
    h = _histogram([0.1, 0.1, 0.9])
    assert h.sum() == pytest.approx(1.0)
    assert len(h) == 20


def test_histogram_of_nothing_is_all_zero():
    assert _histogram([]).sum() == 0.0


def test_median_cost_ignores_shape_that_histogram_cost_catches():
    # Same median, very different distributions.
    centred = [0.5] * 20
    split = [0.1] * 10 + [0.9] * 10
    median = _median_cost(0.5)
    assert median(centred) == pytest.approx(median(split))

    cost = _histogram_cost(_histogram(centred))
    assert cost(centred) < cost(split)


def test_histogram_cost_is_zero_against_itself():
    values = [0.2, 0.3, 0.3, 0.8]
    assert _histogram_cost(_histogram(values))(values) == pytest.approx(0.0)


def test_blindlike_targets_reports_a_histogram():
    measured = blindlike_targets(_SERIES[:4], _SERIES[4:])
    assert measured["histogram"].sum() == pytest.approx(1.0)
    assert 0.0 <= measured["median_nn"] <= 1.0


def test_a_reference_set_switches_matching_to_the_distribution(frame):
    splits, report = assign_blindlike_splits(
        frame, [TARGET], _SERIES[:6], val_fraction=0.3, test_fraction=0.0, seed=1,
    )
    assert set(splits.to_list()) <= {"train", "val", "test"}
    assert splits.to_list().count("val") > 0
    assert report["histogram_distance"] >= 0.0


def test_bare_targets_still_match_the_median_without_a_reference(frame):
    # No reference set to describe a distribution, so the median is all there is to aim at.
    splits, report = assign_blindlike_splits(
        frame, [TARGET],
        targets={"unseen_scaffold_fraction": 0.5, "median_nn": 0.5},
        val_fraction=0.3, test_fraction=0.0, seed=1,
    )
    assert splits.to_list().count("val") > 0
    assert "histogram_distance" not in report


def test_analog_series_keeps_parents_in_train(frame):
    splits, report = assign_analog_series_splits(
        frame, [TARGET], n_parents=2, max_analogs=3, similarity=0.3, seed=0,
    )
    assignment = splits.to_list()
    values = frame[TARGET].to_list()
    parents = sorted(range(len(values)), key=lambda i: values[i], reverse=True)[:2]
    # The whole point of the design: the potent parent is a training example, its neighbours are not.
    for parent in parents:
        assert assignment[parent] == "train"
    assert report["n_held_out"] > 0


def test_analog_series_holds_out_only_similar_molecules(frame):
    from rdkit import DataStructs

    from selenocysteine.data_tools.split_column import _morgan_fingerprints

    splits, _ = assign_analog_series_splits(
        frame, [TARGET], n_parents=3, max_analogs=5, similarity=0.4, seed=0,
    )
    assignment = splits.to_list()
    fps = _morgan_fingerprints(frame["SMILES"].to_list())
    held = [i for i, a in enumerate(assignment) if a == "val"]
    kept = [i for i, a in enumerate(assignment) if a == "train"]
    for i in held:
        best = max(DataStructs.TanimotoSimilarity(fps[i], fps[j]) for j in kept if fps[j] is not None)
        assert best >= 0.4


def test_analog_series_respects_the_series_cap(frame):
    _, report = assign_analog_series_splits(
        frame, [TARGET], n_parents=2, max_analogs=2, similarity=0.1, seed=0,
    )
    assert report["mean_series_size"] <= 2.0


def test_analog_series_rejects_an_absent_target(frame):
    with pytest.raises(ValueError, match="None of the scored columns"):
        assign_analog_series_splits(frame, ["not_a_column"])
