"""Synthetic contract checks for the kNN regressor: metric choice, scaling and the fit/predict contract."""

import warnings

import numpy as np
import pytest
from sklearn.exceptions import DataConversionWarning
from sklearn.neighbors import KNeighborsRegressor

from selenocysteine.models import CYPModel, REGISTRY
from selenocysteine.models import knn as knn_module
from selenocysteine.models.hyperparams import parse_model_spec
from selenocysteine.models.knn import BINARY_METRICS, KNN, is_binary
from selenocysteine.models.utils import drop_nan_rows


@pytest.fixture(autouse=True)
def fresh_announcements(monkeypatch):
    """Forget what the automatic metric choice has already reported, so capsys sees this test's own line."""
    monkeypatch.setattr(knn_module, "_announced", set())


def _fingerprints(n: int = 80, bits: int = 32, seed: int = 7) -> np.ndarray:
    """A float matrix of 0s and 1s, as the binary representations hand one over."""
    rng = np.random.default_rng(seed)
    return (rng.random((n, bits)) < 0.25).astype(np.float64)


def _descriptors(n: int = 80, columns: int = 6, seed: int = 7) -> np.ndarray:
    """Continuous columns whose magnitudes differ wildly, as RDKit descriptors do."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, columns)) * np.array([1.0, 1e3, 1e-2, 50.0, 1.0, 1e4][:columns])


def test_registered_under_its_name():
    assert REGISTRY["knn"] is KNN
    assert KNN.name == "knn"
    assert issubclass(KNN, CYPModel)
    assert isinstance(KNN(), CYPModel)


def test_defaults_are_distance_weighted_and_auto():
    model = KNN()
    assert model._metric == "auto"
    params = model._model.get_params()
    assert params["weights"] == "distance"
    assert params["n_neighbors"] == 10
    assert params["n_jobs"] == 1


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("knn", {}),
        ("knn(n_neighbors=5)", {"n_neighbors": 5}),
        ("knn[metric=tanimoto]", {"metric": "jaccard"}),
        ("knn(metric=auto)", {"metric": "auto"}),
        ("knn(weights=uniform, metric=minkowski, p=1.5)", {"weights": "uniform", "metric": "minkowski", "p": 1.5}),
    ],
)
def test_model_spec_parsing(spec, expected):
    parsed = parse_model_spec(spec)
    assert parsed.cls is KNN
    assert parsed.params == expected
    assert isinstance(parsed(), KNN)


@pytest.mark.parametrize("spec", ["knn(metric=l2)", "knn(n_neighbors=2.5)", "knn(leaf_size=10)"])
def test_model_spec_rejects_bad_arguments(spec):
    with pytest.raises(ValueError):
        parse_model_spec(spec)


def test_is_binary_separates_fingerprints_from_descriptors():
    assert is_binary(_fingerprints())
    assert not is_binary(_descriptors())
    # A fingerprint hstacked with anything continuous is no longer Tanimoto territory.
    assert not is_binary(np.hstack([_fingerprints(), _descriptors()]))


def test_auto_metric_picks_jaccard_on_bits_and_says_so(capsys):
    X = _fingerprints()
    y = X[:, 0] + 0.5 * X[:, 1]
    model = KNN(n_neighbors=3)
    model.fit(X, y)
    assert model._model.metric == "jaccard"
    assert model._model.metric in BINARY_METRICS
    # Binary metrics must see the bits unscaled; the scaler is never fitted.
    assert not hasattr(model._scaler, "mean_")
    out = capsys.readouterr().out
    assert "jaccard" in out and "Tanimoto" in out


def test_auto_metric_picks_euclidean_on_descriptors_and_scales(capsys):
    X = _descriptors()
    y = X[:, 0]
    model = KNN(n_neighbors=3)
    model.fit(X, y)
    assert model._model.metric == "euclidean"
    assert model._scaler.mean_.shape == (X.shape[1],)
    out = capsys.readouterr().out
    assert "euclidean" in out and "standardized" in out


def test_auto_metric_is_announced_once_per_decision(capsys):
    X = _fingerprints()
    y = X[:, 0]
    for _ in range(3):
        KNN(n_neighbors=3).fit(X, y)
    assert capsys.readouterr().out.count("[knn]") == 1


def test_explicit_metric_is_not_overridden(capsys):
    X = _fingerprints()
    y = X[:, 0]
    model = KNN(n_neighbors=3, metric="euclidean")
    model.fit(X, y)
    assert model._model.metric == "euclidean"
    # Standardization applies to every non-binary metric, bits included.
    assert model._scaler.mean_.shape == (X.shape[1],)
    assert "[knn]" not in capsys.readouterr().out


def test_continuous_features_are_standardized_so_column_units_do_not_matter():
    X = _descriptors()
    y = X[:, 0] + X[:, 2]
    X_val = _descriptors(n=10, seed=11)
    rescaled = np.array([1.0, 1e-4, 1e3, 0.1, 7.0, 1e-5])

    scaled = KNN(n_neighbors=5)
    scaled.fit(X, y)
    reunit = KNN(n_neighbors=5)
    reunit.fit(X * rescaled, y)

    np.testing.assert_allclose(reunit.predict(X_val * rescaled), scaled.predict(X_val), rtol=1e-6, atol=1e-8)


def test_unscaled_euclidean_would_have_been_dominated_by_the_big_column():
    """The scaling the model adds is load-bearing, not decoration."""
    X = _descriptors()
    y = X[:, 0]
    X_val = _descriptors(n=10, seed=11)
    raw = KNeighborsRegressor(n_neighbors=5, weights="distance", metric="euclidean")
    raw.fit(X, y)
    scaled = KNN(n_neighbors=5)
    scaled.fit(X, y)
    assert not np.allclose(raw.predict(X_val), scaled.predict(X_val))


def test_jaccard_distance_is_one_minus_tanimoto():
    X = _fingerprints(n=40, bits=16)
    y = np.arange(40, dtype=float)
    model = KNN(n_neighbors=4, metric="jaccard", weights="uniform")
    model.fit(X, y)
    query = X[:5]
    _, indices = model._model.kneighbors(query.astype(bool))

    bits = X.astype(bool)
    for row, neighbours in zip(query.astype(bool), indices):
        intersection = (bits & row).sum(axis=1)
        union = (bits | row).sum(axis=1)
        tanimoto = np.where(union > 0, intersection / np.maximum(union, 1), 1.0)
        # The chosen neighbours are the four highest Tanimoto similarities.
        assert set(np.argsort(-tanimoto)[:4]) == set(neighbours)


def test_binary_metric_does_not_warn_about_boolean_conversion():
    X = _fingerprints()
    y = X[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataConversionWarning)
        model = KNN(n_neighbors=3, metric="jaccard")
        model.fit(X, y)
        model.predict(X[:4])


def test_distance_weighting_favours_the_nearest_analogue():
    X = np.array([[0.0], [1.0], [10.0]])
    y = np.array([0.0, 1.0, 100.0])
    near = KNN(n_neighbors=3, metric="euclidean", weights="distance")
    near.fit(X, y)
    flat = KNN(n_neighbors=3, metric="euclidean", weights="uniform")
    flat.fit(X, y)
    query = np.array([[0.1]])
    assert near.predict(query)[0] < flat.predict(query)[0]


def test_n_neighbors_is_clamped_to_a_small_training_set(capsys):
    X = _descriptors(n=4)
    y = np.arange(4, dtype=float)
    model = KNN(n_neighbors=10)
    model.fit(X, y)
    assert model._model.get_params()["n_neighbors"] == 4
    assert "exceeds the 4 training rows" in capsys.readouterr().err
    assert np.isfinite(model.predict(X)).all()


@pytest.mark.parametrize("metric", ["auto", "jaccard", "euclidean", "manhattan", "cosine", "minkowski"])
def test_fit_predict_contract(metric):
    rng = np.random.default_rng(2026)
    X_train = _fingerprints(n=64, bits=24) if metric in ("auto", "jaccard") else rng.normal(size=(64, 6))
    y_train = 2 * X_train[:, 0] - X_train[:, 1] + rng.normal(scale=0.1, size=64)
    y_train[3] = np.nan
    X_train, y_train = drop_nan_rows(X_train, y_train)
    X_val = X_train[:5] if metric in ("auto", "jaccard") else rng.normal(size=(5, 6))

    model = KNN(n_neighbors=5, metric=metric)
    assert model.fit(X_train, y_train) is None
    batch = model.predict(X_val)
    singles = [model.predict(row[None, :]) for row in X_val]
    permutation = np.array([3, 0, 4, 1, 2])
    reordered = model.predict(X_val[permutation])

    assert batch.shape == (len(X_val),)
    assert np.isfinite(batch).all()
    for single in singles:
        assert single.shape == (1,)
    np.testing.assert_allclose(np.concatenate(singles), batch, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(reordered, batch[permutation], rtol=1e-6, atol=1e-8)


def test_zeroed_invalid_smiles_row_still_gets_a_prediction():
    """An unparsable SMILES is an all-zero row after zero_nonfinite_features; it must not raise."""
    X = _fingerprints()
    y = X[:, 0] + 0.5 * X[:, 1]
    model = KNN(n_neighbors=5)
    model.fit(X, y)
    prediction = model.predict(np.zeros((1, X.shape[1])))
    assert prediction.shape == (1,)
    assert np.isfinite(prediction).all()


def test_search_space_covers_the_exposed_knobs():
    assert set(KNN.search_space) == {"n_neighbors", "weights", "metric", "p"}
    for name, param in KNN.search_space.items():
        assert param.grid(3), name
    assert "auto" not in KNN.search_space["metric"].choices
