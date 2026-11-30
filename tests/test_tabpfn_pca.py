"""TabPFN's built-in PCA: wide inputs are reduced before the regressor sees them."""

import numpy as np
import pytest

from selenocysteine.models.TabPFN import WIDE_FEATURES, TabPFN
from selenocysteine.models.hyperparams import parse_model_spec


class _Recorder:
    """Stands in for TabPFNRegressor, recording the width of whatever it is handed."""

    def __init__(self):
        self.fit_shape = None
        self.predict_shape = None

    def fit(self, X, y):
        self.fit_shape = np.shape(X)

    def predict(self, X):
        self.predict_shape = np.shape(X)
        return np.zeros(len(X))


@pytest.fixture
def model(monkeypatch):
    """A TabPFN whose regressor is a recorder, so tests assert on shapes without running inference."""
    def build(**kwargs):
        m = TabPFN(**kwargs)
        m._model = _Recorder()
        return m
    return build


def _data(n_rows=40, n_features=400, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_rows, n_features)).astype(np.float32), rng.normal(size=n_rows)


def test_wide_input_is_reduced_to_the_default_width(model):
    X, y = _data(n_rows=600, n_features=400)
    m = model(device="cpu")
    m.fit(X, y)
    assert m._model.fit_shape == (600, WIDE_FEATURES)
    m.predict(X[:5])
    assert m._model.predict_shape == (5, WIDE_FEATURES)


def test_components_are_clamped_to_the_row_count(model):
    # Fewer rows than components: PCA cannot produce more than min(rows, features).
    X, y = _data(n_rows=40, n_features=400)
    m = model(device="cpu")
    m.fit(X, y)
    assert m._model.fit_shape == (40, 40)


def test_narrow_input_passes_through_untouched(model):
    X, y = _data(n_rows=40, n_features=10)
    m = model(device="cpu")
    m.fit(X, y)
    assert m._pca is None
    assert m._model.fit_shape == (40, 10)


def test_pca_none_disables_reduction(model):
    X, y = _data(n_rows=600, n_features=400)
    m = model(pca=None, device="cpu")
    m.fit(X, y)
    assert m._pca is None
    assert m._model.fit_shape == (600, 400)


def test_custom_width_is_honoured(model):
    X, y = _data(n_rows=600, n_features=400)
    m = model(pca=32, device="cpu")
    m.fit(X, y)
    assert m._model.fit_shape == (600, 32)


def test_predict_reuses_the_pca_fitted_on_train(model):
    X, y = _data(n_rows=600, n_features=400)
    m = model(pca=16, device="cpu")
    m.fit(X, y)
    before = m._pca.components_.copy()
    m.predict(_data(n_rows=5, n_features=400, seed=1)[0])
    np.testing.assert_array_equal(m._pca.components_, before)


@pytest.mark.parametrize("spec, expected", [
    ("tabpfn", {}),
    ("tabpfn[pca=128]", {"pca": 128}),
    ("tabpfn[pca=None]", {"pca": None}),
    ("tabpfn(pca=64)", {"pca": 64}),
])
def test_spec_syntax_reaches_the_model(spec, expected):
    assert parse_model_spec(spec).params == expected


def test_spec_label_records_the_width():
    assert parse_model_spec("tabpfn[pca=128]").name == "tabpfn(pca=128)"


@pytest.mark.parametrize("bad", [0, -5])
def test_non_positive_width_is_rejected(bad):
    with pytest.raises(ValueError, match="positive number of components"):
        TabPFN(pca=bad)
