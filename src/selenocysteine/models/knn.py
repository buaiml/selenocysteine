"""k-nearest-neighbour regressor for precomputed CYP features.

A kNN is nothing but its distance, so the metric has to suit the
representation. The registered inputs are of two kinds and want different
metrics: binary fingerprints (`morgan`, `maccs`, `avalon`) want Tanimoto,
while dense descriptors and learned embeddings (`rdkit`, `mordred`,
`chemeleon`, `unimol`, `atom_jepa`, the xTB blocks) want a Minkowski
distance on standardized columns.

`metric="auto"`, the default, picks between the two by looking at the feature
matrix at fit time and says on stdout which one it chose; name a metric
explicitly to take the decision away from it.
"""

import sys
from typing import ClassVar, Literal

import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from selenocysteine.models.base import CYPModel
from selenocysteine.models.hyperparams import Categorical, Float, Int

DEFAULT_N_NEIGHBORS = 10
DEFAULT_WEIGHTS = "distance"
DEFAULT_P = 2.0

# Metrics scikit-learn evaluates on boolean vectors. For binary vectors the
# Jaccard distance is 1 - Tanimoto, so metric="jaccard" is Tanimoto kNN.
BINARY_METRICS = frozenset({"jaccard", "dice", "rogerstanimoto", "russellrao", "sokalsneath"})

KNNMetric = Literal["auto", "jaccard", "euclidean", "manhattan", "cosine", "minkowski"]

# Metric chosen for binary and for continuous features when metric="auto".
AUTO_BINARY_METRIC = "jaccard"
AUTO_CONTINUOUS_METRIC = "euclidean"

_announced: set[str] = set()


def _announce(message: str) -> None:
    """Print `message` the first time this process sees it.

    The evaluator fits one model per target, fold and seed, and they all see
    features of the same kind, so the automatic choice is reported once rather
    than a few dozen times.
    """
    if message not in _announced:
        _announced.add(message)
        print(message)


def is_binary(X: np.ndarray) -> bool:
    """True when every feature value is 0 or 1, i.e. X is a binary fingerprint block.

    Count fingerprints and descriptor blocks fail this, and so does a binary
    fingerprint hstacked with anything continuous, which is the intent: a
    Tanimoto distance over mixed columns would not mean anything.
    """
    return bool(((X == 0.0) | (X == 1.0)).all())


class KNN(CYPModel):
    """Distance-weighted k-nearest-neighbour regression on precomputed features.

    `metric` is the decision that matters:
      auto       jaccard for an all-binary feature matrix, else euclidean (reported on stdout)
      jaccard    Jaccard distance on the bits, i.e. 1 - Tanimoto (alias: tanimoto)
      euclidean  L2, the sklearn default
      manhattan  L1
      cosine     angle between the feature vectors
      minkowski  L_p, with `p` the order

    Non-binary metrics are computed on columns standardized by a StandardScaler
    fitted on the training rows, because RDKit and Mordred descriptors span
    several orders of magnitude and a handful of large columns would otherwise
    be the whole distance. Binary metrics see the bits unscaled (scaling them
    would destroy the only thing Tanimoto is defined on).

    `weights="distance"` weights each neighbour by 1/distance, which suits SAR
    data where the nearest analogue says much more than the tenth one.

    Callers filter missing labels with models.utils.drop_nan_rows, as in the
    evaluator; non-finite features (an unparsable SMILES gives an all-NaN row)
    must likewise be dealt with before fitting, as the evaluator does with
    models.utils.zero_nonfinite_features. Scaling and the resolved metric are
    learned during fit and reused unchanged in predict.
    """

    name: ClassVar[str] = "knn"
    search_space: ClassVar = {
        "n_neighbors": Int(1, 50, log=True),
        "weights": Categorical(("distance", "uniform")),
        "metric": Categorical(
            ("jaccard", "euclidean", "manhattan", "cosine", "minkowski"),
            # "auto" is accepted on the command line but never searched: tuning
            # should choose a metric outright, not re-derive one per trial.
            aliases={"auto": "auto", "tanimoto": "jaccard"},
        ),
        "p": Float(1.0, 3.0),
    }

    def __init__(
        self,
        n_neighbors: int = DEFAULT_N_NEIGHBORS,
        weights: str = DEFAULT_WEIGHTS,
        metric: KNNMetric = "auto",
        p: float = DEFAULT_P,
        n_jobs: int = 1,
    ) -> None:
        self._metric = metric
        self._n_neighbors = n_neighbors
        # `metric` stays "auto" on the estimator until fit resolves it; sklearn
        # validates its parameters at fit time, so nothing reads it before then.
        self._model = KNeighborsRegressor(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            p=p,
            n_jobs=n_jobs,
        )
        self._scaler = StandardScaler()

    def _resolve_metric(self, X: np.ndarray) -> str:
        """The metric to fit with: the one asked for, or one chosen from X and reported."""
        if self._metric != "auto":
            return self._metric
        binary = is_binary(X)
        chosen = AUTO_BINARY_METRIC if binary else AUTO_CONTINUOUS_METRIC
        kind = "binary" if binary else "continuous"
        note = " (1 - Tanimoto)" if binary else " on standardized columns"
        _announce(f"[knn] metric=auto chose {chosen}{note}: {X.shape[1]} {kind} feature columns")
        return chosen

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        """X as the fitted metric wants it: bits as booleans, anything else standardized.

        sklearn casts to boolean for a binary metric itself, with a
        DataConversionWarning on every call; doing it here is the same
        arithmetic without the noise.
        """
        if self._model.metric in BINARY_METRICS:
            return np.asarray(X) != 0.0
        return self._scaler.transform(X)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.set_params(metric=self._resolve_metric(X))
        if self._model.metric not in BINARY_METRICS:
            self._scaler.fit(X)
        # A fold smaller than k is still worth fitting, on every row it has.
        neighbors = min(self._n_neighbors, len(y)) or 1
        if neighbors != self._n_neighbors:
            print(
                f"WARNING: knn n_neighbors={self._n_neighbors} exceeds the {len(y)} training rows; "
                f"using {neighbors}",
                file=sys.stderr,
            )
        self._model.set_params(n_neighbors=neighbors)
        self._model.fit(self._prepare(X), y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(self._prepare(X))
