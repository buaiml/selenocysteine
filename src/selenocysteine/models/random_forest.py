"""Random forest regressor for precomputed CYP features."""

from typing import ClassVar

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from selenocysteine.models.base import CYPModel
from selenocysteine.models.hyperparams import Categorical, Float, Int


class RandomForest(CYPModel):
    """Bagged trees; callers filter missing labels with models.utils.drop_nan_rows.

    `criterion` is the split-quality measure (regression's "information gain"):
    squared_error (variance reduction), friedman_mse, absolute_error (median
    splits, robust to outliers but much slower to fit) or poisson.
    """

    name: ClassVar[str] = "random_forest"
    search_space: ClassVar = {
        "n_estimators": Int(100, 1000, log=True),
        "max_depth": Int(4, 40, log=True, specials=(None,)),
        "min_samples_leaf": Int(1, 20, log=True),
        "max_features": Float(0.05, 1.0, log=True),
        "criterion": Categorical(("squared_error", "friedman_mse", "absolute_error", "poisson")),
    }

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: float = 1.0,
        random_state: int = 42,
        n_jobs: int = 1,
        criterion: str = "squared_error",
    ) -> None:
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            criterion=criterion,
            bootstrap=True,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)
