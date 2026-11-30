"""Decision tree regressor for the CYP challenge."""

from typing import ClassVar, Optional

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from selenocysteine.models.base import CYPModel
from selenocysteine.models.hyperparams import Categorical, Int

DEFAULT_MAX_DEPTH = 5
DEFAULT_MIN_SAMPLES_SPLIT = 2
DEFAULT_MIN_SAMPLES_LEAF = 1
DEFAULT_RANDOM_STATE = 42


class DecisionTree(CYPModel):
    """Single decision tree wrapping sklearn DecisionTreeRegressor.

    `criterion`: squared_error, friedman_mse, absolute_error or poisson.
    """

    name: ClassVar[str] = "decision_tree"
    search_space: ClassVar = {
        "max_depth": Int(2, 20, specials=(None,)),
        "min_samples_split": Int(2, 40, log=True),
        "min_samples_leaf": Int(1, 40, log=True),
        "criterion": Categorical(("squared_error", "friedman_mse", "absolute_error", "poisson")),
    }

    def __init__(
        self,
        max_depth: Optional[int] = DEFAULT_MAX_DEPTH,
        min_samples_split: int = DEFAULT_MIN_SAMPLES_SPLIT,
        min_samples_leaf: int = DEFAULT_MIN_SAMPLES_LEAF,
        random_state: int = DEFAULT_RANDOM_STATE,
        criterion: str = "squared_error",
    ) -> None:
        self._model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            criterion=criterion,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)
