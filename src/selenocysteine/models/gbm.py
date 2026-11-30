"""LightGBM regressor for precomputed CYP features."""

from typing import ClassVar

import numpy as np

from selenocysteine.models.base import CYPModel
from selenocysteine.models.hyperparams import Categorical, Float, Int
from selenocysteine.models.device import resolve_device


class LightGBM(CYPModel):
    """Boosted trees; callers filter missing labels with models.utils.drop_nan_rows.

    `objective`: regression (L2), regression_l1, huber, fair, ... ; `alpha` is the
    Huber transition point (in label units) and is ignored by the other objectives.
    """

    name: ClassVar[str] = "lightgbm"
    search_space: ClassVar = {
        "n_estimators": Int(100, 2000, log=True),
        "learning_rate": Float(0.01, 0.3, log=True),
        "num_leaves": Int(8, 256, log=True),
        "min_child_samples": Int(5, 100, log=True),
        "subsample": Float(0.5, 1.0),
        "colsample_bytree": Float(0.2, 1.0),
        "reg_lambda": Float(1e-3, 10.0, log=True),
        "objective": Categorical(("regression", "regression_l1", "huber", "fair")),
        "alpha": Float(0.5, 2.0),
    }

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_depth: int = -1,
        min_child_samples: int = 20,
        random_state: int = 42,
        n_jobs: int = 1,
        device: str = "auto",
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        reg_lambda: float = 0.0,
        objective: str = "regression",
        alpha: float = 0.9,
    ) -> None:
        from lightgbm import LGBMRegressor

        self._auto = device == "auto"
        self._params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_child_samples=min_child_samples,
            # LightGBM only row-subsamples when bagging_freq > 0.
            subsample=subsample,
            subsample_freq=1 if subsample < 1.0 else 0,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            boosting_type="gbdt",
            objective=objective,
            alpha=alpha,
            device_type=resolve_device(device),
            verbosity=-1,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self._model = LGBMRegressor(**self._params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        from lightgbm.basic import LightGBMError

        try:
            self._model.fit(X, y)
        except LightGBMError:
            # The stock pip wheel is CPU-only; a GPU was detected but this build
            # can't use it. Only fall back when we auto-selected the device.
            if self._params["device_type"] != "cuda" or not self._auto:
                raise
            from lightgbm import LGBMRegressor

            self._params["device_type"] = "cpu"
            self._model = LGBMRegressor(**self._params)
            self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)
