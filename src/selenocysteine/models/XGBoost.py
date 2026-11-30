"""XGBoost regressor for precomputed CYP features."""

from typing import ClassVar

import numpy as np

from selenocysteine.models.base import CYPModel
from selenocysteine.models.hyperparams import Categorical, Float, Int
from selenocysteine.models.device import resolve_device


class XGBoost(CYPModel):
    """Boosted trees; callers filter missing labels with models.utils.drop_nan_rows.

    `objective`: reg:squarederror, reg:absoluteerror, reg:pseudohubererror, ... ;
    `huber_slope` only affects reg:pseudohubererror.
    """

    name: ClassVar[str] = "xgboost"
    search_space: ClassVar = {
        "n_estimators": Int(100, 2000, log=True),
        "learning_rate": Float(0.01, 0.3, log=True),
        "max_depth": Int(2, 12),
        "min_child_weight": Float(1.0, 20.0, log=True),
        "subsample": Float(0.5, 1.0),
        "colsample_bytree": Float(0.2, 1.0),
        "reg_lambda": Float(1e-3, 10.0, log=True),
        "objective": Categorical(("reg:squarederror", "reg:absoluteerror", "reg:pseudohubererror")),
        "huber_slope": Float(0.5, 2.0),
    }

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        random_state: int = 42,
        n_jobs: int = 1,
        device: str = "auto",
        min_child_weight: float = 1.0,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        reg_lambda: float = 1.0,
        objective: str = "reg:squarederror",
        huber_slope: float = 1.0,
    ) -> None:
        from xgboost import XGBRegressor

        self._model = XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            objective=objective,
            booster="gbtree",
            tree_method="hist",
            device=resolve_device(device),
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
            # Passed only when used: XGBoost warns about parameters an objective ignores.
            **({"huber_slope": huber_slope} if objective == "reg:pseudohubererror" else {}),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)
