"""L2-regularised linear regressors for the CYP challenge.

`Ridge` takes a `loss`: squared error (plain ridge), the regression hinge
(epsilon-insensitive, i.e. a linear SVR), its squared form, or Huber. All of
them keep the same L2 penalty `alpha`, so only the data term changes.
"""

from typing import ClassVar, Literal

import numpy as np
from sklearn.linear_model import HuberRegressor
from sklearn.linear_model import Ridge as RidgeRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

from selenocysteine.models.base import CYPModel
from selenocysteine.models.hyperparams import Categorical, Float

DEFAULT_ALPHA = 1.0
DEFAULT_EPSILON = 0.1
DEFAULT_HUBER_DELTA = 1.35

RidgeLoss = Literal["squared", "epsilon_insensitive", "squared_epsilon_insensitive", "huber"]


def _regressor(loss: RidgeLoss, alpha: float, epsilon: float, huber_delta: float, max_iter: int):
    if loss == "squared":
        return RidgeRegressor(alpha=alpha)
    if loss in ("epsilon_insensitive", "squared_epsilon_insensitive"):
        # Ridge minimises ||y - Xw||^2 + alpha ||w||^2; LinearSVR minimises
        # 0.5 ||w||^2 + C * sum(loss). Matching the penalty-to-data ratio gives C = 1 / (2 alpha).
        return LinearSVR(
            C=1.0 / (2.0 * alpha),
            epsilon=epsilon,
            loss=loss,
            dual="auto",
            max_iter=max_iter,
        )
    if loss == "huber":
        # HuberRegressor's penalty is alpha ||w||^2, the same as Ridge.
        return HuberRegressor(alpha=alpha, epsilon=huber_delta, max_iter=max_iter)
    raise ValueError(f"Unknown ridge loss {loss!r}")


class Ridge(CYPModel):
    """Standardized L2-penalised linear regression on finite, precomputed features and labels.

    `loss` picks the data term:
      squared                      plain ridge
      epsilon_insensitive          regression hinge, max(0, |y - f| - epsilon) (linear SVR)
      squared_epsilon_insensitive  the hinge squared
      huber                        squared near zero, linear past `huber_delta` (in residual SDs)

    Callers filter missing labels with models.utils.drop_nan_rows, as in the
    evaluator. Scaling is learned during fit and reused unchanged in predict.
    """

    name: ClassVar[str] = "ridge"
    search_space: ClassVar = {
        "alpha": Float(1e-3, 1e3, log=True),
        "loss": Categorical(
            ("squared", "epsilon_insensitive", "squared_epsilon_insensitive", "huber"),
            aliases={"hinge": "epsilon_insensitive", "squared_hinge": "squared_epsilon_insensitive"},
        ),
        "epsilon": Float(0.0, 0.5),
        "huber_delta": Float(1.0, 3.0),
    }

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        loss: RidgeLoss = "squared",
        epsilon: float = DEFAULT_EPSILON,
        huber_delta: float = DEFAULT_HUBER_DELTA,
        max_iter: int = 10_000,
    ) -> None:
        self._model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", _regressor(loss, alpha, epsilon, huber_delta, max_iter)),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)
