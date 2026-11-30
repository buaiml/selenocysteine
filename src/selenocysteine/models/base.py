"""Abstract base class for CYP challenge models."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import numpy as np

if TYPE_CHECKING:
    from selenocysteine.models.hyperparams import Param



class CYPModel(ABC):
    """Base class for CYP challenge models.

    Operates on pre-computed feature matrices: fit(X, y) / predict(X).
    """

    name: ClassVar[str] = "base"
    # Constructor arguments worth tuning, and where to look (see models.hyperparams).
    search_space: ClassVar[dict[str, "Param"]] = {}

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the model on feature matrix X and target vector y."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predictions for every row in X."""
