"""TabPFN regressor for the CYP challenge.

TabPFN-3.5 accepts at most 20,000 features and 1,000,000 rows, so wide
representations may need reducing before they fit. This model reduces them
itself: inputs wider than `pca` columns (256 by default) are projected to that
many with PCA, fit on the training rows in `fit` and reapplied in `predict`.

Turn it off with `tabpfn[pca=None]`, or choose another width with
`tabpfn[pca=128]`. An explicit `--dimred` runs first, so it wins whenever it
reduces below this width.
"""

from typing import ClassVar, Literal

import numpy as np

from selenocysteine.models.base import CYPModel
from selenocysteine.models.hyperparams import Float, Int

# Above this many features `se run` warns when no --dimred is given.
WIDE_FEATURES = 256


class TabPFN(CYPModel):
    """In-context tabular regressor; no gradient training happens in fit().

    Callers filter missing labels with models.utils.drop_nan_rows.
    """

    name: ClassVar[str] = "tabpfn"
    search_space: ClassVar = {
        "n_estimators": Int(4, 32, log=True, specials=("auto",)),
        "softmax_temperature": Float(0.5, 1.0, specials=("auto",)),
    }

    def __init__(
        self,
        n_estimators: int | Literal["auto"] = "auto",
        softmax_temperature: float | Literal["auto"] = "auto",
        ignore_pretraining_limits: bool = False,
        device: str = "auto",
        model_path: str = "auto",
        random_state: int = 42,
        pca: int | None = WIDE_FEATURES,
    ) -> None:
        from tabpfn import TabPFNRegressor

        if pca is not None and pca < 1:
            raise ValueError(f"tabpfn: pca must be a positive number of components or None, got {pca!r}")
        self._pca_components = pca
        self._pca = None
        self._device = device
        self._model = TabPFNRegressor(
            n_estimators=n_estimators,
            softmax_temperature=softmax_temperature,
            ignore_pretraining_limits=ignore_pretraining_limits,
            device=device,
            model_path=model_path,
            random_state=random_state,
        )

    def _reduce(self, X: np.ndarray) -> np.ndarray:
        """Project X with the PCA fitted in `fit`, or return it unchanged when no reduction applies."""
        return X if self._pca is None else self._pca.transform(X)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        from selenocysteine.models.dimred import TorchPCA

        # Only reduce what is actually too wide; a narrower input is passed through untouched.
        if self._pca_components is not None and np.shape(X)[1] > self._pca_components:
            self._pca = TorchPCA(n_components=self._pca_components, device=self._device).fit(X)
        self._model.fit(self._reduce(X), y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(self._reduce(X))
