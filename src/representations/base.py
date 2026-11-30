"""Abstract base classes for molecular representations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar, Sequence

import numpy as np
import polars as pl


class Representation(ABC):
    """Transforms a Series of SMILES strings into a feature matrix."""

    name: ClassVar[str] = "base"

    @abstractmethod
    def transform(self, smiles: pl.Series) -> np.ndarray:
        """Return a (n_molecules, n_features) float64 array."""


@dataclass(frozen=True)
class Supervision:
    """The labelled candidate pool one fold's supervised features are built from.

    `pool` holds the rows a query may borrow a label from: the labelled training rows
    *outside* the fold being evaluated. It carries the SMILES column and the scored
    target columns named by `targets`, plus any confidence-bound columns a
    representation chooses to read.

    `universe` lists every molecule the run will query under this pool, across every
    split and every fold. It exists so a representation that builds an all-pairs matrix
    can key its cache on one molecule set for the whole run instead of a different one
    per fold. Left empty it defaults to the query rows plus the pool.

    `baseline` is a (len(pool), len(targets)) array of a base model's *out-of-fold*
    predictions for the pool rows, in the pool's row order and the targets' column
    order. A representation that works in residuals needs it; one that works in raw
    labels does not, and None is the honest way to say there isn't one.
    """

    pool: pl.DataFrame
    targets: tuple[str, ...]
    universe: tuple[str, ...] = field(default=())
    baseline: np.ndarray | None = None


class SupervisedRepresentation(ABC):
    """A representation whose columns depend on the training labels and the fold split.

    Deliberately not a :class:`Representation`: there is no label-free
    `transform(smiles)` to fall back to, so this cannot be dropped into the ordinary
    input registry, cannot be served from the on-disk feature cache (which is keyed by
    SMILES alone and so would hand every fold the same, leaked, rows), and cannot be
    computed at all without being handed a :class:`Supervision`. Anything that wants
    these features has to say which fold it is holding out.
    """

    name: ClassVar[str] = "supervised"

    @abstractmethod
    def transform(self, smiles: pl.Series, supervision: Supervision) -> np.ndarray:
        """Return a (n_molecules, n_features) float64 array for the given candidate pool."""

    @abstractmethod
    def feature_names(self, targets: Sequence[str]) -> list[str]:
        """Return the emitted column names, in order, for the given target columns."""
