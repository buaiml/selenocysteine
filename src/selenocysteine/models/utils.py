"""Shared preprocessing utilities for CYP models."""

import sys
from typing import Optional, Sequence, Tuple

import numpy as np


def drop_nan_rows(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    label: str = "",
    *,
    return_mask: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]] | Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Drop rows with any non-finite feature, or (if y given) a non-finite target.

    CYP target columns are sparse — most compounds were only assayed against
    a subset of the four enzymes — so a non-finite/missing y is expected and
    must be filtered here, not just non-finite X (invalid SMILES).
    Prints a message if any rows are dropped.
    Returns (X_clean, y_clean) — y_clean is None when y is None.
    With return_mask=True, also return the same row mask for aligned metadata.
    """
    mask = np.isfinite(X).all(axis=1)
    if y is not None:
        mask &= np.isfinite(y)
    n_dropped = int((~mask).sum())
    if n_dropped > 0:
        tag = f" ({label})" if label else ""
        print(f"Dropped {n_dropped} of {len(X)} examples with non-finite features/target{tag}")
    cleaned = (X[mask], y[mask] if y is not None else None)
    return (*cleaned, mask) if return_mask else cleaned


def zero_nonfinite_features(
    X: np.ndarray,
    label: str = "",
    names: Optional[Sequence[str]] = None,
    *,
    max_listed: int = 5,
) -> np.ndarray:
    """Return a copy of X with NaN/inf feature values set to 0, reporting where they were.

    Rows are kept (unlike drop_nan_rows) so a molecule whose featurizer failed still
    gets a prediction. Warns on stderr with the affected row indices (and names, e.g.
    SMILES, when given) and how many feature columns were zeroed in each.
    """
    bad = ~np.isfinite(X)
    bad_rows = np.flatnonzero(bad.any(axis=1))
    if len(bad_rows) == 0:
        return X
    tag = f" ({label})" if label else ""
    print(
        f"WARNING: zeroed {int(bad.sum())} non-finite feature values in {len(bad_rows)} of {len(X)} rows{tag}",
        file=sys.stderr,
    )
    for i in bad_rows[:max_listed]:
        who = f" {names[i]}" if names is not None else ""
        print(f"  row {i}{who}: {int(bad[i].sum())} of {X.shape[1]} features", file=sys.stderr)
    if len(bad_rows) > max_listed:
        print(f"  ... and {len(bad_rows) - max_listed} more rows", file=sys.stderr)
    X = X.copy()
    X[bad] = 0.0
    return X


def oof_baseline(
    X: np.ndarray,
    Y: np.ndarray,
    folds: Optional[np.ndarray] = None,
    *,
    n_folds: int = 5,
    seed: int = 0,
    alpha: float = 1.0,
) -> np.ndarray:
    """Out-of-fold ridge predictions for every row of X, one column per column of Y.

    Used as the reference a neighbour-residual feature is measured against: a neighbour's
    *fitted* prediction would make the residual a function of its own label twice over, so
    each row's prediction has to come from a model that never saw it. `folds` partitions
    the rows -- pass the split the caller already has, so the inner partition inherits
    whatever scaffold or cluster disjointness the outer one has; without it the rows are
    cut into `n_folds` seeded random parts.

    Rows whose target is missing still get a prediction (they are predicted, never fitted).
    Columns with fewer than two usable folds, and rows with non-finite features, come back
    NaN rather than quietly carrying a number nothing supports.
    """
    from sklearn.linear_model import Ridge

    X = np.asarray(X, dtype=np.float64)
    # Descriptor blocks mix units by orders of magnitude, which leaves an unscaled ridge
    # ill-conditioned and its penalty meaningless; z-scoring is fit on the whole pool, which
    # carries no labels and so leaks nothing across the inner split.
    X = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-9)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if folds is None:
        folds = np.arange(len(X)) % max(n_folds, 2)
        np.random.default_rng(seed).shuffle(folds)
    folds = np.asarray(folds)

    finite = np.isfinite(X).all(axis=1)
    out = np.full(Y.shape, np.nan)
    parts = np.unique(folds)
    if len(parts) < 2:
        return out
    for part in parts:
        held, rest = (folds == part) & finite, (folds != part) & finite
        for column in range(Y.shape[1]):
            fit = rest & np.isfinite(Y[:, column])
            if fit.sum() < 2 or not held.any():
                continue
            model = Ridge(alpha=alpha)
            model.fit(X[fit], Y[fit, column])
            out[held, column] = model.predict(X[held])
    return out


def label_supervision(
    pool,
    targets: Sequence[str],
    universe: Sequence[str],
    input_names: Sequence[str],
    cache_dir,
    folds: Optional[np.ndarray] = None,
):
    """Build the Supervision a label-based input needs for one fold.

    `pool` is the labelled candidate frame -- the training rows outside the fold being
    held out -- and `universe` every molecule the run will query, so an all-pairs matrix
    is cached once rather than once per fold. The baseline the neighbour residuals are
    measured against comes from the *non*-label inputs of the same set, fitted out of
    fold inside the pool; with no such inputs there is nothing to fit and the
    representation falls back to the pool mean.
    """
    from selenocysteine.data_tools.inputs import featurize, is_supervised_input
    from selenocysteine.representations.base import Supervision

    plain = [n for n in input_names if not is_supervised_input(n)]
    baseline = None
    if plain:
        features = zero_nonfinite_features(featurize(pool, plain, cache_dir), "nn_features baseline")
        labels = np.column_stack([pool[t].to_numpy() for t in targets]).astype(np.float64)
        baseline = oof_baseline(features, labels, folds)
    return Supervision(
        pool=pool, targets=tuple(targets), universe=tuple(universe), baseline=baseline,
    )
