"""Reconstruction heads: a cached representation turned into auxiliary training targets.

A representation is normally an *input* (`se run --input mordred`, or chemprop's `--input`, which hands it
to `--descriptors-path`). Here it is the opposite: its columns become extra regression heads the model is
asked to predict from the graph alone.

The point is that a descriptor is computable for a molecule with no label. Rows carrying no measurement at
all — the blinded test split, a catalogue, anything named by `--unlabelled-datasets` — still produce
gradient through these heads, so the encoder sees that chemistry during training while the masked loss
keeps every scored head untouched. No label is involved, so nothing leaks: the targets are a deterministic
function of the SMILES.

Columns are z-scored, so a reconstruction residual is the same size as a pIC50 residual and the two are
comparable before `--reconstruct-weight` scales them down. They are also filtered and ranked: a
representation like Mordred offers ~1600 columns, most of them constant or non-finite on any given set,
and all of them together would drown the handful of real heads.
"""

import sys

import numpy as np
import polars as pl

from selenocysteine.data_tools.inputs import featurize

#: Head name for reconstruction column `index` of representation `name`, in the `{target}-{source}`
#: style the label heads use, so a head is always readable back to where it came from.
HEAD = "Rec{index:03d}-{name}"


def head_names(name: str, count: int) -> list[str]:
    """The head names reconstruction of `name` contributes, in column order."""
    return [HEAD.format(index=i, name=name) for i in range(count)]


def select_columns(matrix: np.ndarray, keep: int) -> np.ndarray:
    """Indices of the `keep` highest-variance columns that are finite and non-constant on every row.

    `keep <= 0` keeps every usable column. Indices come back in ascending order, so the chosen columns
    stay in the representation's own order rather than in variance order.
    """
    finite = np.isfinite(matrix).all(axis=0)
    spread = np.where(finite, matrix.std(axis=0), 0.0)
    usable = finite & (spread > 1e-9)
    if not usable.any():
        raise ValueError("no usable reconstruction columns: every column is constant or non-finite")
    chosen = np.flatnonzero(usable)
    if keep > 0 and len(chosen) > keep:
        chosen = chosen[np.argsort(spread[chosen])[::-1][:keep]]
    return np.sort(chosen)


def add_heads(
    table: pl.DataFrame,
    names: list[str],
    dims: int,
    smiles_column: str = "SMILES",
) -> tuple[pl.DataFrame, list[str]]:
    """Add each representation's reconstruction heads to `table`; return it and the head names.

    Features come from the shared per-molecule cache, so a molecule is featurized once across every run.
    """
    added: list[str] = []
    for name in names:
        matrix = np.asarray(featurize(table.select(smiles_column), [name]), dtype=np.float64)
        chosen = select_columns(matrix, dims)
        values = matrix[:, chosen]
        values = (values - values.mean(axis=0)) / values.std(axis=0)
        heads = head_names(name, len(chosen))
        table = table.with_columns([pl.Series(head, values[:, i]) for i, head in enumerate(heads)])
        added += heads
        print(
            f"  reconstruct {name}: {len(chosen)} of {matrix.shape[1]} columns kept as heads, z-scored",
            file=sys.stderr,
        )
    return table, added


def task_weights(target_columns: list[str], reconstruction: list[str], weight: float) -> list[str]:
    """One weight per target column: 1.0 for a label head, `weight` for a reconstruction head."""
    recon = set(reconstruction)
    return [str(weight) if column in recon else "1.0" for column in target_columns]
