"""Does a neighbour's label say anything about this molecule, and in which space?

The read-across section of `se data explore`: the model-free diagnostic to run *before*
spending anything on `--input nn_features`. For every labelled molecule it takes the label
of its nearest labelled neighbour among the other folds and rank-correlates the transferred
label with the truth, one similarity space at a time. A space that cannot beat zero here has
no read-across signal to give a model, whatever is built on top of it.

    data explore train
    data explore train --spaces rdkit morgan maccs chemeleon --nfolds 5 --cv-split scaffold

It needs labels, so `se data explore` runs it only on a table that has some: a blinded set has
nothing to transfer, and the section is skipped with a note saying so.

Three numbers per target and space:

  rho          Spearman of the 1-NN transferred label against the truth. The headline.
  coherence    mean |label difference| over the k nearest neighbours, divided by the same
               over all pairs. 1.0 means a structural neighbour is no more informative
               than a random molecule; well under 1.0 means there is local signal.
  rho>=t       the same Spearman restricted to rows whose nearest neighbour is at least
               `--stratum` similar in ECFP4/Tanimoto. Read-across methods on some datasets
               get *worse* as neighbours get closer, which pooling hides, so this column
               is the one to look at when the blind set is an analogue expansion.

Retrieval, blanking and the identity key are the shipped `nn_features` code, not a
reimplementation of it, so the tables describe what that input would actually see.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
from rich import box
from rich.console import Console
from rich.table import Table
from scipy import stats

from selenocysteine.data_tools.load import cv_folds
from selenocysteine.representations.nn_features import NNOptions, _blank_twins, identity_keys, similarity_matrix

console = Console()

_DEFAULT_SPACES = ["rdkit", "morgan", "maccs", "avalon"]  # mirrored by data_cli.DEFAULT_SPACES
_STRATUM_SPACE = "morgan"  # "analogue-rich" is a statement about shared substructure


def _max_similarity(matrix: np.ndarray, rows: np.ndarray, folds: np.ndarray, keys, options) -> np.ndarray:
    """Each row's best similarity to the candidates outside its own fold, after blanking."""
    best = np.full(len(folds), -np.inf)
    for fold in np.unique(folds):
        queries = np.flatnonzero(folds == fold)
        candidates = np.flatnonzero(folds != fold)
        if queries.size == 0 or candidates.size == 0:
            continue
        block = matrix[np.ix_(rows[queries], rows[candidates])].astype(np.float64)
        _blank_twins(block, rows[queries], rows[candidates], keys, options.near_identity)
        best[queries] = block.max(axis=1)
    return best


def transfer_scores(
    frame: pl.DataFrame,
    targets: list[str],
    folds: np.ndarray,
    options: NNOptions,
    cache_dir: Path,
    k: int,
    stratum: float,
    near: np.ndarray,
) -> list[dict]:
    """One row per target: the 1-NN transferred-label Spearman, coherence, and the near stratum."""
    smiles = frame["SMILES"].to_list()
    universe = sorted(set(smiles))
    position = {s: i for i, s in enumerate(universe)}
    rows = np.array([position[s] for s in smiles])
    matrix, usable = similarity_matrix(universe, options, cache_dir)
    keys = identity_keys(universe, options.identity)

    out = []
    for target in targets:
        y = frame[target].to_numpy().astype(np.float64)
        observed = np.isfinite(y) & usable[rows]
        transferred = np.full(len(y), np.nan)
        coherence = []
        for fold in np.unique(folds):
            queries = np.flatnonzero(observed & (folds == fold))
            candidates = np.flatnonzero(observed & (folds != fold))
            if queries.size == 0 or candidates.size == 0:
                continue
            block = matrix[np.ix_(rows[queries], rows[candidates])].astype(np.float64)
            _blank_twins(block, rows[queries], rows[candidates], keys, options.near_identity)
            width = min(k, block.shape[1])
            top = np.argpartition(-block, width - 1, axis=1)[:, :width]
            gathered = np.take_along_axis(block, top, axis=1)
            top = np.take_along_axis(top, np.argsort(-gathered, axis=1, kind="stable"), axis=1)
            transferred[queries] = y[candidates[top[:, 0]]]
            coherence.append(np.abs(y[candidates[top]] - y[queries][:, None]).mean(axis=1))

        scored = np.isfinite(transferred) & observed
        pairs = np.abs(y[observed][:, None] - y[observed][None, :])
        overall = pairs[np.triu_indices(int(observed.sum()), k=1)].mean() if observed.sum() > 1 else np.nan
        local = np.concatenate(coherence).mean() if coherence else np.nan
        in_stratum = scored & (near >= stratum)
        out.append({
            "target": target,
            "n": int(scored.sum()),
            "rho": _spearman(y[scored], transferred[scored]),
            "coherence": local / overall if overall and np.isfinite(overall) and overall > 0 else np.nan,
            "n_near": int(in_stratum.sum()),
            "rho_near": _spearman(y[in_stratum], transferred[in_stratum]),
        })
    return out


def _spearman(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Spearman's rho, or NaN when there is too little to correlate."""
    if len(actual) < 20 or actual.std() == 0 or predicted.std() == 0:
        return float("nan")
    return float(stats.spearmanr(actual, predicted).statistic)


def _table(title: str, column: str, results: dict[str, list[dict]], shorthand) -> Table:
    table = Table(title=title, box=box.SIMPLE_HEAD, header_style="bold cyan", pad_edge=False)
    table.add_column("Space", style="bold")
    first = next(iter(results.values()))
    for row in first:
        table.add_column(shorthand(row["target"]), justify="right")
    table.add_column("mean", justify="right", style="bold")
    for space, rows in results.items():
        values = [r[column] for r in rows]
        mean = float(np.nanmean(values)) if not all(np.isnan(v) for v in values) else float("nan")
        table.add_row(space, *(f"{v:.4f}" if np.isfinite(v) else "n/a" for v in values), f"{mean:.4f}")
    return table


def read_across(
    frame: pl.DataFrame,
    targets: list[str],
    *,
    name: str = "dataset",
    smiles_column: str = "SMILES",
    spaces: list[str] | None = None,
    n_folds: int = 5,
    cv_split: str = "scaffold",
    seed: int = 42,
    k: int = 5,
    identity: str = "block",
    stratum: float = 0.5,
    cache_dir: Path | None = None,
    shorthand=None,
) -> bool:
    """Print the three read-across tables for `frame`, or say why there are none.

    Returns False and prints a note when the table carries no label to transfer -- a blinded
    set is the ordinary case -- so the caller can carry on without treating it as a failure.
    """
    shorthand = shorthand or (lambda target: target)
    if not targets:
        console.print(
            f"[dim]read-across:[/] {name} has no label column, so there is nothing to transfer -- skipped"
        )
        return False

    frame = frame.rename({smiles_column: "SMILES"}) if smiles_column != "SMILES" else frame
    labelled = [t for t in targets if frame[t].is_finite().sum() >= 20]
    if not labelled:
        console.print(
            f"[dim]read-across:[/] no target of {name} has 20 labelled molecules to correlate -- skipped"
        )
        return False

    try:
        folds = cv_folds(frame, n_folds=n_folds, split_type=cv_split, seed=seed)
    except ValueError as exc:
        console.print(f"[dim]read-across:[/] {exc} -- skipped")
        return False

    console.print(
        f"[dim]{name}:[/] {len(frame)} molecules, {cv_split} folds {np.bincount(folds).tolist()}, "
        f"targets {', '.join(shorthand(t) for t in labelled)}"
    )

    # The stratification scale is fixed to ECFP4/Tanimoto whatever is being retrieved in.
    smiles = frame["SMILES"].to_list()
    universe = sorted(set(smiles))
    rows = np.array([{s: i for i, s in enumerate(universe)}[s] for s in smiles])
    stratum_options = NNOptions(space=_STRATUM_SPACE, identity=identity)
    matrix, _ = similarity_matrix(universe, stratum_options, cache_dir)
    near = _max_similarity(matrix, rows, folds, identity_keys(universe, identity), stratum_options)
    del matrix
    console.print(
        f"[dim]ECFP4 nearest-neighbour similarity:[/] median {np.median(near):.3f}, "
        f"{int((near >= stratum).sum())}/{len(frame)} rows >= {stratum}"
    )

    results: dict[str, list[dict]] = {}
    for space in spaces or _DEFAULT_SPACES:
        options = NNOptions(space=space, identity=identity)
        try:
            results[space] = transfer_scores(frame, labelled, folds, options, cache_dir, k, stratum, near)
        except Exception as exc:  # one space that will not build must not lose the others
            print(f"[{space}] failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    if not results:
        console.print("[dim]read-across:[/] no similarity space could be built -- skipped")
        return False

    console.print(_table("1-NN transferred-label Spearman (higher = more read-across signal)",
                         "rho", results, shorthand))
    console.print(_table(f"Local label coherence at k={k} (1.0 = neighbours no better than random)",
                         "coherence", results, shorthand))
    console.print(_table(f"Spearman within the ECFP4 >= {stratum} stratum (where analogue expansions sit)",
                         "rho_near", results, shorthand))
    counts = ", ".join(f"{shorthand(r['target'])} {r['n']} ({r['n_near']} near)"
                       for r in next(iter(results.values())))
    console.print(f"[dim]scored rows:[/] {counts}")
    return True
