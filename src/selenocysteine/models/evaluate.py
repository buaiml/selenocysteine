"""CLI for evaluating CYP challenge models on a train/validation split."""

import argparse
import csv
import io
import re
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import nnls
from scipy.spatial.distance import squareform
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import PredefinedSplit
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from tqdm import tqdm

from selenocysteine.data_tools import standardization
from selenocysteine.data_tools.datasets import challenge
from selenocysteine.data_tools.inputs import INPUT_REGISTRY, featurize, is_known_input, is_supervised_input
from selenocysteine.data_tools.load import cv_folds, load_data
from selenocysteine.models import REGISTRY, CYPModel, dimred
from selenocysteine.models.hyperparams import ModelSpec, parse_model_spec
from selenocysteine.models.TabPFN import WIDE_FEATURES as _TABPFN_WIDE
from selenocysteine.models.caruana import fit_caruana_weights
from selenocysteine.models.center_spread import center_spread, load_targets
from selenocysteine.models import nn_support
from selenocysteine.models.plots import PLOT_KINDS, show_terminal, write_files
from selenocysteine.models.recalibrate import apply_affine, recalibrate
from selenocysteine.models.run_log import changed_flags, clean_interrupt, print_split, run_log
from selenocysteine.models.utils import drop_nan_rows, label_supervision, zero_nonfinite_features
from selenocysteine.data_tools.paths import DATA_DIR, FEATURE_DIR

def _scored_targets() -> list[str]:
    """The challenge's scored target columns, from its dataset spec."""
    return list(challenge().targets)


def _short_targets() -> dict[str, str]:
    """{shorthand: full target column} for the challenge, e.g. {'CYP2D6': 'CYP2D6_pIC50_direct_inhibition'}."""
    spec = challenge()
    return {spec.shorthand(t): t for t in spec.targets}


def _label(target: str) -> str:
    """How a target column is written in a table: the challenge's shorthand for it."""
    return challenge().shorthand(target)


def _blind_file(parser: argparse.ArgumentParser) -> str:
    """The challenge's blinded prediction set, relative to the data directory."""
    from selenocysteine.data_tools.datasets import blind_spec

    spec = blind_spec()
    if spec is None:
        parser.error(
            f"dataset {challenge().name!r} declares no blind set, so there is nothing to predict; "
            "drop --predict-blind and the train-test plot"
        )
    return spec.primary

console = Console()

_PREDICTION_COLUMNS = ["smiles", "target", "model", "input", "split", "seed", "y_true", "y_pred"]


_BLIND_COLUMNS = ["molecule", "target", "model", "input", "split", "seed", "y_pred"]


def _blind_path(predictions_out: Path) -> Path:
    """Sibling file holding the blind-set predictions for a --predictions-out CSV."""
    return predictions_out.with_suffix(".blind.csv")


def _nn_molecules_path(report_out: Path) -> Path:
    """Sibling file holding the per-molecule support rows for a --nn-support-report CSV."""
    return report_out.with_name(f"{report_out.stem}_molecules{report_out.suffix}")


def _write_blind_predictions(path: Path, rows: list[dict[str, object]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=_BLIND_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        raise OSError(f"Cannot write blind predictions CSV to {path}: {exc}") from exc


def _unblinded_source(value: Path, data_dir: Path) -> Path:
    """Resolve --unblinded, which takes a dataset name or alias, a filename in the data directory, or a path.

    Raises FileNotFoundError naming what was tried if nothing resolves to an existing file.
    """
    from selenocysteine.data_tools.dataset_alias import load_aliases
    from selenocysteine.data_tools.datasets import registry

    tried: list[Path] = []
    name = str(value)
    if value.parent == Path("."):  # a bare word: a dataset name or alias before anything else
        datasets = registry()
        dataset = datasets.get(load_aliases().get(name, name))
        if dataset is not None:
            tried.append(data_dir / dataset.primary)
        tried.extend([data_dir / name, data_dir / f"{name}.csv"])
    else:
        tried.append(value)
    for path in tried:
        if path.exists():
            return path
    attempts = ", ".join(str(p) for p in dict.fromkeys(tried))
    raise FileNotFoundError(
        f"Cannot score the unblinded set: no file at {attempts} "
        "(fetch it with `se data fetch test_unblinded`, or pass a dataset name or path to --unblinded)"
    )


def _unblinded_labels(path: Path, blind_df: pl.DataFrame, targets: list[str]) -> dict[str, np.ndarray]:
    """Read the unblinded test labels and align them to the blind frame's row order.

    Returns one array per target, in the order of `blind_df`'s molecules, with NaN where a label is missing.
    Raises ValueError if the file is missing molecules or label columns.
    """
    frame = pl.read_csv(path, infer_schema_length=None)
    if "Molecule_Name" not in frame.columns:
        raise ValueError(f"{path} has no Molecule_Name column, so its labels cannot be matched to the test set")
    missing_columns = [t for t in targets if t not in frame.columns]
    if missing_columns:
        raise ValueError(f"{path} has no column(s) {', '.join(missing_columns)}")
    aligned = blind_df.select("Molecule_Name").join(
        frame.select(["Molecule_Name", *targets]), on="Molecule_Name", how="left",
    )
    unknown = aligned.filter(pl.all_horizontal(pl.col(t).is_null() for t in targets)).height
    if unknown == blind_df.height:
        raise ValueError(f"{path} shares no molecule with the test set being predicted")
    return {t: aligned[t].cast(pl.Float64).to_numpy() for t in targets}


def _write_predictions(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a new CSV, rejecting ambiguous join keys before creating the file."""
    seen = set()
    for row in rows:
        key = tuple(row[column] for column in _PREDICTION_COLUMNS[:6])
        if key in seen:
            raise ValueError(
                f"Cannot export predictions: duplicate SMILES {row['smiles']!r} within "
                f"target={row['target']}, model={row['model']}, input={row['input']}, "
                f"split={row['split']}, seed={row['seed']}; downstream SMILES joins would be ambiguous. "
                "No rows were deduplicated or written."
            )
        seen.add(key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=_PREDICTION_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        raise OSError(f"Cannot write predictions CSV to {path}: {exc}") from exc


_AFFINE_COLUMNS = ["target", "model", "input", "split", "seed", "n_oof", "slope", "intercept"]

# One row per molecule per fitted model: role says whether that model was fitted on the molecule ("fit")
# or held out of it ("holdout"). The holdout rows are what a post-hoc affine recalibration is fitted on.
_MEMBER_COLUMNS = ["smiles", "target", "model", "input", "seed", "fold", "role", "y_true", "y_pred"]


def _write_members(path: Path, rows: list[dict[str, object]]) -> None:
    """Write every fitted model's predictions on its own fit and held-out rows to a new CSV."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=_MEMBER_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        raise OSError(f"Cannot write member predictions CSV to {path}: {exc}") from exc


def _write_affine(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the fitted affine maps to a new CSV, refusing to overwrite."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=_AFFINE_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        raise OSError(f"Cannot write affine recalibration CSV to {path}: {exc}") from exc


def _write_folds(path: Path, train_df: pl.DataFrame, folds: np.ndarray) -> None:
    """Write each training molecule's fold to a new CSV, refusing to overwrite."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", newline="", encoding="utf-8") as stream:
            train_df.select([c for c in ("Molecule_Name", "SMILES") if c in train_df.columns]).with_columns(
                pl.Series("fold", folds.tolist())
            ).write_csv(stream)
    except OSError as exc:
        raise OSError(f"Cannot write folds CSV to {path}: {exc}") from exc


# An output flag given with no value writes the run folder's default name for that output.
IN_RUN_DIR = Path("@run")
# Output paths say where a run's files went, not what the experiment was, so they stay out of the folder name.
_UNNAMED_FLAGS = frozenset({
    "predictions_out", "folds_out", "output_md", "plots_dir", "affine_out", "member_predictions_out",
    "cache_dir", "data_dir", "nn_support_report", "nn_support_cache_dir",
})


def _recentred(out: dict, mean: float, std: float, y_len: int, folds: np.ndarray | None) -> dict:
    """One prediction set mapped onto `mean` and `std`: validation and blind rows on their own spread,
    the cross-validation folds together on the pooled out-of-fold spread."""
    holdout = out["holdout"]
    if holdout and folds is not None:
        pooled = _oof_pooled(holdout, folds, y_len)
        holdout = {k: center_spread(pred, mean, std, source=pooled) for k, pred in holdout.items()}
    return {
        "val": center_spread(out["val"], mean, std),
        "blind": None if out["blind"] is None else center_spread(out["blind"], mean, std),
        "holdout": holdout,
    }


#: One row per shrunk prediction set, written by --nn-support-out.
_NN_COLUMNS = [
    "target", "model", "input", "split", "seed", "statistic", "mode", "shape", "prior",
    "n_oof", "mean_alpha", "flagged_fraction", "oof_before", "oof_after", "oof_after_shuffled",
    "oof_after_random",
]


#: Suffix pairs a scored dataset may name a label's confidence bounds with, tried in order. Challenges
#: spell them differently (`_conf_low`/`_conf_high`, `_ci_lower`/`_ci_upper`), and the spec does not
#: declare them, so they are discovered from the columns rather than assumed.
_INTERVAL_SUFFIXES = (("_conf_low", "_conf_high"), ("_ci_lower", "_ci_upper"), ("_lower", "_upper"))


def _interval_widths(df: pl.DataFrame, target: str, mask: np.ndarray) -> np.ndarray | None:
    """Each kept row's label confidence-interval width, or None when the dataset carries no bounds.

    A wide interval is a label the neighbourhood should be trusted less for, which is what
    `--nn-interval-attenuation` damps on. Missing bounds become zero, which attenuates nothing.
    """
    for low, high in _INTERVAL_SUFFIXES:
        if f"{target}{low}" in df.columns and f"{target}{high}" in df.columns:
            span = (df[f"{target}{high}"].to_numpy() - df[f"{target}{low}"].to_numpy())[mask]
            return np.nan_to_num(np.asarray(span, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    return None


def _nn_context(args: argparse.Namespace, space, train_df: pl.DataFrame, val_df: pl.DataFrame) -> dict:
    """The neighbour artifact for this run's molecule set, built once before any model is fitted.

    Covers the training split, the held-out validation slice and the blind set in one cache, keyed on
    the molecule set and the fingerprint parameters, so every fold of every model afterwards reads the
    same lists. The blind set is included whether or not this run predicts it, so that turning
    `--predict-blind` on and off does not change the key and rebuild the artifact.
    """
    from selenocysteine.data_tools.datasets import blind_spec

    train_smiles = standardization.standardize_many(train_df["SMILES"].to_list())
    val_smiles = standardization.standardize_many(val_df["SMILES"].to_list())
    blind_smiles: list[str] = []
    spec = blind_spec()
    blind_path = None if spec is None else args.data_dir / spec.primary
    if blind_path is not None and blind_path.is_file():
        blind_smiles = standardization.standardize_many(
            pl.read_csv(blind_path, infer_schema_length=None)["SMILES"].to_list()
        )
    else:
        print(
            f"No blind set at {blind_path}: the neighbour cache covers train and validation only",
            file=sys.stderr,
        )
    molecules = list(dict.fromkeys(train_smiles + val_smiles + blind_smiles))
    index = {s: i for i, s in enumerate(molecules)}
    train_nodes = np.array([index[s] for s in train_smiles])
    val_nodes = np.array([index[s] for s in val_smiles])
    blind_nodes = np.array([index[s] for s in blind_smiles])
    # Candidates are every molecule the training table holds: the split a run trains on is a subset of
    # it, and which subset is a per-fold mask over the cached lists rather than another neighbour search.
    pool_rows = sorted(set(train_nodes.tolist()) | set(val_nodes.tolist()))
    cache, built = nn_support.load_or_build(
        molecules, pool_rows, space=space, identity=args.nn_identity, top_n=args.nn_support_top_n,
        cache_dir=args.nn_support_cache_dir, rebuild=args.nn_support_rebuild,
    )
    excluded = cache.exclusions
    print(
        f"[nn-support] {args.nn_similarity} over {len(molecules)} molecules against a {len(cache.pool_rows)}-molecule "
        f"pool, top-{cache.top_n} lists {'built' if built else 'read'} ({args.nn_support_cache_dir}/{cache.key}.npz); "
        f"excluded {excluded.get('self', 0)} self, {excluded.get('twin', 0)} identity twins and "
        f"{excluded.get('near_identity', 0)} near-identities at >= {cache.near_identity}",
        file=sys.stderr,
    )
    # Node id -> how the dataset names that molecule, so a report can quote a nearest neighbour by
    # identifier rather than by row number. The scored spec says which columns those are.
    spec = challenge()
    names: dict[int, str] = {}
    smiles: dict[int, str] = {}
    for frame, nodes in ((train_df, train_nodes), (val_df, val_nodes)):
        identifiers = frame[spec.id_column].to_list() if spec.id_column in frame.columns else [""] * len(frame)
        for node, name, raw in zip(nodes.tolist(), identifiers, frame[spec.smiles_column].to_list()):
            names.setdefault(int(node), str(name))
            smiles.setdefault(int(node), str(raw))
    if blind_path is not None and blind_path.is_file():
        blind_frame = pl.read_csv(blind_path, infer_schema_length=None)
        identifiers = (
            blind_frame[spec.id_column].to_list() if spec.id_column in blind_frame.columns
            else [""] * len(blind_frame)
        )
        for node, name, raw in zip(blind_nodes.tolist(), identifiers, blind_frame[spec.smiles_column].to_list()):
            names.setdefault(int(node), str(name))
            smiles.setdefault(int(node), str(raw))
    return {
        "cache": cache,
        "position": {int(row): place for place, row in enumerate(cache.pool_rows.tolist())},
        "train_nodes": train_nodes, "val_nodes": val_nodes, "blind_nodes": blind_nodes,
        "names": names, "smiles": smiles,
    }


def _nn_pool(context: dict, nodes: np.ndarray, values: np.ndarray | None = None) -> np.ndarray:
    """A mask over pool positions for `nodes`, or those positions' `values` when given."""
    size = len(context["cache"].pool_rows)
    if values is None:
        mask = np.zeros(size, dtype=bool)
        for node in nodes.tolist():
            mask[context["position"][int(node)]] = True
        return mask
    filled = np.zeros(size, dtype=float)
    for node, value in zip(nodes.tolist(), values.tolist()):
        filled[context["position"][int(node)]] = value
    return filled


def _nn_target(args: argparse.Namespace, context: dict, data: dict, intervals: np.ndarray | None) -> dict:
    """Everything one target's shrinkage needs, derived from the cached lists by masking alone.

    Builds each fold's pool (the rows that fold's models actually fitted on), the fold-honest support
    of every training row, and the validation and blind support on the same scale.
    """
    folds = data["fold_ids"]
    nodes = context["train_nodes"][data["train_mask"]]
    labels = data["y_train"]
    keys = np.unique(folds).tolist()
    prepared = {
        "folds": folds,
        "nodes": nodes,
        "val_nodes": context["val_nodes"][data["val_mask"]],
        "blind_nodes": context["blind_nodes"],
        # One pool per fold: the rows that fold's models were actually fitted on.
        "pools": {k: _nn_pool(context, nodes[folds != k]) for k in keys},
        "labels": {k: _nn_pool(context, nodes[folds != k], labels[folds != k]) for k in keys},
        "widths": None if intervals is None else {
            k: _nn_pool(context, nodes[folds != k], intervals[folds != k]) for k in keys
        },
        # The whole training split, which is what a model predicting validation or blind rows saw.
        "full_pool": _nn_pool(context, nodes),
        "full_labels": _nn_pool(context, nodes, labels),
        "full_widths": None if intervals is None else _nn_pool(context, nodes, intervals),
        "common": {
            "k": args.nn_support_k, "statistic": args.nn_support_statistic,
            "threshold": args.nn_support_threshold,
        },
    }
    shallow = sum(
        nn_support.shallow_rows(context["cache"], nodes[folds == k], prepared["pools"][k], args.nn_support_k)
        for k in keys
    )
    if shallow:
        print(
            f"[nn-support] {shallow} training rows have fewer than {args.nn_support_k} usable neighbours in their "
            f"cached top-{context['cache'].top_n} list; raise --nn-support-top-n or their support is padded with zeros",
            file=sys.stderr,
        )
    return prepared


def _nn_values(
    args: argparse.Namespace, context: dict, prepared: dict, split: str, predictions: np.ndarray | None = None,
    statistic: dict | None = None,
) -> np.ndarray:
    """The support values for one split, on the scale the fitted curve expects.

    A training row is measured against its own fold's pool, which is the only honest pool for it. A
    validation or blind row is predicted by models that between them saw the whole split, so measuring
    it against everything reads systematically higher than the out-of-fold values the curve was fitted
    on; `--nn-pool-matching matched` averages it over the same per-fold pools instead, and `full`
    keeps the larger, more optimistic number.

    `statistic` overrides what is measured, for the report's raw neighbour counts alongside the
    statistic the run actually shrinks on.
    """
    cache, pools = context["cache"], prepared["pools"]
    common = statistic if statistic is not None else prepared["common"]
    if split == "oof":
        folds, nodes = prepared["folds"], prepared["nodes"]
        out = np.zeros(len(nodes), dtype=float)
        for k, pool in pools.items():
            rows = folds == k
            out[rows] = nn_support.support(
                cache, nodes[rows], pool, pool_labels=prepared["labels"][k],
                predictions=None if predictions is None else predictions[rows], **common,
            )
        return out
    nodes = prepared["val_nodes"] if split == "val" else prepared["blind_nodes"]
    if args.nn_pool_matching == "full":
        return nn_support.support(
            cache, nodes, prepared["full_pool"], pool_labels=prepared["full_labels"],
            predictions=predictions, **common,
        )
    return np.mean(np.stack([
        nn_support.support(
            cache, nodes, pool, pool_labels=prepared["labels"][k], predictions=predictions, **common,
        )
        for k, pool in pools.items()
    ]), axis=0)


def _nn_molecule_rows(
    context: dict, prepared: dict, target: str, name: str, input_label: str,
    curve, stats: dict, supports: dict[str, np.ndarray | None], shrunk: dict, data: dict,
) -> list[dict[str, object]]:
    """One row per scored molecule: what its support was, whether that flagged it, and what was done.

    Every scored molecule is emitted, not only the flagged ones, with a boolean `flagged` column. The
    file is then also the support distribution in raw form — the summary's quantiles are recoverable
    from it, and the unflagged rows are what make a flagged one interpretable by comparison. It costs
    one row per molecule per (target, model, input), which is the same order as `--predictions-out`.

    The nearest neighbour quoted is the nearest one that was actually *available*: a training row sees
    its own fold's pool, a validation or blind row sees the whole training split, which is what the
    models predicting them were fitted on.
    """
    cache, names = context["cache"], context["names"]
    rows: list[dict[str, object]] = []
    y_train, folds = data["y_train"], data["fold_ids"]
    sources = {
        "train": (prepared["nodes"], y_train, stats["raw"]["train"], _shrunk_pooled(shrunk, folds, len(y_train))),
        "validation": (prepared["val_nodes"], data["y_val"], stats["raw"]["validation"], shrunk["val"]),
        "test": (prepared["blind_nodes"], None, stats["raw"]["test"], shrunk["blind"]),
    }
    for split, (nodes, truth, raw, adjusted) in sources.items():
        values = supports.get(split)
        if values is None or raw is None or adjusted is None or not len(nodes):
            continue
        if split == "train":
            similarity = np.zeros(len(nodes))
            neighbour = np.full(len(nodes), -1, dtype=np.int64)
            for fold, pool in prepared["pools"].items():
                rows_in = folds == fold
                similarity[rows_in], neighbour[rows_in] = nn_support.nearest(cache, nodes[rows_in], pool)
        else:
            similarity, neighbour = nn_support.nearest(cache, nodes, prepared["full_pool"])
        alpha = stats["alpha"][split]
        flagged = alpha <= curve.floor + 1e-9
        for index, node in enumerate(nodes.tolist()):
            rows.append({
                "molecule": names.get(int(node), ""), "smiles": context["smiles"].get(int(node), ""),
                "target": target, "split": split, "model": name, "input": input_label,
                "support": float(values[index]), "cutoff": curve.cutoff if curve.mode == "threshold" else "",
                "flagged": bool(flagged[index]), "alpha": float(alpha[index]),
                "nn_similarity": float(similarity[index]),
                "nn_id": names.get(int(neighbour[index]), "") if neighbour[index] >= 0 else "",
                "y_true": "" if truth is None else float(truth[index]),
                "prediction_raw": float(raw[index]), "prediction_shrunk": float(adjusted[index]),
            })
    return rows


def _shrunk_pooled(shrunk: dict, folds: np.ndarray, n: int) -> np.ndarray:
    """The shrunk out-of-fold predictions laid out in training-row order."""
    return _oof_pooled(shrunk["holdout"], folds, n)


def _nn_attenuation(args: argparse.Namespace, context: dict, prepared: dict, split: str) -> np.ndarray | None:
    """The interval-width damping factor for one split, or None when `--nn-interval-attenuation` is off."""
    scale = args.nn_interval_attenuation
    if scale is None or prepared["widths"] is None:
        return None
    cache, k, pools = context["cache"], args.nn_support_k, prepared["pools"]
    if split == "oof":
        folds, nodes = prepared["folds"], prepared["nodes"]
        out = np.ones(len(nodes), dtype=float)
        for fold, pool in pools.items():
            rows = folds == fold
            out[rows] = nn_support.interval_attenuation(
                cache, nodes[rows], pool, prepared["widths"][fold], scale, k,
            )
        return out
    nodes = prepared["val_nodes"] if split == "val" else prepared["blind_nodes"]
    if args.nn_pool_matching == "full":
        return nn_support.interval_attenuation(cache, nodes, prepared["full_pool"], prepared["full_widths"], scale, k)
    return np.mean(np.stack([
        nn_support.interval_attenuation(cache, nodes, pool, prepared["widths"][fold], scale, k)
        for fold, pool in pools.items()
    ]), axis=0)


def _resolve_out(value: Path | None, run_dir: Path, name: str) -> Path | None:
    """Where an output flag writes: the path it was given, or `name` inside the run folder when given bare."""
    if value is None:
        return None
    return run_dir / name if value == IN_RUN_DIR else value


_MIN_LABEL_WIDTH = 4
_METRICS = ["RMSE", "MAE", "R2", "ST-RAE", "Spearman", "Kendall"]
# Direction each metric improves in: True = lower is better.
_HEADERS = {"RMSE": "RMSE", "MAE": "MAE", "R2": "R2", "ST-RAE": "ST-RAE", "Spearman": "ρ", "Kendall": "τ"}
_LOWER_IS_BETTER = {"RMSE": True, "MAE": True, "R2": False, "ST-RAE": True, "Spearman": False, "Kendall": False}


def _compute_metrics(actual: pl.Series, predicted: pl.Series) -> dict[str, float]:
    """Compute RMSE, MAE, R2, ST-RAE, Spearman's rho and Kendall's tau from actual and predicted Series.

    ST-RAE is the relative absolute error of one target: total absolute error over
    the total absolute error of always predicting the validation mean (<1 beats the mean).
    Rank correlations are NaN when either side is constant.
    """
    a = np.array([float(v) for v in actual])
    p = np.array([float(v) for v in predicted])
    n = len(a)
    ss_res = float(((a - p) ** 2).sum())
    ss_tot = float(((a - a.mean()) ** 2).sum())
    abs_err = float(np.abs(a - p).sum())
    abs_dev = float(np.abs(a - a.mean()).sum())
    constant = a.std() == 0 or p.std() == 0
    return {
        "RMSE": (ss_res / n) ** 0.5,
        "MAE": abs_err / n,
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0,
        "ST-RAE": abs_err / abs_dev if abs_dev > 0.0 else float("nan"),
        "Spearman": float("nan") if constant else float(stats.spearmanr(a, p).statistic),
        "Kendall": float("nan") if constant else float(stats.kendalltau(a, p).statistic),
    }


def _evaluate_model(
    model: CYPModel,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    return_predictions: bool = False,
) -> dict[str, float] | tuple[dict[str, float], np.ndarray]:
    """Fit and predict once; optionally return the predictions used for metrics."""
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    preds = pl.Series("prediction", predictions.tolist())
    metrics = _compute_metrics(pl.Series("actual", y_val.tolist()), preds)
    return (metrics, predictions) if return_predictions else metrics


_ENSEMBLE_METHODS = {"average": np.mean, "min": np.min, "max": np.max}


# Learned per-target weights over the models' out-of-fold predictions (nnls, ridgecv, elasticnetcv as in stack.py; caruana via caruana.py).
_STACKERS = ["nnls", "caruana", "ridgecv", "elasticnetcv"]


def _combine(predictions: list[np.ndarray], method: str) -> np.ndarray:
    """Reduce a list of equal-length prediction vectors to one with the ensemble method."""
    return _ENSEMBLE_METHODS[method](np.stack(predictions), axis=0)


def _effective_seeds(cls: ModelSpec, seeds: list[int | None]) -> list[int | None]:
    """Seeds to train with: models without a `random_state` argument are fit once."""
    return seeds if cls.accepts("random_state") else [None]


def _fold_views(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_blind: np.ndarray | None,
    folds: np.ndarray | None,
    reduce: Callable[[np.ndarray, np.ndarray], dimred.Reducer] | None = None,
    label_features: dict[int | None, dict[str, np.ndarray | None]] | None = None,
) -> list[dict]:
    """The matrices each fold's models fit on and predict, one dict per fold (one without folds).

    `reduce`, for supervised --dimred, is fit on each fold's training rows and labels only and then
    applied to every matrix that fold's models see, so a held-out fold's labels never shape its features.

    `label_features` carries a supervised input's columns, which are rebuilt per fold from a candidate
    pool that excludes that fold, so they cannot be computed once outside this loop like everything
    else. Each fold's entry holds "train"/"val"/"blind" blocks aligned with X_train/X_val/X_blind, and
    is appended after any reduction: these columns are few and already meaningful, so reducing them
    alongside the base features would only dilute them.
    """
    views = []
    for k in ([None] if folds is None else np.unique(folds).tolist()):
        fit_rows = np.ones(len(y_train), dtype=bool) if k is None else folds != k
        view = {
            "k": k, "fit_rows": fit_rows, "y_fit": y_train[fit_rows], "X_fit": X_train[fit_rows],
            "X_val": X_val, "X_blind": X_blind, "X_holdout": None if k is None else X_train[folds == k],
        }
        if reduce is not None:
            reducer = reduce(view["X_fit"], view["y_fit"])
            for key in ("X_fit", "X_val", "X_blind", "X_holdout"):
                if view[key] is not None:
                    view[key] = reducer.transform(view[key])
        if label_features is not None:
            block = label_features[k]
            holdout_rows = None if k is None else folds == k
            appended = {
                "X_fit": block["train"][fit_rows], "X_val": block["val"], "X_blind": block["blind"],
                "X_holdout": None if holdout_rows is None else block["train"][holdout_rows],
            }
            for key, columns in appended.items():
                if view[key] is not None and columns is not None:
                    view[key] = np.hstack([view[key], columns])
        views.append(view)
    return views


def _label_feature_blocks(
    input_names: list[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    blind_df: pl.DataFrame | None,
    folds: np.ndarray | None,
    cache_dir: Path,
    base_label: str,
    baseline_inputs: list[str],
) -> dict[int | None, dict[str, np.ndarray | None]]:
    """One block of label-based features per fold: train, validation and blind rows.

    Fold k's candidate pool is the training rows outside fold k, so a row's own fold never
    lends it a label; without --nfolds the pool is the whole train split and only the query
    itself (and its structural twins) is withheld. The residuals those features are built
    from are measured against a baseline fitted out of fold *within* the pool, using
    `baseline_inputs` (this input set's non-label members), so a neighbour's residual is
    never its own fitted value. Every block carries all of the challenge's scored targets,
    not just the ones being evaluated, so a model for one scored target can still read what a
    neighbour did on another. The validation and blind rows are never candidates for anyone.
    """
    targets = tuple(_scored_targets())
    universe = train_df["SMILES"].to_list() + val_df["SMILES"].to_list()
    if blind_df is not None:
        universe += blind_df["SMILES"].to_list()
    blocks: dict[int | None, dict[str, np.ndarray | None]] = {}
    for k in ([None] if folds is None else np.unique(folds).tolist()):
        keep = None if folds is None else folds != k
        pool = train_df if keep is None else train_df.filter(pl.Series("fold", keep))
        supervision = label_supervision(
            pool, targets, universe, baseline_inputs, cache_dir,
            folds=None if keep is None else folds[keep],
        )
        tag = base_label if k is None else f"{base_label} fold {k}"
        block: dict[str, np.ndarray | None] = {}
        for role, df in (("train", train_df), ("val", val_df), ("blind", blind_df)):
            block[role] = None if df is None else zero_nonfinite_features(
                featurize(df, input_names, cache_dir, supervision=supervision),
                f"{role}/{tag}", df["SMILES"].to_list(),
            )
        blocks[k] = block
    return blocks


def _fit_members(
    cls: ModelSpec,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_blind: np.ndarray | None,
    folds: np.ndarray | None,
    seeds: list[int | None],
    progress: tqdm | None = None,
    views: list[dict] | None = None,
    collect: Callable[[int | None, dict, np.ndarray, np.ndarray | None], None] | None = None,
) -> dict:
    """Fit one model per (seed, fold) and collect what each predicts.

    Without folds each seed is fit on all training rows. With folds each model is fit on the
    other folds and also predicts its own held-out fold. A seed of None keeps the model's
    default; models without a `random_state` argument are fit once, since seeds can't differ.
    `progress` ticks once per fitted model. `views` (from _fold_views) replaces the matrices
    derived from X_train/X_val/X_blind/folds, e.g. to fit on per-fold reduced features.

    `collect(seed, view, fit_predictions, holdout_predictions)` is called once per fitted model with what it
    predicts on the rows it was fitted on and on the fold it was held out of. Predicting on the fit rows is
    extra inference, so it only happens when a collector asks for it.
    """
    seeds = _effective_seeds(cls, seeds)
    views = views if views is not None else _fold_views(X_train, y_train, X_val, X_blind, folds)
    members: dict = {"val": [], "blind": [], "holdout": {}}
    for view in views:
        for seed in seeds:
            model = cls() if seed is None else cls(random_state=seed)
            model.fit(view["X_fit"], view["y_fit"])
            members["val"].append(model.predict(view["X_val"]))
            if view["X_blind"] is not None:
                members["blind"].append(model.predict(view["X_blind"]))
            holdout = None
            if view["k"] is not None:
                holdout = model.predict(view["X_holdout"])
                members["holdout"].setdefault(view["k"], []).append(holdout)
            if collect is not None:
                collect(seed, view, model.predict(view["X_fit"]), holdout)
            if progress is not None:
                progress.update()
    return members


def _collapse(members: list[dict], method: str) -> dict:
    """Combine member predictions (over seeds and folds, or over models) into one prediction set."""
    return {
        "val": _combine([m for g in members for m in g["val"]], method),
        "blind": _combine([m for g in members for m in g["blind"]], method) if members[0]["blind"] else None,
        "holdout": {k: _combine([m for g in members for m in g["holdout"][k]], method) for k in members[0]["holdout"]},
    }


def _fit_stacker(
    method: str, X: np.ndarray, y: np.ndarray, folds: np.ndarray,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Fit stacking weights on out-of-fold predictions X (rows x models); return weights, intercept and chosen hyperparameters.

    Ridge and elastic-net pick their regularisation on the same folds the base models were held out on.
    NNLS has no intercept and its weights are not constrained to sum to one.
    Caruana selection has no intercept; its weights are nonnegative and sum to one.
    """
    if method == "nnls":
        return nnls(X, y)[0], 0.0, {}
    if method == "caruana":
        return fit_caruana_weights(X, y)[0], 0.0, {}
    cv = PredefinedSplit(test_fold=folds)
    if method == "ridgecv":
        model = RidgeCV(alphas=[0.1, 1.0, 10.0], cv=cv, scoring="neg_mean_squared_error").fit(X, y)
        return model.coef_, float(model.intercept_), {"alpha": float(model.alpha_)}
    model = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=cv).fit(X, y)
    return model.coef_, float(model.intercept_), {"alpha": float(model.alpha_), "l1_ratio": float(model.l1_ratio_)}


def _stack(members: list[dict], y: np.ndarray, folds: np.ndarray, method: str) -> tuple[dict, np.ndarray, float, dict]:
    """Stack collapsed models: fit on all out-of-fold predictions and apply to val and blind rows.

    The stack's own held-out predictions are leave-one-fold-out (refit without fold k, predict fold k),
    so its cross-validation metrics are not scored on rows its weights were fitted on.
    """
    X = np.empty((len(y), len(members)))
    for k in members[0]["holdout"]:
        X[folds == k] = np.column_stack([m["holdout"][k] for m in members])
    weights, intercept, params = _fit_stacker(method, X, y, folds)

    def apply(columns: list[np.ndarray]) -> np.ndarray:
        return np.column_stack(columns) @ weights + intercept

    holdout = {}
    for k in members[0]["holdout"]:
        rest = folds != k
        w, b, _ = _fit_stacker(method, X[rest], y[rest], folds[rest])
        holdout[k] = X[folds == k] @ w + b
    out = {
        "val": apply([m["val"] for m in members]),
        "blind": apply([m["blind"] for m in members]) if members[0]["blind"] is not None else None,
        "holdout": holdout,
    }
    return out, weights, intercept, params


def _correlation_clusters(columns: np.ndarray) -> np.ndarray:
    """Complete-linkage cluster label per model column, joining models whose Pearson r exceeds _DEDUP_CORR."""
    with np.errstate(invalid="ignore"):
        correlations = np.nan_to_num(np.corrcoef(columns, rowvar=False), nan=0.0)
    distances = np.clip(1.0 - correlations, 0.0, 2.0)
    distances = (distances + distances.T) / 2
    np.fill_diagonal(distances, 0.0)
    tree = linkage(squareform(distances, checks=False), method="complete")
    return fcluster(tree, t=np.nextafter(1.0 - _DEDUP_CORR, -np.inf), criterion="distance")


def _as_member(c: dict) -> dict:
    """Wrap one collapsed prediction set as a single-member group for _collapse."""
    return {"val": [c["val"]], "blind": [] if c["blind"] is None else [c["blind"]],
            "holdout": {k: [v] for k, v in c["holdout"].items()}}


def _ensemble(
    members: list[tuple[str, dict]], y: np.ndarray, y_val: np.ndarray, folds: np.ndarray | None,
    method: str, filters: list[str], dedup: bool, label: str,
) -> tuple[dict, tuple[list[str], np.ndarray, float, dict[str, float]] | None, list[dict]]:
    """Combine collapsed (name, predictions) members into one ensemble.

    Members are first filtered (out-of-fold R² >= _CV_FILTER_R2 and/or validation/out-of-fold RAE ratio
    <= _CV_FILTER_RAE; if none pass, all are kept), then clusters of near-identical models (Pearson r on
    validation predictions > _DEDUP_CORR) are replaced by their mean. Returns the ensemble's predictions,
    for stackers (member names, weights, intercept, hyperparameters), and one log row per input member.
    """
    log = []
    kept = members
    if folds is not None and (filters or dedup):
        rows = []
        for name, c in members:
            pooled = _oof_pooled(c["holdout"], folds, len(y))
            oof_rae = _rae(y, pooled)
            val_rae = _rae(y_val, c["val"])
            rows.append({
                "model": name,
                "r2": _compute_metrics(pl.Series("actual", y.tolist()), pl.Series("prediction", pooled.tolist()))["R2"],
                "rae_ratio": val_rae / oof_rae if oof_rae > 0 else float("nan"),
            })
        for row in rows:
            row["failed"] = [
                f for f, bad in (
                    ("r2", row["r2"] < _CV_FILTER_R2),
                    ("RAE", row["rae_ratio"] > _CV_FILTER_RAE),  # undefined ratios (NaN) can't fail
                ) if f in filters and bad
            ]
        survivors = [m for m, row in zip(members, rows) if not row["failed"]]
        fallback = not survivors
        kept = members if fallback else survivors
        if fallback and filters:
            print(
                f"cv-filter {'+'.join(filters)}: no model passes for {label}; keeping all {len(members)} in the ensemble",
                file=sys.stderr,
            )
        for row in rows:
            row["status"] = "kept" if not row["failed"] or fallback else "dropped: " + " + ".join(row["failed"])
            row["cluster"] = None
        log = rows
        if filters:
            print(
                f"cv-filter {'+'.join(filters)}: {label}: kept {len(kept)}/{len(members)} models"
                + "".join(
                    f"; dropped {row['model']} (R²={row['r2']:.3f}, RAE ratio={row['rae_ratio']:.2f}: {' + '.join(row['failed'])})"
                    for row in rows if row["failed"] and not fallback
                ),
                file=sys.stderr,
            )
        if dedup and len(kept) > 1:
            labels = _correlation_clusters(np.column_stack([c["val"] for _, c in kept]))
            merged = []
            by_name = {row["model"]: row for row in rows}
            for number, cluster in enumerate(dict.fromkeys(labels.tolist()), start=1):
                group = [kept[i] for i in np.flatnonzero(labels == cluster)]
                if len(group) == 1:
                    merged.append(group[0])
                    continue
                names = [n for n, _ in group]
                for n in names:
                    by_name[n]["cluster"] = number
                print(
                    f"cv-dedup: {label}: averaged {len(group)} models with Pearson r > {_DEDUP_CORR}: {', '.join(names)}",
                    file=sys.stderr,
                )
                merged.append((f"mean({', '.join(names)})", _collapse([_as_member(c) for _, c in group], "average")))
            kept = merged
    if method in _STACKERS:
        out, weights, intercept, params = _stack([c for _, c in kept], y, folds, method)
        return out, ([n for n, _ in kept], weights, intercept, params), log
    return _collapse([_as_member(c) for _, c in kept], method), None, log


def _cv_metrics(holdout: dict[int, np.ndarray], y: np.ndarray, folds: np.ndarray) -> dict[str, float]:
    """Score each fold's held-out predictions and mean every metric over folds."""
    per_fold = [
        _compute_metrics(pl.Series("actual", y[folds == k].tolist()), pl.Series("prediction", pred.tolist()))
        for k, pred in sorted(holdout.items())
    ]
    sizes = {"n_train": len(y) - len(y) / len(per_fold), "n_val": len(y) / len(per_fold)}
    return {
        **{
            m: float(np.nanmean([f[m] for f in per_fold])) if not all(np.isnan(f[m]) for f in per_fold) else float("nan")
            for m in _METRICS
        },
        **{k: round(v) for k, v in sizes.items()},
    }


# Looser than validation.r_squared_filtering (0.3) in the run-ensemble pipeline.
_CV_FILTER_R2 = 0.15
# Validation RAE over out-of-fold RAE above this means the out-of-fold score was too good to trust (leakage).
_CV_FILTER_RAE = 2.0
# Models whose validation predictions correlate above this are averaged into one.
_DEDUP_CORR = 0.95


def _oof_pooled(holdout: dict[int, np.ndarray], folds: np.ndarray, n: int) -> np.ndarray:
    """Out-of-fold predictions of all folds laid out in training-row order."""
    oof = np.empty(n)
    for k, pred in holdout.items():
        oof[folds == k] = pred
    return oof


def _rae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Relative absolute error against always predicting the mean of `actual` (NaN if it is constant)."""
    deviation = float(np.abs(actual - actual.mean()).sum())
    return float(np.abs(actual - predicted).sum()) / deviation if deviation > 0.0 else float("nan")


def _resolve_models(names: list[str]) -> list[ModelSpec]:
    """Parse `name` / `name(key=value, ...)` specs, or every registered model with defaults for ['all']."""
    if names == ["all"]:
        return [ModelSpec(cls) for cls in REGISTRY.values()]
    specs = [parse_model_spec(n) for n in names]
    labels = [s.name for s in specs]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Duplicate models: {sorted({n for n in labels if labels.count(n) > 1})}")
    return specs


def _resolve_inputs(groups: list[list[str]]) -> list[list[str]]:
    """Return the input sets to evaluate: each registered input alone for ['all'], else each group hstacked."""
    sets: list[list[str]] = []
    for names in groups:
        if names == ["all"]:
            sets.extend([n] for n in INPUT_REGISTRY)
            continue
        unknown = [n for n in names if not is_known_input(n)]
        if unknown:
            raise ValueError(f"Unknown input(s): {unknown}. Available: {list(INPUT_REGISTRY.keys())}")
        sets.append(names)
    return sets


def _short(label: str) -> str:
    """Shorten `chemprop[/long/path/best.pt]` to `chemprop[best.pt]` for display."""
    return re.sub(r"(chemprop|unimol|atom_jepa_bio|atom_jepa|monroe|chemberta)\[([^\]]*)\]", lambda m: f"{m.group(1)}[{Path(m.group(2)).name}]", label)


def _aggregate(results: list[tuple[str, str, str, dict[str, float]]]) -> list[tuple[str, str, dict[str, float]]]:
    """Macro-average each metric over targets per (model, input); NaNs are skipped per metric."""
    grouped: dict[tuple[str, str], list[dict[str, float]]] = {}
    for _, name, inp, m in results:
        grouped.setdefault((name, inp), []).append(m)
    return [
        (name, inp, {k: float(np.nanmean([m[k] for m in ms])) if not all(np.isnan(m[k]) for m in ms) else float("nan")
                     for k in _METRICS})
        for (name, inp), ms in grouped.items()
    ]


def _ellipsize(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(width - 1, 1)] + "…"


def _print(renderable, log_renderable=None) -> None:
    """Print to the terminal as usual, and put `log_renderable` (default: the same thing) in the run log in its place,
    rendered without a width limit so the log never has cut-off or wrapped columns."""
    with console.capture() as capture:
        console.print(renderable)
    wide = Console(file=io.StringIO(), width=100_000, color_system=None, force_terminal=False, highlight=False)
    wide.print(renderable if log_renderable is None else log_renderable)
    print_split(capture.get(), "\n".join(line.rstrip() for line in wide.file.getvalue().splitlines()) + "\n")


def _format_cell(metric: str, value: float, best: float) -> str:
    if np.isnan(value):
        return "[dim]n/a[/]"
    text = f"{value:.3f}"
    if value == best:
        return f"[bold green]{text}[/]"
    if metric in ("R2", "Spearman", "Kendall") and value < 0:
        return f"[red]{text}[/]"
    return text


def _print_results(results: list[tuple[str, str, str, dict[str, float]]], sort_by: str) -> None:
    """Print one metrics table with a block per target and a final macro-average block.

    The best value on each metric within a block is bold green. On the terminal, Model/Input names are
    shortened with "…" to fit its width; the run log gets the same table with every name in full.
    """
    _print(_results_table(results, sort_by, console.width), _results_table(results, sort_by, None))


def _results_table(results: list[tuple[str, str, str, dict[str, float]]], sort_by: str, fit_width: int | None) -> Table:
    """The metrics table for _print_results; Model/Input names are shortened to fit `fit_width` (None: never)."""
    by_target: dict[str, list[tuple[str, str, dict[str, float]]]] = {}
    for target, name, inp, m in results:
        by_target.setdefault(target, []).append((name, inp, m))
    blocks = list(by_target.items())
    if len(by_target) > 1:
        macro = _aggregate(results)
        reverse = not _LOWER_IS_BETTER[sort_by]
        macro.sort(key=lambda r: (-r[2][sort_by] if reverse else r[2][sort_by]) if not np.isnan(r[2][sort_by]) else float("inf"))
        blocks.append(("MEAN", macro))

    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", title_style="bold", padding=(0, 1), pad_edge=False)
    table.add_column("Target", style="bold", no_wrap=True)
    table.add_column("Model", no_wrap=True)
    table.add_column("Input", no_wrap=True)
    # Data-point counts ride along in each result's metrics dict; the MEAN rows have none (counts differ per target).
    counts = {id(m): f"{int(m['n_train'])}/{int(m['n_val'])}" for _, rows in blocks for _, _, m in rows if "n_train" in m}
    counts_width = max([len("Train/Val"), *map(len, counts.values())])
    table.add_column("Train/Val", justify="right", no_wrap=True, overflow="ignore", min_width=counts_width)
    numeric_width = counts_width + 3
    for metric in _METRICS:
        arrow = " ▼" if _LOWER_IS_BETTER[metric] else " ▲"
        header = _HEADERS[metric] + (arrow if metric == sort_by else "")
        # Numbers are never shortened: the column is as wide as its header or longest value (e.g. "-0.123"), whichever is larger.
        value_width = max((len(f"{r[2][metric]:.3f}") for _, rows in blocks for r in rows), default=0)
        width = max(len(header), value_width)
        numeric_width += width + 3
        table.add_column(header, justify="right", no_wrap=True, overflow="ignore", min_width=width)

    # Only the Model/Input strings are shortened (with "…") to fit the width; the numeric columns above keep full width.
    model_width = max(len(r[0]) for _, rows in blocks for r in rows)
    input_width = max(len(_short(r[1])) for _, rows in blocks for r in rows)
    if fit_width is not None:
        target_width = max(len("Target"), *(len(_label(t)) for t, _ in blocks))
        label_budget = max(2 * _MIN_LABEL_WIDTH, fit_width - numeric_width - target_width - 3 * 3 - 2)
        if model_width + input_width > label_budget:
            half = label_budget // 2
            if model_width <= half:
                input_width = label_budget - model_width
            elif input_width <= label_budget - half:
                model_width = label_budget - input_width
            else:
                model_width, input_width = label_budget - half, half

    for i, (target, rows) in enumerate(blocks):
        best = {}
        for metric, lower in _LOWER_IS_BETTER.items():
            values = [r[2][metric] for r in rows if not np.isnan(r[2][metric])]
            best[metric] = (min if lower else max)(values) if values else float("nan")
        for j, (name, inp, m) in enumerate(rows):
            label = _label(target) if j == 0 else ""
            table.add_row(
                f"[bold magenta]{label}[/]" if target == "MEAN" else label,
                escape(_ellipsize(name, model_width)),
                escape(_ellipsize(_short(inp), input_width)),
                counts.get(id(m), ""),
                *(_format_cell(metric, m[metric], best[metric]) for metric in _METRICS),
                end_section=j == len(rows) - 1 and i < len(blocks) - 1,
            )
    return table


def _print_filter_log(log: list[dict], filters: list[str], dedup: bool) -> None:
    """Print what the ensemble filters decided for every model: its scores, whether it was kept, and its cluster."""
    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", title_style="bold", padding=(0, 1), pad_edge=False)
    for column, justify in [("Target", "left"), ("Input", "left"), ("Model", "left"), ("OOF R2", "right"),
                            ("RAE ratio", "right"), ("Filter", "left"), ("Cluster", "right")]:
        table.add_column(column, justify=justify, no_wrap=True)
    groups = list(dict.fromkeys((r["target"], r["input"]) for r in log))
    for i, (target, input_label) in enumerate(groups):
        rows = [r for r in log if (r["target"], r["input"]) == (target, input_label)]
        for j, r in enumerate(rows):
            kept = r["status"] == "kept"
            table.add_row(
                _label(target) if j == 0 else "",
                escape(_short(input_label)) if j == 0 else "",
                escape(r["model"]),
                f"{r['r2']:.3f}",
                "[dim]n/a[/]" if np.isnan(r["rae_ratio"]) else f"{r['rae_ratio']:.2f}",
                r["status"] if kept else f"[red]{r['status']}[/]",
                "" if r["cluster"] is None else f"c{r['cluster']}",
                end_section=j == len(rows) - 1 and i < len(groups) - 1,
            )
    rules = [f"R² >= {_CV_FILTER_R2}" if "r2" in filters else "", f"RAE ratio <= {_CV_FILTER_RAE}" if "RAE" in filters else "",
             f"dedup Pearson r > {_DEDUP_CORR} (same cluster = averaged)" if dedup else ""]
    console.print(f"\n[dim]ensemble filters[/]  {escape('; '.join(r for r in rules if r))}")
    _print(table)


def _print_affine(log: list[dict[str, object]]) -> None:
    """Print the slope and intercept of the affine recalibration applied to each prediction set."""
    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", title="Affine recalibration", title_style="bold")
    for column, justify in (("target", "left"), ("model", "left"), ("input", "left"), ("n_oof", "right"),
                            ("slope", "right"), ("intercept", "right")):
        table.add_column(column, justify=justify, overflow="fold")
    for row in log:
        table.add_row(
            escape(_label(str(row["target"]))),
            escape(str(row["model"])), escape(_short(str(row["input"]))), str(row["n_oof"]),
            f"{row['slope']:.3f}", f"{row['intercept']:+.3f}",
        )
    console.print()
    console.print(table)


def _print_nn(log: list[dict[str, object]], report: list[dict[str, object]], objective: str) -> None:
    """Print the fitted shrinkage curves, the premise correlation behind them, and the support per split.

    Two columns decide whether any of this earned its place.

    `rho` is Spearman's correlation between a molecule's support and its out-of-fold absolute error:
    solidly negative means more support goes with less error, near zero means the statistic does not
    know which molecules the model gets wrong, and positive means it points the wrong way.

    `shuffled` is the same shrinkage with the support values permuted across molecules, and `random`
    the same with the fitted alpha values permuted instead — the same molecules' worth of shrinkage,
    by the same amounts, handed to a random selection. Pulling a noisy prediction toward the mean
    lowers absolute error on its own, so `shrunk` beating `raw` is not evidence of anything; only
    `shrunk` beating both controls is. Where it does not, the gain is a global shrink, which
    `--affine-recalibration` does in one parameter instead of several hundred.
    """
    table = Table(
        box=box.SIMPLE_HEAD, header_style="bold cyan",
        title="Neighbour-support shrinkage", title_style="bold",
    )
    for column, justify in (("target", "left"), ("model", "left"), ("input", "left"), ("curve", "left"),
                            ("rho(support, |err|)", "right"), ("flagged", "right"), ("mean alpha", "right"),
                            (f"raw {objective}", "right"), ("shrunk", "right"), ("shuffled", "right"),
                            ("random", "right")):
        table.add_column(column, justify=justify, overflow="fold")
    for row in log:
        rho = float(row["rho_support_error"])
        colour = "green" if rho < -0.2 else ("yellow" if rho < -0.05 else "red")
        shrunk = float(row["oof_after"])
        controls = (float(row["oof_after_shuffled"]), float(row["oof_after_random"]))
        beat = "green" if shrunk < min(controls) * 0.99 else "red"
        table.add_row(
            escape(_label(str(row["target"]))), escape(str(row["model"])), escape(_short(str(row["input"]))),
            escape(str(row["shape"])), f"[{colour}]{rho:+.3f}[/]", f"{100 * float(row['flagged_fraction']):.1f}%",
            f"{row['mean_alpha']:.3f}", f"{row['oof_before']:.4f}", f"[{beat}]{shrunk:.4f}[/]",
            f"{controls[0]:.4f}", f"{controls[1]:.4f}",
        )
    console.print()
    _print(table)

    splits = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", title="Support per split", title_style="bold")
    for column, justify in (("target", "left"), ("split", "left"), ("n", "right"), ("cutoff", "right"),
                            ("flagged", "right"), ("unsupported rule", "right"), ("q05", "right"),
                            ("median", "right"), ("q75", "right"), ("max", "right")):
        splits.add_column(column, justify=justify, overflow="fold")
    for row in report:
        splits.add_row(
            escape(_label(str(row["target"]))), str(row["split"]), str(row["n"]),
            f"{row['cutoff']:.4g}" if row["cutoff"] != "" else "-",
            f"{row['flagged']} ({row['flagged_pct']:.1f}%)",
            f"{row['unsupported_rule']} ({row['unsupported_rule_pct']:.1f}%)",
            f"{row['q05']:.3f}", f"{row['median']:.3f}", f"{row['q75']:.3f}", f"{row['max']:.3f}",
        )
    console.print()
    _print(splits)


def _print_stacks(reports: list[tuple[str, str, str, list[str], np.ndarray, float, dict[str, float]]]) -> None:
    """Print each stacker's per-model weights; share is the weight over the sum of absolute weights."""
    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", title_style="bold", padding=(0, 1), pad_edge=False)
    for column, justify in [("Target", "left"), ("Input", "left"), ("Model", "left"), ("Weight", "right"), ("Share", "right")]:
        table.add_column(column, justify=justify, no_wrap=True)
    notes = []
    for i, (target, input_label, method, names, weights, intercept, params) in enumerate(reports):
        label = _label(target)
        total = float(np.abs(weights).sum())
        for j, (name, weight) in enumerate(zip(names, weights)):
            share = f"{abs(weight) / total:.1%}" if total > 0 else "n/a"
            table.add_row(
                label if j == 0 else "", escape(_short(input_label)) if j == 0 else "", escape(name),
                f"{weight:.3f}" if weight else "[dim]0[/]", share,
                end_section=j == len(names) - 1 and i < len(reports) - 1,
            )
        fitted = ", ".join(f"{k}={v:g}" for k, v in {"intercept": intercept, **params}.items())
        notes.append(f"{label}, {_short(input_label)}: {fitted}")
    console.print(f"\n[dim]stacking weights[/]  [dim]method[/]={reports[0][2]}")
    _print(table)
    for note in notes:
        console.print(f"[dim]{escape(note)}[/]")


def _pair_correlation(a: dict[int, float], b: dict[int, float]) -> float:
    """Pearson r of two prediction sets over their shared validation rows (NaN if undefined)."""
    shared = sorted(a.keys() & b.keys())
    x = np.array([a[k] for k in shared])
    y = np.array([b[k] for k in shared])
    if len(shared) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _md_cell(value: float, fmt: str = ".3f") -> str:
    return "n/a" if np.isnan(value) else format(value, fmt)


def _write_markdown(
    path: Path,
    header: str,
    sections: list[tuple[str, list[tuple[str, str, str, dict[str, float]]]]],
    sort_by: str,
    corr_preds: dict[str, dict[tuple[str, str], dict[int, float]]] | None = None,
) -> None:
    """Write full-name (never ellipsized) result tables and correlation matrices as markdown.

    Independent of terminal width, unlike the Rich console tables.
    """
    lines = ["# run results", "", f"`{header}`", ""]
    reverse = not _LOWER_IS_BETTER[sort_by]
    for title, results in sections:
        by_target: dict[str, list[tuple[str, str, dict[str, float]]]] = {}
        for target, name, inp, m in results:
            by_target.setdefault(target, []).append((name, inp, m))
        blocks = list(by_target.items())
        if len(by_target) > 1:
            macro = _aggregate(results)
            macro.sort(key=lambda r: (-r[2][sort_by] if reverse else r[2][sort_by]) if not np.isnan(r[2][sort_by]) else float("inf"))
            blocks.append(("MEAN", macro))
        lines += [f"## {title}", ""]
        for block_target, rows in blocks:
            lines += [f"### {_label(block_target)}", ""]
            lines.append("| # | Model | Input | Train/Val | " + " | ".join(_METRICS) + " |")
            lines.append("|--:|---|---|---|" + "|".join("--:" for _ in _METRICS) + "|")
            for i, (name, inp, m) in enumerate(rows, 1):
                counts = f"{m['n_train']}/{m['n_val']}" if "n_train" in m else ""
                cells = " | ".join(_md_cell(m[k]) for k in _METRICS)
                lines.append(f"| {i} | {name} | {_short(inp)} | {counts} | {cells} |")
            lines.append("")
    for target, preds in (corr_preds or {}).items():
        if len(preds) < 2:
            continue
        labels = list(preds)
        lines += [f"## Prediction correlation (Pearson) · {_label(target)}", ""]
        lines += [f"{i}. {a[0]} [{_short(a[1])}]" for i, a in enumerate(labels)]
        lines += ["", "| |" + "|".join(str(i) for i in range(len(labels))) + "|", "|---|" + "|".join("--:" for _ in labels) + "|"]
        for i, a in enumerate(labels):
            row = [_md_cell(_pair_correlation(preds[a], preds[b]), ".2f") for b in labels]
            lines.append(f"| {i} |" + "|".join(row) + "|")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def _print_correlations(target: str, preds: dict[tuple[str, str], dict[int, float]]) -> None:
    """Print an all-vs-all Pearson correlation matrix of validation predictions for one target.

    Each config's predictions are keyed by validation row index, so configs whose
    NaN filtering dropped different rows are compared on their shared molecules.
    """
    labels = list(preds)
    table = Table(
        box=box.SIMPLE_HEAD,
        header_style="bold cyan",
        title=f"Prediction correlation (Pearson) · {_label(target)}",
        title_style="bold",
    )
    table.add_column("", style="bold", overflow="fold")
    for i in range(len(labels)):
        table.add_column(str(i), justify="right")
    for i, a in enumerate(labels):
        cells = []
        for j, b in enumerate(labels):
            r = _pair_correlation(preds[a], preds[b])
            if np.isnan(r):
                cells.append("[dim]n/a[/]")
                continue
            color = "dim" if i == j else "green" if r >= 0.9 else "yellow" if r >= 0.6 else "red"
            cells.append(f"[{color}]{r:.2f}[/]")
        table.add_row(escape(f"{i}  {a[0]} [{_short(a[1])}]"), *cells)
    console.print()
    _print(table)


def main(argv: list[str] | None = None) -> None:
    """Entry point for the `se run` CLI."""
    parser = argparse.ArgumentParser(prog="se run", description="Train and score models on a train/val split.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory containing data CSVs")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation fraction")
    parser.add_argument(
        "--split",
        default="scaffold",
        choices=["random", "scaffold", "butina", "blind_histogram", "analog_series"],
        help="Train/val split strategy (default: scaffold). 'blind_histogram' makes the validation slice "
        "match the nearest-neighbour similarity distribution of data/test.csv (~75%% novel scaffolds "
        "instead of 100%%, closer to train); it is not comparable to scaffold results. 'analog_series' "
        "holds out analogues of the most potent compounds while keeping those parents in train, "
        "reproducing how the blind set was built. Both need data/test.csv.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    parser.add_argument(
        "--affine-recalibration",
        action="store_true",
        help="Recalibrate every prediction set (each model and ensemble) with y = slope * prediction + intercept, "
        "fitted by least squares on the out-of-fold predictions of the training portion and applied once to the "
        "validation and blind rows (Platt-style linear recalibration; see models/recalibrate.py). Cross-validation "
        "metrics use a map fitted on the other folds only. Requires --nfolds",
    )
    parser.add_argument(
        "--member-predictions-out", type=Path, nargs="?", const=IN_RUN_DIR, default=None,
        help="Write every fitted model's predictions on the rows it was fitted on (role=fit) and on the fold it "
        "was held out of (role=holdout) to a CSV, per model, input, target, seed and fold, so an affine "
        "recalibration (or any other post-processing) can be fitted afterwards without refitting. Bare, it writes "
        "member_predictions.csv in the run folder; with a path, there. Needs --nfolds, and predicting on the fit "
        "rows is extra inference",
    )
    parser.add_argument(
        "--center-spread",
        type=Path,
        default=None,
        metavar="CSV",
        help="Recentre and rescale every prediction set onto a target mean and standard deviation per target, "
        "read from a CSV with the columns target,mean,std (the target as 3A4 or the full column name). Each set is "
        "mapped so it carries exactly that mean and spread; the cross-validation folds share the pooled "
        "out-of-fold scaling. The transformed predictions are what the run exports, and each model is also scored "
        "untransformed for comparison. Cannot be combined with --affine-recalibration",
    )
    nn_support.add_arguments(parser, run_dir_sentinel=IN_RUN_DIR)
    parser.add_argument(
        "--affine-out",
        type=Path,
        help="Where to write each fitted affine map (target, model, input, split, seed, n_oof, slope, intercept). "
        "With --affine-recalibration they are always written: by default to affine.csv in the run folder, which this "
        "flag redirects. Creates parents, refuses existing files",
    )
    parser.add_argument(
        "--butina-cutoff",
        type=float,
        default=0.4,
        help="Tanimoto distance cutoff for Butina clustering (default: 0.4).",
    )
    parser.add_argument(
        "--nfolds",
        type=int,
        default=None,
        help="Also run k-fold cross-validation on the training portion and report metrics averaged "
        "over the held-out folds (default: off)",
    )
    parser.add_argument(
        "--cv-split",
        default=None,
        choices=["random", "scaffold", "butina"],
        help="Fold assignment strategy for --nfolds (default: same as --split, or scaffold when --split shapes only the held-out slice). "
        "Scaffold and Butina keep each group within one fold.",
    )
    parser.add_argument(
        "--nseeds",
        type=int,
        default=1,
        help="Train each model with this many seeds (--seed, --seed+1, ...) and ensemble them. "
        "Models without a random_state argument are trained once. Default: 1 (the model's own default seed)",
    )
    parser.add_argument(
        "--ensemble",
        default=None,
        choices=[*_ENSEMBLE_METHODS, *_STACKERS],
        help="How to combine predictions across folds (--nfolds), seeds (--nseeds) and, when several "
        "--models are given, across models, which adds an ensemble row. nnls, caruana, ridgecv and elasticnetcv "
        "instead learn per-target model weights from out-of-fold predictions (requires --nfolds; models "
        "are still averaged over folds and seeds) and print the weights. Default: average whenever "
        "--nfolds or --nseeds is used",
    )
    parser.add_argument(
        "--folds-out", type=Path, nargs="?", const=IN_RUN_DIR,
        help="Write the --nfolds fold of every training molecule to a CSV. Bare, it writes folds.csv in the "
        "run folder; with a path, there. Creates parents, refuses existing files",
    )
    parser.add_argument(
        "--no-cv-deduplication",
        action="store_true",
        help="Don't average models whose validation predictions correlate above "
        f"{_DEDUP_CORR} (Pearson, complete linkage) into one before ensembling. On by default with --nfolds",
    )
    parser.add_argument(
        "--no-input-ensemble",
        action="store_true",
        help="With several input sets (--input repeated or 'all'), don't add an ensemble row across every "
        "(model, input) pair per target. By default it is added next to each input's own ensemble row, "
        "with the same --ensemble method and --cv-filter",
    )
    parser.add_argument(
        "--cv-filter",
        nargs="+",
        default=None,
        choices=["r2", "RAE", "none"],
        help="Drop models (or model/input pairs) from the ensemble rows per target before ensembling: "
        f"r2 drops seed-averaged out-of-fold R² below {_CV_FILTER_R2}; RAE drops those whose validation RAE is more "
        f"than {_CV_FILTER_RAE}x their out-of-fold RAE (leakage check). If no model passes, all are kept with a "
        "warning. Default with --nfolds: r2 RAE. Use 'none' to disable",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["xgboost"],
        help="Models to evaluate, or 'all'. Default: xgboost. Each is a name, optionally with constructor arguments: "
        "'ridge(loss=huber, alpha=10)' or ridge[loss=huber,alpha=10] (brackets need no shell quoting). "
        f"Available: {list(REGISTRY)}",
    )
    # The dataset is not a flag: `datasets.challenge()` names it and its target columns, and
    # CHALLENGE_DATASET picks another. These two only narrow which of its targets this run scores.
    scored = challenge()
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help=f"Target(s) of {scored.name} to evaluate (default: all of them). Each is a full column name, "
        f"the shorthand, or any unambiguous tail of one, e.g. --targets "
        f"{' '.join(scored.shorthand(t) for t in scored.targets[:2])}. "
        f"Choices: {', '.join(scored.shorthand(t) for t in scored.targets)}",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        action="append",
        help="Input featurization(s) to use (hstacked if multiple), or 'all' to evaluate each registered "
        "input on its own. Repeat the flag to evaluate several input sets separately, "
        f"e.g. --input xtb_solv_v1 --input chemeleon. Default: rdkit. Available: {list(INPUT_REGISTRY.keys())}, "
        "plus nn_features (neighbour-residual columns, rebuilt per fold from the labels outside it; takes "
        "options as nn_features[space=rdkit,k=10,power=2,identity=block]). nn_features is not part of 'all' "
        "because it is a bolt-on, not a standalone representation: hstack it, as --input rdkit nn_features, "
        "and drop it again to ablate it",
    )
    parser.add_argument(
        "--correlation",
        action="store_true",
        help="After evaluating, print an all-vs-all correlation matrix of validation predictions "
        "across every (model, input) combination, per target",
    )
    parser.add_argument(
        "--output-md", type=Path, default=None,
        help="Where to write the full-name result tables (and the correlation matrices if --correlation is set). "
        "They are always written: by default to results.md in the run folder, which this flag redirects. Unlike "
        "the console tables, names are never truncated to the terminal width",
    )
    parser.add_argument(
        "--dimred",
        nargs="+",
        default=None,
        metavar="METHOD[N]",
        help="Reduce each input set to N dimensions between featurization and the models: pca[N] (torch SVD, GPU "
        "when available), umap[N] (CPU) or pls[N] (supervised: fit per target, and per fold under --nfolds, on "
        "training rows only). pca and umap are fit on the whole train split, so under --nfolds they have seen the "
        "held-out folds' features (not labels). Fits are cached under <cache-dir>/dimred. Give several to evaluate "
        "every input set under each of them, with 'none' for the unreduced features, e.g. --dimred pca[20] pls[8] none",
    )
    parser.add_argument("--cache-dir", default=FEATURE_DIR, help="Directory for cached feature matrices")
    standardization.add_argument(parser)
    parser.add_argument("--sort-by", default="MAE", choices=_METRICS, help="Metric to sort results by")
    parser.add_argument(
        "--predictions-out", type=Path, nargs="?", const=IN_RUN_DIR,
        help="Write validation predictions to a CSV (and blind predictions to a .blind.csv sibling). Bare, it "
        "writes predictions.csv in the run folder; with a path, there. Creates parents, refuses existing files",
    )
    parser.add_argument(
        "--predict-blind",
        action="store_true",
        help="Also predict the blinded test set (data/test.csv) with each fitted model and write one CSV per "
        "(model, input) to <run folder>/<model>_<input>_blind_predictions.csv. Models are fit on the train split only.",
    )
    parser.add_argument(
        "--unblinded",
        nargs="?",
        type=Path,
        const=Path("test_unblinded"),
        default=None,
        help="Also score every fitted model on the unblinded test set and print a second results table. "
        "Predicts the molecules of data/test.csv and compares them with the released labels "
        "(default: the test_unblinded dataset; fetch it with `se data fetch test_unblinded`). "
        "Takes a dataset name or alias, a filename under --data-dir, or a path, to score against another "
        "labelled dataset with the same Molecule_Name and target columns. "
        "Models are fit on the train split only.",
    )
    parser.add_argument(
        "--plots",
        nargs="+",
        choices=PLOT_KINDS,
        help="Write diagnostic plots, one PNG per target and model (or per ensemble where there is one): "
        "train-test overlays the train label distribution with the predictions on the blind test set (data/test.csv); "
        "heldout-skew plots predicted vs experimental on the validation split to show systematic over/under-prediction",
    )
    parser.add_argument(
        "--plots-terminal",
        action="store_true",
        help="Also draw the --plots in the terminal as a grid (targets across, model/input combinations down). "
        "Uses inline images (kitty, WezTerm, ghostty, iTerm2) and falls back to text plots (plotext), "
        "wrapped to the terminal width, anywhere else",
    )
    parser.add_argument("--plots-dir", type=Path, default=None, help="Directory for --plots output (default: plots/ in the run folder)")
    args = parser.parse_args(argv)
    standardization.set_mode(args.standardization)
    with clean_interrupt("se run"), run_log("eval", changed_flags(args, parser, skip=_UNNAMED_FLAGS)) as log:
        # Everything this run writes lands in its own folder unless a flag names somewhere else.
        args.predictions_out = _resolve_out(args.predictions_out, log.dir, "predictions.csv")
        args.folds_out = _resolve_out(args.folds_out, log.dir, "folds.csv")
        args.output_md = _resolve_out(args.output_md or IN_RUN_DIR, log.dir, "results.md")
        if args.affine_recalibration:
            args.affine_out = _resolve_out(args.affine_out or IN_RUN_DIR, log.dir, "affine.csv")
        args.member_predictions_out = _resolve_out(args.member_predictions_out, log.dir, "member_predictions.csv")
        if args.nn_uncertainty_scaling:
            args.nn_support_report = _resolve_out(args.nn_support_report, log.dir, "nn_support.csv")
        args.plots_dir = args.plots_dir or log.dir / "plots"
        _run(parser, args, log.dir)


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace, run_dir: Path) -> None:
    """Evaluate the models for parsed arguments, writing this run's files into `run_dir`."""
    args.input = args.input or [["rdkit"]]

    try:
        # Narrows the challenge's own targets, so the spec resolves them and names the choices on a typo.
        args.targets = challenge().resolve_targets(args.targets)
    except ValueError as exc:
        parser.error(str(exc))

    if args.nfolds is not None and args.nfolds < 2:
        parser.error(f"--nfolds must be >= 2, got {args.nfolds}")
    if args.nfolds is None and args.cv_split is not None:
        parser.error("--cv-split requires --nfolds")
    # These shape only the held-out slice; the CV folds inside train stay scaffold-grouped
    args.cv_split = args.cv_split or (
        "scaffold" if args.split in ("blind_histogram", "analog_series") else args.split
    )
    if args.cv_filter is not None and "none" in args.cv_filter and len(args.cv_filter) > 1:
        parser.error("--cv-filter none cannot be combined with other filters")
    if args.cv_filter not in (None, ["none"]) and args.nfolds is None:
        parser.error("--cv-filter requires --nfolds")
    if args.affine_recalibration and args.nfolds is None:
        parser.error("--affine-recalibration requires --nfolds (it is fitted on out-of-fold predictions)")
    if args.center_spread is not None and args.affine_recalibration:
        parser.error(
            "--center-spread and --affine-recalibration are competing calibrations: moment matching sets the "
            "mean and spread outright, so whatever the affine map did to them is overwritten. Pick one"
        )
    if args.nn_uncertainty_scaling and args.nfolds is None:
        parser.error("--nn-uncertainty-scaling requires --nfolds (the shrinkage curve is fitted on out-of-fold predictions)")
    if args.nn_uncertainty_scaling and args.center_spread is not None:
        parser.error(
            "--nn-uncertainty-scaling and --center-spread are competing transforms: shrinking each prediction "
            "toward the prior changes the spread that moment matching had just set. Pick one"
        )
    if args.nn_uncertainty_scaling and args.nn_support_k < 1:
        parser.error(f"--nn-support-k must be >= 1, got {args.nn_support_k}")
    if args.nn_uncertainty_scaling and args.nn_support_top_n < args.nn_support_k:
        parser.error(
            f"--nn-support-top-n ({args.nn_support_top_n}) must be at least --nn-support-k ({args.nn_support_k}); "
            "it should be several times larger, since a fold's pool is a subset of the cached candidates"
        )
    if not args.nn_uncertainty_scaling:
        # The reports default into the run folder, so "was it asked for?" is "is it not the default?".
        if args.nn_support_report not in (None, IN_RUN_DIR):
            parser.error(
                "--nn-support-report requires --nn-uncertainty-scaling (there is no support measured otherwise)"
            )
        args.nn_support_report = None
    if args.nn_support_flag_fraction is not None:
        if args.nn_support_mode != "threshold":
            parser.error(
                "--nn-support-flag-fraction calibrates the step the threshold mode takes, so it needs "
                "--nn-support-mode threshold. The continuous modes fit their knees on out-of-fold predictions instead"
            )
        if not 0.0 < args.nn_support_flag_fraction < 1.0:
            parser.error(
                f"--nn-support-flag-fraction must be strictly between 0 and 1, got {args.nn_support_flag_fraction}"
            )
        if args.nn_support_flag_population == "test" and not args.predict_blind:
            parser.error(
                "--nn-support-flag-population test takes the cutoff's quantile over the blind molecules, so it "
                "needs --predict-blind. Use --nn-support-flag-population pooled to calibrate without them"
            )
    nn_space = None
    if args.nn_uncertainty_scaling:
        try:
            nn_space = nn_support.resolve_space(args.nn_similarity)
        except ValueError as exc:
            parser.error(str(exc))
    if "affine" in (args.plots or []) and args.nfolds is None:
        parser.error("--plots affine requires --nfolds (the map it draws is fitted on out-of-fold predictions)")
    if args.affine_out is not None and not args.affine_recalibration:
        parser.error("--affine-out requires --affine-recalibration (there are no fitted maps to write otherwise)")
    if args.plots_terminal and not args.plots:
        parser.error("--plots-terminal requires --plots")
    centre_targets: dict[str, tuple[float, float]] = {}
    if args.center_spread is not None:
        try:
            centre_targets = load_targets(args.center_spread)
        except ValueError as exc:
            parser.error(str(exc))

    # Per-member predictions need folds: without them nothing is ever held out to recalibrate on.
    save_members = args.member_predictions_out is not None
    # Recalibrating always draws its own plot; asking for the plot fits the map without applying it.
    plot_kinds = list(dict.fromkeys((args.plots or []) + (["affine"] if args.affine_recalibration else [])))
    fit_affine_maps = args.affine_recalibration or "affine" in plot_kinds
    if args.nseeds < 1:
        parser.error(f"--nseeds must be >= 1, got {args.nseeds}")
    if args.member_predictions_out is not None and args.nfolds is None:
        parser.error("--member-predictions-out requires --nfolds (without folds nothing is held out to refit on)")
    if args.folds_out is not None and args.nfolds is None:
        parser.error("--folds-out requires --nfolds")
    if args.ensemble in _STACKERS and args.nfolds is None:
        parser.error(f"--ensemble {args.ensemble} requires --nfolds (it is fitted on out-of-fold predictions)")
    if args.ensemble in ("ridgecv", "elasticnetcv") and args.nfolds < 3:
        parser.error(
            f"--ensemble {args.ensemble} requires --nfolds >= 3: it picks its regularisation on the folds, "
            "and its own cross-validation refits it with one fold left out"
        )
    method = args.ensemble or "average"
    # Stackers only replace the across-model step; models are still averaged over folds and seeds.
    member_method = method if method in _ENSEMBLE_METHODS else "average"
    seeds: list[int | None] = [None] if args.nseeds == 1 else [args.seed + i for i in range(args.nseeds)]
    ensembling = bool(args.ensemble) or args.nfolds is not None or args.nseeds > 1
    # Filtering and deduplication need out-of-fold predictions, so by default they apply whenever there are folds.
    filters = [] if args.nfolds is None or args.cv_filter == ["none"] else list(dict.fromkeys(args.cv_filter or ["r2", "RAE"]))
    dedup = args.nfolds is not None and not args.no_cv_deduplication

    # Each input set is evaluated once per reduction; None is the unreduced features ('none', or no --dimred).
    reductions: list[dimred.DimRed | None] = [None]
    if args.dimred is not None:
        try:
            reductions = list(dict.fromkeys(None if s == "none" else dimred.parse_spec(s) for s in args.dimred))
        except ValueError as exc:
            parser.error(str(exc))

    if not 0.0 < args.val_split < 1.0:
        print(f"--val-split must be in (0, 1), got {args.val_split}", file=sys.stderr)
        sys.exit(1)

    if args.predictions_out is not None and args.predictions_out.exists():
        print(
            f"Cannot write predictions CSV to {args.predictions_out}: file already exists "
            "(checked before training; choose a new path or delete it)",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.predictions_out is not None and _blind_path(args.predictions_out).exists():
        print(
            f"Cannot write blind predictions CSV to {_blind_path(args.predictions_out)}: file already exists "
            "(checked before training; choose a new --predictions-out path or delete it)",
            file=sys.stderr,
        )
        sys.exit(1)

    unblinded_path = None
    if args.unblinded is not None:
        try:
            unblinded_path = _unblinded_source(args.unblinded, args.data_dir)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)

    if args.folds_out is not None and args.folds_out.exists():
        print(
            f"Cannot write folds CSV to {args.folds_out}: file already exists "
            "(checked before training; choose a new path or delete it)",
            file=sys.stderr,
        )
        sys.exit(1)

    if save_members and args.member_predictions_out.exists():
        print(
            f"Cannot write member predictions CSV to {args.member_predictions_out}: file already exists "
            "(checked before training; choose a new path or delete it)",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.affine_out is not None and args.affine_out.exists():
        print(
            f"Cannot write affine recalibration CSV to {args.affine_out}: file already exists "
            "(checked before training; choose a new path or delete it)",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        model_classes = _resolve_models(args.models)
        input_sets = _resolve_inputs(args.input)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    # Every (input set, reduction) pair is evaluated as its own input.
    n_sets = len(input_sets) * len(reductions)
    if (filters or dedup) and len(model_classes) * n_sets < 2:
        print("--cv-filter and deduplication only affect ensemble rows; with one model and one input they do nothing", file=sys.stderr)

    cache_dir = Path(args.cache_dir)
    dimred_dir = cache_dir / "dimred"
    unsupervised = [str(r) for r in reductions if r is not None and not r.supervised]
    if unsupervised and args.nfolds is not None:
        print(
            f"--dimred {' '.join(unsupervised)} is fit on the whole train split, so the out-of-fold scores come from features "
            "that saw the held-out folds (no labels); expect them to be slightly optimistic",
            file=sys.stderr,
        )

    train_df, val_df = load_data(
        split_type=args.split,
        val_fraction=args.val_split,
        seed=args.seed,
        butina_cutoff=args.butina_cutoff,
        data_dir=args.data_dir,
    )
    print(f"load_data(split_type={args.split!r}, seed={args.seed}): {len(val_df)} val / {len(train_df)} train molecules", file=sys.stderr)

    nn_context = None if nn_space is None else _nn_context(args, nn_space, train_df, val_df)

    folds = None
    if args.nfolds is not None:
        try:
            folds = cv_folds(
                train_df, n_folds=args.nfolds, split_type=args.cv_split,
                seed=args.seed, butina_cutoff=args.butina_cutoff,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
        print(f"cv_folds(cv_split={args.cv_split!r}, nfolds={args.nfolds}): fold sizes {np.bincount(folds).tolist()}", file=sys.stderr)
        if args.folds_out is not None:
            try:
                _write_folds(args.folds_out, train_df, folds)
            except OSError as exc:
                print(str(exc), file=sys.stderr)
                sys.exit(1)
            print(f"Wrote {len(folds)} fold assignments to {args.folds_out}", file=sys.stderr)

    # The train-test plot compares train labels with predictions on the blind set, so it needs them too,
    # and --unblinded scores those same predictions against released labels.
    needs_blind = args.predict_blind or args.unblinded is not None or "train-test" in (args.plots or [])
    blind_df = pl.read_csv(args.data_dir / _blind_file(parser)) if needs_blind else None
    unblinded_results: list[tuple[str, str, str, dict[str, float]]] = []
    unblinded_labels: dict[str, np.ndarray] = {}
    if args.unblinded is not None:
        try:
            unblinded_labels = _unblinded_labels(unblinded_path, blind_df, args.targets)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)

    # One tick per fitted model: (seed, fold) pairs per model class, over every target and input set.
    fits_per_target = sum(len(_effective_seeds(cls, seeds)) for cls in model_classes) * (
        1 if folds is None else args.nfolds
    )
    progress = tqdm(total=fits_per_target * len(args.targets) * n_sets, desc="Training", unit="fit")
    results: list[tuple[str, str, str, dict[str, float]]] = []
    cv_results: list[tuple[str, str, str, dict[str, float]]] = []
    prediction_rows: list[dict[str, object]] = []
    blind_rows: list[dict[str, object]] = []
    plot_rows: list[dict] = []
    stack_reports: list[tuple[str, str, str, list[str], np.ndarray, float, dict[str, float]]] = []
    filter_log: list[dict] = []
    # one _AFFINE_COLUMNS row per recalibrated prediction set
    affine_log: list[dict[str, object]] = []
    member_rows: list[dict[str, object]] = []
    uncentred: set[str] = set()
    # target -> everything its shrinkage needs, derived once from the cached neighbour lists
    nn_prepared: dict[str, dict] = {}
    # one _NN_COLUMNS row per shrunk prediction set, and the per-split support report
    nn_log: list[dict[str, object]] = []
    nn_report: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    nn_shapes: dict[str, nn_support.Shape] = {}
    nn_warned: set[str] = set()
    # one _MOLECULE_COLUMNS row per scored molecule per (target, model, input)
    nn_molecule_rows: list[dict[str, object]] = []
    # target -> (model, input) -> {val row index: prediction}
    corr_preds: dict[str, dict[tuple[str, str], dict[int, float]]] = {}
    # (model, input) -> target -> prediction per blind row
    blind_preds: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    # target -> (model, input, collapsed predictions) for the cross-input ensemble, and per-target row data
    pairs: dict[str, list[tuple[str, str, dict]]] = {}
    target_data: dict[str, dict] = {}
    misaligned: set[str] = set()

    def _score_only(target: str, name: str, input_label: str, out: dict, data: dict) -> None:
        """Queue one prediction set for the printed result tables alone, exporting and plotting nothing."""
        results.append((target, name, input_label, {
            **_compute_metrics(
                pl.Series("actual", data["y_val"].tolist()), pl.Series("prediction", out["val"].tolist()),
            ),
            "n_train": len(data["y_train"]), "n_val": len(data["y_val"]),
        }))
        if data["fold_ids"] is not None:
            cv_results.append((target, name, input_label, _cv_metrics(out["holdout"], data["y_train"], data["fold_ids"])))
        if unblinded_labels and out["blind"] is not None:
            actual = unblinded_labels[target]
            predicted = np.asarray(out["blind"], dtype=float)
            scored = np.isfinite(actual) & np.isfinite(predicted)
            if scored.any():
                unblinded_results.append((target, name, input_label, {
                    **_compute_metrics(
                        pl.Series("actual", actual[scored].tolist()),
                        pl.Series("prediction", predicted[scored].tolist()),
                    ),
                    "n_train": len(data["y_train"]), "n_val": int(scored.sum()),
                }))

    def record(target: str, name: str, input_label: str, out: dict, data: dict) -> None:
        """Score one prediction set on the validation rows and queue it for the printed and exported results."""
        affine = None
        if fit_affine_maps and data["fold_ids"] is not None:
            # The affine plot shows what the map does, so it is fitted for the plot alone too; only
            # --affine-recalibration lets it through to the scored predictions.
            raw_oof = _oof_pooled(out["holdout"], data["fold_ids"], len(data["y_train"]))
            calibrated, affine = recalibrate(out, data["y_train"], data["fold_ids"])
            if args.affine_recalibration:
                # Both versions are scored, so the tables show what the map bought (or cost); everything
                # else a run exports uses the recalibrated one.
                _score_only(target, name, input_label, out, data)
                name = f"{name} [affine]"
                out = calibrated
                # n_oof is how many out-of-fold rows the map was fitted on: a small one is a noisy slope.
                affine_log.append(dict(zip(_AFFINE_COLUMNS, (
                    target, name, input_label, args.split, args.seed, len(data["y_train"]), *affine,
                ))))
        if centre_targets:
            if target not in centre_targets:
                if target not in uncentred:  # once per target, not once per model and input
                    uncentred.add(target)
                    print(
                        f"No centre/spread for {target} in {args.center_spread}: leaving it untransformed",
                        file=sys.stderr,
                    )
            else:
                _score_only(target, name, input_label, out, data)
                name = f"{name} [centered]"
                out = _recentred(out, *centre_targets[target], len(data["y_train"]), data["fold_ids"])
        if args.nn_uncertainty_scaling and data.get("nn") is not None:
            prepared = data["nn"]
            pooled = _oof_pooled(out["holdout"], data["fold_ids"], len(data["y_train"]))
            oof_support = _nn_values(args, nn_context, prepared, "oof", pooled)
            val_support = _nn_values(args, nn_context, prepared, "val", out["val"])
            blind_support = (
                None if out["blind"] is None
                else _nn_values(args, nn_context, prepared, "blind", out["blind"])
            )
            if args.nn_support_shuffle:
                # The control. Permuting support across molecules keeps the amount of shrinkage and
                # destroys which molecules get it, so a gain that survives was never about the chemistry.
                oof_support = nn_support.shuffled(oof_support, args.seed)
                val_support = nn_support.shuffled(val_support, args.seed + 1)
                blind_support = None if blind_support is None else nn_support.shuffled(blind_support, args.seed + 2)
            # The threshold mode's step, solved once per target from the population the flag is a
            # fraction of. It does not depend on the fold, so each fold's curve still only fits how
            # hard a flagged molecule is shrunk, on the other folds' rows.
            population = oof_support if args.nn_support_flag_fraction is None else np.concatenate(
                [blind_support] if args.nn_support_flag_population == "test" and blind_support is not None
                else [oof_support, val_support] + ([] if blind_support is None else [blind_support])
            )
            cutoff = nn_support.cutoff_from_args(args, population)
            if args.nn_support_mode == "threshold" and target not in nn_warned:
                nn_warned.add(target)  # once per target, not once per model and input
                for label, values in (("training rows", oof_support), ("the blind set", blind_support)):
                    message = None if values is None else nn_support.degenerate_flag(
                        values, cutoff, f"{_label(target)} {label}",
                    )
                    if message:
                        print(message, file=sys.stderr)
            rho = nn_support.premise_check(oof_support, pooled, data["y_train"])
            attenuation = {
                split: factor for split, factor in (
                    (s, _nn_attenuation(args, nn_context, prepared, s)) for s in ("oof", "val", "blind")
                ) if factor is not None
            }
            _score_only(target, name, input_label, out, data)
            shrunk, curve, nn_stats = nn_support.shrink_predictions(
                out, data["y_train"], data["fold_ids"], oof_support, val_support, blind_support,
                mode=args.nn_support_mode, metric=args.nn_support_objective, cutoff=cutoff,
                shape=nn_support.shape_from_args(args, cutoff), attenuation=attenuation or None,
            )
            name = f"{name} [nn-shrunk]"
            out = shrunk
            nn_shapes[target] = curve
            nn_log.append(dict(zip(_NN_COLUMNS, (
                target, name, input_label, args.split, args.seed, args.nn_support_statistic,
                args.nn_support_mode, curve.describe(), nn_stats["prior"], len(data["y_train"]),
                nn_stats["mean_alpha"], nn_stats["flagged_fraction"], nn_stats["oof_before"],
                nn_stats["oof_after"], nn_stats["oof_after_shuffled"], nn_stats["oof_after_random"],
            ))) | {"rho_support_error": rho})
            counts = {"k": args.nn_support_k, "statistic": "count", "threshold": args.nn_support_threshold}
            supports = {"train": oof_support, "validation": val_support, "test": blind_support}
            for split, values in supports.items():
                if values is None or (target, split) in nn_report:
                    continue
                nn_report[(target, split)] = (values, _nn_values(
                    args, nn_context, prepared, {"train": "oof", "validation": "val", "test": "blind"}[split],
                    statistic=counts,
                ))
            if args.nn_support_report is not None:
                nn_molecule_rows.extend(_nn_molecule_rows(
                    nn_context, prepared, target, name, input_label, curve, nn_stats, supports, shrunk, data,
                ))
        predictions = out["val"]
        y_val = data["y_val"]
        metrics = _compute_metrics(pl.Series("actual", y_val.tolist()), pl.Series("prediction", predictions.tolist()))
        if args.correlation:
            corr_preds.setdefault(target, {})[(name, input_label)] = dict(
                zip(data["val_index"].tolist(), predictions.tolist())
            )
        if args.predictions_out is not None:
            prediction_rows.extend(
                dict(zip(_PREDICTION_COLUMNS, (
                    smiles, target, name, input_label, args.split, args.seed, float(actual), float(pred),
                )))
                for smiles, actual, pred in zip(data["val_smiles"], y_val, predictions)
            )
        if plot_kinds:
            plot_rows.append({
                "target": target, "name": name, "input": input_label, "is_ensemble": name.startswith("ensemble["),
                "y_train": data["y_train"], "y_val": y_val, "pred_val": np.asarray(predictions, dtype=float),
                "pred_blind": None if out["blind"] is None else np.asarray(out["blind"], dtype=float),
                # The affine plot needs the out-of-fold predictions the map was fitted on, before and after it.
                "y_oof": None if affine is None else data["y_train"],
                "pred_oof": None if affine is None else raw_oof,
                "pred_oof_cal": None if affine is None else apply_affine(raw_oof, *affine),
                "affine": affine,
            })
        if unblinded_labels and out["blind"] is not None:
            actual = unblinded_labels[target]
            predicted = np.asarray(out["blind"], dtype=float)
            scored = np.isfinite(actual) & np.isfinite(predicted)
            if scored.any():
                unblinded_results.append((target, name, input_label, {
                    **_compute_metrics(
                        pl.Series("actual", actual[scored].tolist()),
                        pl.Series("prediction", predicted[scored].tolist()),
                    ),
                    "n_train": len(data["y_train"]),
                    "n_val": int(scored.sum()),
                }))
        if blind_df is not None:
            blind_preds.setdefault((name, input_label), {})[target] = out["blind"]
            if args.predictions_out is not None:
                blind_rows.extend(
                    dict(zip(_BLIND_COLUMNS, (mol, target, name, input_label, args.split, args.seed, float(pred))))
                    for mol, pred in zip(blind_df["Molecule_Name"].to_list(), out["blind"])
                )
        results.append((target, name, input_label, {**metrics, "n_train": len(data["y_train"]), "n_val": len(y_val)}))
        if data["fold_ids"] is not None:
            cv_results.append((target, name, input_label, _cv_metrics(out["holdout"], data["y_train"], data["fold_ids"])))

    for input_names in input_sets:
        base_label = " + ".join(input_names)
        # Label-based inputs depend on which fold is held out, so they cannot join the rest here;
        # _label_feature_blocks rebuilds them once per fold and _fold_views appends them.
        label_inputs = [n for n in input_names if is_supervised_input(n)]
        plain_inputs = [n for n in input_names if not is_supervised_input(n)]
        label_blocks = None
        if label_inputs:
            label_blocks = _label_feature_blocks(
                label_inputs, train_df, val_df, blind_df, folds, cache_dir, base_label, plain_inputs,
            )
        # The rest don't depend on the target, the fold or the reduction, so compute once and reuse.
        base_train = zero_nonfinite_features(
            featurize(train_df, plain_inputs, cache_dir), f"train/{base_label}", train_df["SMILES"].to_list(),
        )
        base_val = zero_nonfinite_features(
            featurize(val_df, plain_inputs, cache_dir), f"val/{base_label}", val_df["SMILES"].to_list(),
        )
        base_blind = None
        if blind_df is not None:
            base_blind = zero_nonfinite_features(
                featurize(blind_df, plain_inputs, cache_dir), f"blind/{base_label}", blind_df["SMILES"].to_list(),
            )
        for reduction in reductions:
            # Each reduction is its own input, labelled "<inputs> :: <spec>", scored and ensembled alongside the rest.
            input_label = base_label if reduction is None else f"{base_label} :: {reduction}"
            train_features, val_features, blind_features = base_train, base_val, base_blind
            if reduction is None and base_train.shape[1] > _TABPFN_WIDE:
                for spec in (c for c in model_classes if c.cls.name == "tabpfn"):
                    width = spec.params.get("pca", _TABPFN_WIDE)
                    if width is not None:
                        print(
                            f"NOTE: {spec.name} gets {base_train.shape[1]} features from {base_label} and no --dimred "
                            f"is set, so it reduces them to {width} itself with PCA. Pass --dimred to choose another "
                            f"reduction, or tabpfn[pca=None] to feed it every feature",
                            file=sys.stderr,
                        )
            if reduction is not None and not reduction.supervised:
                # Unsupervised: fit once on every train-split row, shared by all targets.
                reducer = dimred.fit(reduction, train_features, cache_dir=dimred_dir)
                train_features = reducer.transform(train_features)
                val_features = reducer.transform(val_features)
                if blind_features is not None:
                    blind_features = reducer.transform(blind_features)
            # `spec=reduction` binds this loop's reduction, not whichever one the loop ends on.
            reduce = (
                (lambda X, y, spec=reduction: dimred.fit(spec, X, y, cache_dir=dimred_dir))
                if reduction is not None and reduction.supervised else None
            )
            for target in args.targets:
                label = f"{target}, {input_label}"
                X_train, y_train, train_mask = drop_nan_rows(
                    train_features, train_df[target].to_numpy(), label=f"train/{label}", return_mask=True,
                )
                X_val, y_val, val_mask = drop_nan_rows(
                    val_features, val_df[target].to_numpy(), label=f"val/{label}", return_mask=True,
                )
                val_index = np.flatnonzero(val_mask)
                val_smiles = val_df["SMILES"].to_numpy()[val_mask] if args.predictions_out is not None else None
                train_smiles = train_df["SMILES"].to_numpy()[train_mask]
                fold_ids = None if folds is None else folds[train_mask]
                data = {
                    "y_train": y_train, "y_val": y_val, "fold_ids": fold_ids, "train_mask": train_mask,
                    "val_mask": val_mask, "val_index": val_index, "val_smiles": val_smiles,
                }
                if nn_context is not None and fold_ids is not None:
                    # Support is derived per target because the pool is: a model for one isoform only ever
                    # sees the rows labelled for it, which is a quarter to a half of the table.
                    data["nn"] = nn_prepared.get(target) or nn_prepared.setdefault(
                        target, _nn_target(args, nn_context, data, _interval_widths(train_df, target, train_mask)),
                    )
                prior = target_data.setdefault(target, data)
                if prior is not data and not (
                    np.array_equal(prior["train_mask"], train_mask) and np.array_equal(prior["val_mask"], val_mask)
                ):
                    misaligned.add(target)
                # Reduced once per target and fold, then shared by every model class and seed.
                masked_blocks = None if label_blocks is None else {
                    k: {"train": b["train"][train_mask], "val": b["val"][val_mask], "blind": b["blind"]}
                    for k, b in label_blocks.items()
                }
                views = _fold_views(X_train, y_train, X_val, blind_features, fold_ids, reduce, masked_blocks)

                def collector(model_name: str):
                    """Queue one CSV row per molecule for a fitted model, on its fit rows and its held-out fold."""
                    def collect(seed, view, fit_predictions, holdout_predictions) -> None:
                        groups = [("fit", np.flatnonzero(view["fit_rows"]), fit_predictions)]
                        if holdout_predictions is not None:
                            groups.append(("holdout", np.flatnonzero(~view["fit_rows"]), holdout_predictions))
                        for role, rows_index, predicted in groups:
                            member_rows.extend(
                                dict(zip(_MEMBER_COLUMNS, (
                                    train_smiles[i], target, model_name, input_label,
                                    "" if seed is None else seed, view["k"], role,
                                    float(y_train[i]), float(pred),
                                )))
                                for i, pred in zip(rows_index, predicted)
                            )
                    return collect

                collapsed = [
                    (cls.name, _collapse([_fit_members(
                        cls, X_train, y_train, X_val, blind_features, fold_ids, seeds, progress, views=views,
                        collect=collector(cls.name) if save_members else None,
                    )], member_method))
                    for cls in model_classes
                ]
                pairs.setdefault(target, []).extend((name, input_label, out) for name, out in collapsed)
                rows = list(collapsed)
                if len(collapsed) > 1 and ensembling:
                    out, report, log = _ensemble(collapsed, y_train, y_val, fold_ids, method, filters, dedup, label)
                    filter_log.extend({"target": target, "input": input_label, **row} for row in log)
                    if report is not None:
                        stack_reports.append((target, input_label, method, *report))
                    rows.append((f"ensemble[{method}]", out))
                for name, out in rows:
                    record(target, name, input_label, out, data)

    # Across inputs: one ensemble per target over every (model, input) pair.
    if ensembling and n_sets > 1 and not args.no_input_ensemble:
        for target, members in pairs.items():
            label = f"{target}, all inputs"
            if target in misaligned:
                print(
                    f"No cross-input ensemble for {label}: the inputs drop different rows, so their predictions "
                    "don't line up (use --no-input-ensemble to silence this)",
                    file=sys.stderr,
                )
                continue
            data = target_data[target]
            out, report, log = _ensemble(
                [(f"{name} [{_short(input_label)}]", c) for name, input_label, c in members],
                data["y_train"], data["y_val"], data["fold_ids"], method, filters, dedup, label,
            )
            filter_log.extend({"target": target, "input": "all inputs", **row} for row in log)
            if report is not None:
                stack_reports.append((target, "all inputs", method, *report))
            record(target, f"ensemble[{method}]", "all inputs", out, data)

    progress.close()
    if plot_rows:
        written = write_files(plot_kinds, plot_rows, args.plots_dir)
        print(f"Wrote {len(written)} plots to {args.plots_dir}", file=sys.stderr)
        if args.plots_terminal:
            show_terminal(plot_kinds, plot_rows)
    if args.predict_blind:
        out_dir = run_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for (name, input_label), by_target in blind_preds.items():
            path = out_dir / f"{re.sub(r'[^\w+.-]', '_', name)}_{re.sub(r'[^\w+.-]', '_', input_label.replace(' + ', '+'))}_blind_predictions.csv"
            blind_df.select(["Molecule_Name", "SMILES"]).with_columns(
                [pl.Series(target, pred) for target, pred in by_target.items()]
            ).write_csv(path)
            print(f"Wrote {len(blind_df)} blind predictions to {path}", file=sys.stderr)

    if args.predictions_out is not None:
        try:
            _write_predictions(args.predictions_out, prediction_rows)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
        print(f"Wrote {len(prediction_rows)} validation predictions to {args.predictions_out}", file=sys.stderr)
        if blind_rows:
            try:
                _write_blind_predictions(_blind_path(args.predictions_out), blind_rows)
            except OSError as exc:
                print(str(exc), file=sys.stderr)
                sys.exit(1)
            print(f"Wrote {len(blind_rows)} blind predictions to {_blind_path(args.predictions_out)}", file=sys.stderr)

    if member_rows:
        try:
            _write_members(args.member_predictions_out, member_rows)
        except OSError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
        print(f"Wrote {len(member_rows)} member predictions to {args.member_predictions_out}", file=sys.stderr)

    if affine_log:
        try:
            _write_affine(args.affine_out, affine_log)
        except OSError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
        print(f"Wrote {len(affine_log)} affine recalibration maps to {args.affine_out}", file=sys.stderr)

    if nn_log:
        support_rows = nn_support.report_rows(nn_report, nn_shapes, args.nn_support_k)
        _print_nn(nn_log, support_rows, args.nn_support_objective)
        if args.nn_support_report is not None:
            molecules_path = _nn_molecules_path(args.nn_support_report)
            try:
                nn_support.write_report(args.nn_support_report, support_rows)
                nn_support.write_report(molecules_path, nn_molecule_rows, nn_support.MOLECULE_COLUMNS)
            except OSError as exc:
                print(str(exc), file=sys.stderr)
                sys.exit(1)
            print(
                f"Wrote {len(support_rows)} support rows to {args.nn_support_report} and "
                f"{len(nn_molecule_rows)} per-molecule rows to {molecules_path}",
                file=sys.stderr,
            )

    reverse = not _LOWER_IS_BETTER[args.sort_by]

    def _sort_key(r: tuple[str, str, str, dict[str, float]]) -> tuple[str, float]:
        value = r[3][args.sort_by]
        return (r[0], float("inf") if np.isnan(value) else -value if reverse else value)

    results.sort(key=_sort_key)
    cv_results.sort(key=_sort_key)
    console.print(
        f"[dim]input[/]="
        + escape(_short(" | ".join(" + ".join(g) for g in args.input)))
        + f"  [dim]split[/]={args.split}  [dim]seed[/]={args.seed}"
        + (f"  [dim]dimred[/]={escape(' '.join(args.dimred))}" if args.dimred else "")
        + (f"  [dim]center-spread[/]={escape(args.center_spread.name)}" if args.center_spread else "")
        + (
            f"  [dim]nn-support[/]={args.nn_support_statistic}/{args.nn_support_mode}"
            + ("/shuffled" if args.nn_support_shuffle else "")
            if args.nn_uncertainty_scaling else ""
        )
        + (f"  [dim]nseeds[/]={args.nseeds}" if args.nseeds > 1 else "")
        + (f"  [dim]ensemble[/]={method}" if ensembling else "")
        + (f"  [dim]cv-filter[/]={'+'.join(filters)}" if filters else "")
        + ("  [dim]cv-dedup[/]=on" if dedup else "")
        + ("  [dim]affine-recalibration[/]=on" if args.affine_recalibration else "")
    )
    _print_results(results, args.sort_by)
    if unblinded_results:
        unblinded_results.sort(key=_sort_key)
        console.print(
            f"\n[dim]unblinded[/]={escape(str(unblinded_path))}"
            "  [dim](models fit on the train split, scored on the released test labels)[/]"
        )
        _print_results(unblinded_results, args.sort_by)
    elif args.unblinded is not None:
        print(f"No unblinded scores: no model produced predictions for {unblinded_path}", file=sys.stderr)
    if cv_results:
        console.print(
            f"\n[dim]cross-validation[/]  [dim]cv-split[/]={args.cv_split}  [dim]nfolds[/]={args.nfolds}"
            "  [dim](metrics averaged over held-out folds of the training portion)[/]"
        )
        _print_results(cv_results, args.sort_by)
    if affine_log:
        _print_affine(affine_log)
    if filter_log:
        _print_filter_log(filter_log, filters, dedup)
    if stack_reports:
        _print_stacks(stack_reports)
    if args.correlation:
        for target, preds in corr_preds.items():
            if len(preds) < 2:
                print(f"\n--correlation needs at least two (model, input) combinations; got {len(preds)}", file=sys.stderr)
                break
            _print_correlations(target, preds)
    if args.output_md:
        header = (
            f"input={_short(' | '.join(' + '.join(g) for g in args.input))}  split={args.split}  seed={args.seed}"
            + (f"  dimred={' '.join(args.dimred)}" if args.dimred else "")
            + (f"  nseeds={args.nseeds}" if args.nseeds > 1 else "")
            + (f"  ensemble={method}" if ensembling else "")
        )
        sections = [("Validation", results)]
        if unblinded_results:
            sections.append((f"Unblinded ({unblinded_path})", unblinded_results))
        if cv_results:
            sections.append((f"Cross-validation (cv-split={args.cv_split}, nfolds={args.nfolds})", cv_results))
        _write_markdown(args.output_md, header, sections, args.sort_by, corr_preds if args.correlation else None)
        console.print(f"[dim]wrote {escape(str(args.output_md))}[/]")


if __name__ == "__main__":
    main()
